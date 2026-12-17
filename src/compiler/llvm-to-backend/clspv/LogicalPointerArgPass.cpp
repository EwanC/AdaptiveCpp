/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause
#include "hipSYCL/compiler/llvm-to-backend/clspv/LogicalPointerArgPass.hpp"
#include "hipSYCL/common/debug.hpp"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/Support/raw_ostream.h>

#include <numeric>
#include <optional>

namespace hipsycl {
namespace compiler {

namespace {

constexpr unsigned GlobalAS = 1;

std::string describe(const llvm::Value *V) {
  std::string S;
  llvm::raw_string_ostream OS{S};
  V->print(OS);
  return S;
}

// Collects the types of memory accesses made through pointers derived from
// Arg, or reports why the uses can't be lowered to logical addressing.
bool collectAccessTypes(llvm::Argument *Arg,
                        llvm::SmallVectorImpl<llvm::Type *> &AccessTypes,
                        std::string &Error) {
  const llvm::DataLayout &DL = Arg->getParent()->getParent()->getDataLayout();
  llvm::SmallVector<llvm::Value *, 16> WorkList{Arg};
  llvm::SmallPtrSet<llvm::Value *, 16> Visited;

  auto Fail = [&](const char *Reason, const llvm::Value *I) {
    Error = std::string{"pointer kernel argument "} +
            std::to_string(Arg->getArgNo()) + " " + Reason + ": " +
            describe(I);
    return false;
  };

  while (!WorkList.empty()) {
    llvm::Value *V = WorkList.pop_back_val();
    if (!Visited.insert(V).second)
      continue;

    for (llvm::User *U : V->users()) {
      if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(U)) {
        if (LI->getType()->isPointerTy())
          return Fail("is used to load a pointer, which logical addressing "
                      "can't express",
                      LI);
        AccessTypes.push_back(LI->getType());
      } else if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(U)) {
        if (SI->getValueOperand() == V)
          return Fail("is stored to memory", SI);
        AccessTypes.push_back(SI->getValueOperand()->getType());
      } else if (auto *RMW = llvm::dyn_cast<llvm::AtomicRMWInst>(U)) {
        if (RMW->getValOperand() == V)
          return Fail("is stored to memory", RMW);
        AccessTypes.push_back(RMW->getValOperand()->getType());
      } else if (auto *CX = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(U)) {
        if (CX->getPointerOperand() != V)
          return Fail("is stored to memory", CX);
        AccessTypes.push_back(CX->getCompareOperand()->getType());
      } else if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(U)) {
        if (GEP->getPointerOperand() != V)
          return Fail("is used as a GEP index", GEP);
        WorkList.push_back(GEP);
      } else if (llvm::isa<llvm::PHINode>(U) || llvm::isa<llvm::SelectInst>(U) ||
                 llvm::isa<llvm::BitCastInst>(U) ||
                 llvm::isa<llvm::AddrSpaceCastInst>(U)) {
        if (auto *Sel = llvm::dyn_cast<llvm::SelectInst>(U))
          if (Sel->getCondition() == V)
            return Fail("is used as a select condition", Sel);
        WorkList.push_back(U);
      } else if (auto *MI = llvm::dyn_cast<llvm::MemIntrinsic>(U)) {
        // Byte-wise copies: their alignment bounds the offsets they need.
        uint64_t Align = 1;
        if (auto *MT = llvm::dyn_cast<llvm::MemTransferInst>(MI)) {
          Align = (MT->getRawDest() == V ? MT->getDestAlign()
                                         : MT->getSourceAlign())
                      .valueOrOne()
                      .value();
        } else {
          Align = MI->getDestAlign().valueOrOne().value();
        }
        AccessTypes.push_back(llvm::IntegerType::get(
            Arg->getContext(), static_cast<unsigned>(Align * 8)));
      } else if (auto *CB = llvm::dyn_cast<llvm::CallBase>(U)) {
        if (llvm::isa<llvm::IntrinsicInst>(CB)) {
          // Lifetime and similar intrinsics don't access memory.
          continue;
        }
        // Builtin declarations, e.g. OpenCL C atomics. The type of the value
        // they operate on is the return type, or failing that the first
        // non-pointer argument.
        llvm::Type *T = CB->getType();
        if (T->isVoidTy() || T->isPointerTy()) {
          T = nullptr;
          for (auto &A : CB->args())
            if (!A->getType()->isPointerTy()) {
              T = A->getType();
              break;
            }
        }
        if (!T)
          return Fail("is passed to a call of unknown access type", CB);
        AccessTypes.push_back(T);
      } else if (llvm::isa<llvm::ICmpInst>(U)) {
        return Fail("is compared, which logical addressing can't express", U);
      } else if (llvm::isa<llvm::PtrToIntInst>(U)) {
        return Fail("is converted to an integer, which logical addressing "
                    "can't express",
                    U);
      } else {
        return Fail("has an unsupported use", U);
      }
    }
  }

  // Types whose sizes aren't byte multiples can't be accessed as elements.
  for (llvm::Type *T : AccessTypes)
    if (!T->isSized() || DL.getTypeStoreSizeInBits(T) % 8 != 0)
      return Fail("is accessed with an unsized type", Arg);

  return true;
}

// The element type the pointer offset is applied in. A single access type is
// used as is, otherwise an integer whose size divides all the accesses, so
// that a naturally aligned offset is a whole number of elements.
llvm::Type *selectElementType(const llvm::DataLayout &DL,
                              llvm::ArrayRef<llvm::Type *> AccessTypes,
                              llvm::LLVMContext &Ctx) {
  if (AccessTypes.empty())
    return nullptr;
  bool AllSame = llvm::all_of(
      AccessTypes, [&](llvm::Type *T) { return T == AccessTypes.front(); });
  llvm::Type *Front = AccessTypes.front();
  if (AllSame && (Front->isIntegerTy() || Front->isFloatingPointTy() ||
                  Front->isVectorTy()))
    return Front;

  uint64_t Gcd = 0;
  for (llvm::Type *T : AccessTypes)
    Gcd = std::gcd(Gcd, DL.getTypeAllocSize(T).getFixedValue());
  if (Gcd == 0 || Gcd > 8 || !llvm::isPowerOf2_64(Gcd))
    Gcd = Gcd != 0 && Gcd % 8 == 0 ? 8
          : Gcd != 0 && Gcd % 4 == 0 ? 4
          : Gcd != 0 && Gcd % 2 == 0 ? 2
                                    : 1;
  return llvm::IntegerType::get(Ctx, static_cast<unsigned>(Gcd * 8));
}

struct PointerArgInfo {
  unsigned ArgNo;
  llvm::Type *ElementType;
};

bool lowerKernel(llvm::Function *F, std::string &Error) {
  llvm::Module &M = *F->getParent();
  const llvm::DataLayout &DL = M.getDataLayout();
  llvm::LLVMContext &Ctx = M.getContext();

  llvm::SmallVector<PointerArgInfo, 8> PointerArgs;
  for (llvm::Argument &A : F->args()) {
    auto *PT = llvm::dyn_cast<llvm::PointerType>(A.getType());
    if (!PT || PT->getAddressSpace() != GlobalAS ||
        F->hasParamAttribute(A.getArgNo(), llvm::Attribute::ByVal))
      continue;

    llvm::SmallVector<llvm::Type *, 8> AccessTypes;
    if (!collectAccessTypes(&A, AccessTypes, Error)) {
      Error = "kernel " + F->getName().str() + ": " + Error;
      return false;
    }
    llvm::Type *ElemT = selectElementType(DL, AccessTypes, Ctx);
    // An argument that is never accessed needs no offset.
    if (ElemT)
      PointerArgs.push_back({A.getArgNo(), ElemT});
  }

  if (PointerArgs.empty())
    return true;

  llvm::SmallVector<llvm::Type *, 16> Params{
      F->getFunctionType()->params().begin(),
      F->getFunctionType()->params().end()};
  for (size_t I = 0; I < PointerArgs.size(); ++I)
    Params.push_back(llvm::Type::getInt64Ty(Ctx));

  auto *NewFTy = llvm::FunctionType::get(F->getReturnType(), Params, false);
  auto *NewF = llvm::Function::Create(NewFTy, F->getLinkage(),
                                      F->getAddressSpace(), "", &M);
  NewF->copyAttributesFrom(F);
  NewF->setCallingConv(F->getCallingConv());
  NewF->copyMetadata(F, 0);
  NewF->splice(NewF->begin(), F);
  for (llvm::Argument &A : F->args()) {
    llvm::Argument *NewA = NewF->getArg(A.getArgNo());
    A.replaceAllUsesWith(NewA);
    NewA->takeName(&A);
  }
  NewF->takeName(F);

  llvm::IRBuilder<> B(&*NewF->getEntryBlock().getFirstInsertionPt());
  unsigned NextHidden = F->arg_size();
  for (const auto &PA : PointerArgs) {
    llvm::Argument *Ptr = NewF->getArg(PA.ArgNo);
    llvm::Argument *Off = NewF->getArg(NextHidden++);
    Off->setName(std::string{LogicalPointerOffsetArgPrefix} +
                 std::to_string(PA.ArgNo));

    uint64_t ElemSize = DL.getTypeAllocSize(PA.ElementType).getFixedValue();
    llvm::Value *Idx = Off;
    if (ElemSize > 1) {
      if (llvm::isPowerOf2_64(ElemSize))
        Idx = B.CreateLShr(Off, llvm::Log2_64(ElemSize), "", /*isExact=*/true);
      else
        Idx = B.CreateExactUDiv(Off, B.getInt64(ElemSize));
    }
    llvm::Value *Offset = B.CreateInBoundsGEP(PA.ElementType, Ptr, Idx);
    Ptr->replaceUsesWithIf(
        Offset, [&](llvm::Use &U) { return U.getUser() != Offset; });

    HIPSYCL_DEBUG_INFO << "LogicalPointerArgPass: kernel "
                       << NewF->getName().str() << " argument " << PA.ArgNo
                       << " offset in elements of " << ElemSize
                       << " bytes\n";
  }

  F->dropAllReferences();
  F->eraseFromParent();
  return true;
}

} // namespace

bool lowerPointerArgsForLogicalAddressing(
    llvm::Module &M, const std::vector<std::string> &KernelNames,
    std::string &Error) {
  for (const auto &Name : KernelNames) {
    llvm::Function *F = M.getFunction(Name);
    if (!F || F->isDeclaration())
      continue;
    if (!lowerKernel(F, Error))
      return false;
  }
  return true;
}

} // namespace compiler
} // namespace hipsycl
