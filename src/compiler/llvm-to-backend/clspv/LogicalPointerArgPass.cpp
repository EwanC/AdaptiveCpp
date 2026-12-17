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

#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/Utils/Local.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/PromoteMemToReg.h>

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
// Arg, and the instructions that need its address as an integer, or reports
// why the uses can't be lowered to logical addressing.
bool collectAccessTypes(llvm::Argument *Arg,
                        llvm::SmallVectorImpl<llvm::Type *> &AccessTypes,
                        llvm::SetVector<llvm::Instruction *> &AddressUses,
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
      } else if (llvm::isa<llvm::ICmpInst>(U) ||
                 llvm::isa<llvm::PtrToIntInst>(U)) {
        AddressUses.insert(llvm::cast<llvm::Instruction>(U));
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

// Finds the kernel arguments a pointer value may be derived from. Fails for
// pointers of other origins, e.g. loaded from memory.
bool collectRootArgs(llvm::Value *V, llvm::SmallSetVector<unsigned, 4> &Roots,
                     llvm::SmallPtrSetImpl<llvm::Value *> &Visited) {
  if (!Visited.insert(V).second)
    return true;
  if (llvm::isa<llvm::ConstantPointerNull>(V->stripPointerCasts()))
    return true;
  if (auto *A = llvm::dyn_cast<llvm::Argument>(V)) {
    Roots.insert(A->getArgNo());
    return true;
  }
  if (auto *GEP = llvm::dyn_cast<llvm::GEPOperator>(V))
    return collectRootArgs(GEP->getPointerOperand(), Roots, Visited);
  if (auto *Op = llvm::dyn_cast<llvm::Operator>(V)) {
    if (Op->getOpcode() == llvm::Instruction::BitCast ||
        Op->getOpcode() == llvm::Instruction::AddrSpaceCast)
      return collectRootArgs(Op->getOperand(0), Roots, Visited);
  }
  if (auto *Phi = llvm::dyn_cast<llvm::PHINode>(V)) {
    for (llvm::Value *In : Phi->incoming_values())
      if (!collectRootArgs(In, Roots, Visited))
        return false;
    return true;
  }
  if (auto *Sel = llvm::dyn_cast<llvm::SelectInst>(V))
    return collectRootArgs(Sel->getTrueValue(), Roots, Visited) &&
           collectRootArgs(Sel->getFalseValue(), Roots, Visited);
  return false;
}

// Computes pointer values derived from kernel arguments as integer addresses,
// from the addresses of the arguments the runtime passes in.
class AddressComputation {
public:
  AddressComputation(llvm::Function &F,
                     const llvm::DenseMap<llvm::Argument *, llvm::Argument *>
                         &AddrArgs)
      : DL{F.getParent()->getDataLayout()}, AddrArgs{AddrArgs},
        I64{llvm::Type::getInt64Ty(F.getContext())} {}

  // The address of V, or nullptr if it can't be computed.
  llvm::Value *get(llvm::Value *V) {
    auto It = Cache.find(V);
    if (It != Cache.end())
      return It->second;
    llvm::Value *R = compute(V);
    Cache[V] = R;
    return R;
  }

private:
  llvm::Instruction *insertionPointAfter(llvm::Instruction *I) {
    if (llvm::isa<llvm::PHINode>(I))
      return &*I->getParent()->getFirstInsertionPt();
    return I->getNextNode();
  }

  llvm::Value *compute(llvm::Value *V) {
    if (llvm::isa<llvm::ConstantPointerNull>(V->stripPointerCasts()))
      return llvm::ConstantInt::get(I64, 0);
    if (auto *A = llvm::dyn_cast<llvm::Argument>(V))
      return AddrArgs.lookup(A);
    if (auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(V)) {
      llvm::Value *Base = get(GEP->getPointerOperand());
      if (!Base)
        return nullptr;
      llvm::IRBuilder<> B(insertionPointAfter(GEP));
      llvm::Value *Off = llvm::emitGEPOffset(&B, DL, GEP);
      return B.CreateAdd(Base, B.CreateSExtOrTrunc(Off, I64));
    }
    if (auto *Op = llvm::dyn_cast<llvm::Operator>(V)) {
      if (Op->getOpcode() == llvm::Instruction::BitCast ||
          Op->getOpcode() == llvm::Instruction::AddrSpaceCast)
        return get(Op->getOperand(0));
    }
    if (auto *Phi = llvm::dyn_cast<llvm::PHINode>(V)) {
      auto *IntPhi = llvm::PHINode::Create(I64, Phi->getNumIncomingValues(), "",
                                           Phi->getIterator());
      // Cached before the incoming values for loops through the phi
      Cache[V] = IntPhi;
      for (unsigned I = 0; I < Phi->getNumIncomingValues(); ++I) {
        llvm::Value *In = get(Phi->getIncomingValue(I));
        if (!In)
          return nullptr;
        IntPhi->addIncoming(In, Phi->getIncomingBlock(I));
      }
      return IntPhi;
    }
    if (auto *Sel = llvm::dyn_cast<llvm::SelectInst>(V)) {
      llvm::Value *T = get(Sel->getTrueValue());
      llvm::Value *Fl = get(Sel->getFalseValue());
      if (!T || !Fl)
        return nullptr;
      llvm::IRBuilder<> B(Sel);
      return B.CreateSelect(Sel->getCondition(), T, Fl);
    }
    return nullptr;
  }

  const llvm::DataLayout &DL;
  const llvm::DenseMap<llvm::Argument *, llvm::Argument *> &AddrArgs;
  llvm::Type *I64;
  llvm::DenseMap<llvm::Value *, llvm::Value *> Cache;
};

struct PointerArgInfo {
  unsigned ArgNo;
  // Element type the byte offset is applied in, null if never accessed
  llvm::Type *ElementType = nullptr;
  // Whether the pointer's address is needed as an integer
  bool NeedsAddress = false;
};

bool lowerKernel(llvm::Function *F, std::string &Error) {
  llvm::Module &M = *F->getParent();
  const llvm::DataLayout &DL = M.getDataLayout();
  llvm::LLVMContext &Ctx = M.getContext();
  auto Fail = [&](const std::string &Msg) {
    Error = "kernel " + F->getName().str() + ": " + Msg;
    return false;
  };

  // Pointer arguments can still pass through private variables, which hides
  // their uses, if no optimization ran after the variables were introduced.
  {
    llvm::SmallVector<llvm::AllocaInst *, 8> Allocas;
    for (llvm::Instruction &I : F->getEntryBlock())
      if (auto *AI = llvm::dyn_cast<llvm::AllocaInst>(&I))
        if (llvm::isAllocaPromotable(AI))
          Allocas.push_back(AI);
    if (!Allocas.empty()) {
      llvm::DominatorTree DT{*F};
      llvm::PromoteMemToReg(Allocas, DT);
    }
  }

  llvm::SmallVector<PointerArgInfo, 8> PointerArgs;
  llvm::DenseMap<unsigned, size_t> PointerArgIndex;
  llvm::SetVector<llvm::Instruction *> AddressUses;
  for (llvm::Argument &A : F->args()) {
    auto *PT = llvm::dyn_cast<llvm::PointerType>(A.getType());
    if (!PT || PT->getAddressSpace() != GlobalAS ||
        F->hasParamAttribute(A.getArgNo(), llvm::Attribute::ByVal))
      continue;

    llvm::SmallVector<llvm::Type *, 8> AccessTypes;
    if (!collectAccessTypes(&A, AccessTypes, AddressUses, Error))
      return Fail(Error);
    PointerArgIndex[A.getArgNo()] = PointerArgs.size();
    PointerArgs.push_back({A.getArgNo(), selectElementType(DL, AccessTypes, Ctx)});
  }

  // Pointers compared or converted to integers need the addresses of all the
  // arguments they may be derived from.
  for (llvm::Instruction *I : AddressUses) {
    for (llvm::Value *Op : I->operands()) {
      if (!Op->getType()->isPointerTy())
        continue;
      llvm::SmallSetVector<unsigned, 4> Roots;
      llvm::SmallPtrSet<llvm::Value *, 8> Visited;
      if (!collectRootArgs(Op, Roots, Visited))
        return Fail("pointer of unknown origin is compared or converted to "
                    "an integer, which logical addressing can't express: " +
                    describe(I));
      for (unsigned ArgNo : Roots) {
        auto It = PointerArgIndex.find(ArgNo);
        if (It == PointerArgIndex.end())
          return Fail("non-global pointer argument is compared: " +
                      describe(I));
        PointerArgs[It->second].NeedsAddress = true;
      }
    }
  }

  llvm::erase_if(PointerArgs, [](const PointerArgInfo &PA) {
    return !PA.ElementType && !PA.NeedsAddress;
  });
  if (PointerArgs.empty())
    return true;

  llvm::SmallVector<llvm::Type *, 16> Params{
      F->getFunctionType()->params().begin(),
      F->getFunctionType()->params().end()};
  llvm::SmallVector<std::string, 16> HiddenNames;
  for (const auto &PA : PointerArgs) {
    if (PA.ElementType)
      HiddenNames.push_back(std::string{LogicalPointerOffsetArgPrefix} +
                            std::to_string(PA.ArgNo));
    if (PA.NeedsAddress)
      HiddenNames.push_back(std::string{LogicalPointerAddressArgPrefix} +
                            std::to_string(PA.ArgNo));
  }
  Params.append(HiddenNames.size(), llvm::Type::getInt64Ty(Ctx));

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

  unsigned NextHidden = F->arg_size();
  llvm::DenseMap<llvm::Argument *, llvm::Argument *> OffsetArgs, AddrArgs;
  for (const auto &PA : PointerArgs) {
    llvm::Argument *Ptr = NewF->getArg(PA.ArgNo);
    if (PA.ElementType)
      OffsetArgs[Ptr] = NewF->getArg(NextHidden++);
    if (PA.NeedsAddress)
      AddrArgs[Ptr] = NewF->getArg(NextHidden++);
  }
  for (size_t I = 0; I < HiddenNames.size(); ++I)
    NewF->getArg(F->arg_size() + I)->setName(HiddenNames[I]);

  // Compares and integer conversions use the addresses, done before the
  // pointer arguments are offset as the addresses already include it.
  AddressComputation Addresses{*NewF, AddrArgs};
  llvm::SmallVector<llvm::WeakTrackingVH, 16> MaybeDead;
  for (llvm::Instruction *I : AddressUses) {
    if (auto *Cmp = llvm::dyn_cast<llvm::ICmpInst>(I)) {
      llvm::Value *L = Addresses.get(Cmp->getOperand(0));
      llvm::Value *R = Addresses.get(Cmp->getOperand(1));
      if (!L || !R)
        return Fail("can't compute the address of a compared pointer: " +
                    describe(I));
      llvm::IRBuilder<> B(Cmp);
      Cmp->replaceAllUsesWith(B.CreateICmp(Cmp->getPredicate(), L, R));
    } else {
      auto *PTI = llvm::cast<llvm::PtrToIntInst>(I);
      llvm::Value *A = Addresses.get(PTI->getPointerOperand());
      if (!A)
        return Fail("can't compute the address of a pointer converted to an "
                    "integer: " + describe(I));
      llvm::IRBuilder<> B(PTI);
      PTI->replaceAllUsesWith(B.CreateZExtOrTrunc(A, PTI->getType()));
    }
    for (llvm::Value *Op : I->operands())
      if (llvm::isa<llvm::Instruction>(Op))
        MaybeDead.push_back(Op);
    I->eraseFromParent();
  }
  // Pointer computations only used by the replaced instructions, which clspv
  // might not be able to express.
  llvm::RecursivelyDeleteTriviallyDeadInstructionsPermissive(MaybeDead);

  llvm::IRBuilder<> B(&*NewF->getEntryBlock().getFirstInsertionPt());
  for (const auto &PA : PointerArgs) {
    if (!PA.ElementType)
      continue;
    llvm::Argument *Ptr = NewF->getArg(PA.ArgNo);
    llvm::Argument *Off = OffsetArgs.lookup(Ptr);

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
                       << " offset in elements of " << ElemSize << " bytes"
                       << (PA.NeedsAddress ? ", address passed" : "") << "\n";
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
