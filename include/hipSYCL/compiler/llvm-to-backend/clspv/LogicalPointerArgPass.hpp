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
#pragma once

#include <llvm/IR/Module.h>

#include <string>
#include <vector>

namespace hipsycl {
namespace compiler {

// Prefix of the hidden kernel arguments holding the byte offset of a pointer
// argument into the allocation that the runtime binds as a storage buffer.
// The full name is the prefix followed by the index of the pointer argument.
inline constexpr const char *LogicalPointerOffsetArgPrefix = "__acpp_ptroff_";

// Prefix of the hidden kernel arguments holding the value of a pointer
// argument, for pointers that are compared or converted to integers.
inline constexpr const char *LogicalPointerAddressArgPrefix = "__acpp_ptraddr_";

// Prepares kernels for clspv's logical addressing model, in which each global
// pointer argument becomes a storage buffer binding that starts at the
// beginning of its buffer. For each such argument a hidden i64 byte offset
// argument is appended to the kernel, and the pointer is offset by it in the
// kernel entry block. Kernels using pointers in ways that can't be expressed
// with logical addressing are rejected with a message in \p Error.
bool lowerPointerArgsForLogicalAddressing(
    llvm::Module &M, const std::vector<std::string> &KernelNames,
    std::string &Error);

} // namespace compiler
} // namespace hipsycl
