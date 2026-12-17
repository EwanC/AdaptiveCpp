**Title:** Vulkan backend: support host and shared USM via logical addressing (as chipStar does)

## Summary

The experimental Vulkan backend supports only device USM: `sycl::malloc_host`
and `sycl::malloc_shared` throw, which also blocks PCUDA's
`pcudaMallocHost`/`pcudaMallocManaged`. [chipStar](https://github.com/CHIP-SPV/chipStar)
supports CUDA/HIP managed memory on its Vulkan backend by using logical rather
than physical addressing. A proof of concept of the same approach in
AdaptiveCpp (branch `vk/host-shared-usm-poc`) passes the SYCL unit tests apart
from kernels that chase pointers stored in USM. This issue proposes the
approach and summarises the PoC.

## Why it isn't possible today

Device USM pointers are buffer device addresses, and kernels are compiled by
clspv with `--physical-storage-buffers`. A host or shared USM pointer has to be
usable on the host, i.e. be a `vkMapMemory` address, which is not a valid
device address, and there is no way to give one allocation the same address
on both sides.

## How chipStar does it

* Kernels use logical addressing: each pointer argument is a `StorageBuffer`
  descriptor binding plus a byte offset passed as a push constant, together
  with the pointer value the application passed, for comparisons.
* Managed/host memory is a persistently mapped host-visible, host-coherent
  buffer, and the pointer given to the application is the host mapping.
* At launch, each pointer argument is looked up in a map of allocations by
  address range, the containing buffer is bound, and its offset pushed.
  Device and host pointers take the same path.
* No migration: the device accesses the host-visible memory in place.
* Limitation: pointers loaded from memory have no binding, so kernels that
  chase pointers stored in managed memory are unsupported (chipStar #2175).

## Proof of concept in AdaptiveCpp

clspv already implements logical addressing when `--physical-storage-buffers`
is dropped, and the SSCP `AggregateArgumentExpansionPass` already flattens
pointer fields of lambda captures into kernel arguments, so the compiler side
needed one new pass, run just before clspv (after dead argument elimination):

* a hidden byte offset argument per global pointer argument, applied as a GEP
  in the element type inferred from the accesses (byte typed GEPs make clspv
  emit byte-wise loads/stores),
* a hidden address argument for pointers that are compared or converted to
  integers (e.g. the reduction engine's null checks), with those operations
  rewritten to integer address arithmetic,
* a clear compile error for kernels that load pointers or store pointer
  arguments to memory.

Runtime: mapped host-visible allocations for host/shared USM, an ordered
allocation map for interior-pointer lookup, storage buffer descriptors and
hidden arguments filled at launch from clspv reflection, a host-domain
barrier at the end of command buffers, and `storageBuffer8/16BitAccess`
enabled where supported. Opt-in with `ACPP_VK_LOGICAL_ADDRESSING=1`.

Results on Intel Arc MTL (Mesa), NVIDIA RTX 500 Ada (proprietary) and llvmpipe:

* PoC tests (host/shared USM round trips, interior pointers, overlapping
  pointer arguments into one allocation, mixed allocation kinds, struct
  captures, memcpy/fill) pass on all three with no validation layer errors.
* `sycl_tests` with logical addressing: everything passes except the 10
  `usm_tests/shared_*` pointer-chasing tests, which fail with the compile
  error. Default (physical) mode is unchanged.
* Performance with device USM: saxpy within 5% of physical addressing on the
  GPUs; nbody 11% slower on Arc and 32% slower on NVIDIA, where each `float4`
  load becomes four scalar loads (likely fixable by inferring vector element
  types). llvmpipe was faster with logical addressing.
* Host/shared USM: as fast as device USM on the integrated Arc GPU, ~10x
  slower on the discrete NVIDIA GPU (PCIe), as expected without migration.

## Open questions

1. Should logical addressing be global, per device, or per kernel (e.g. only
   for kernels receiving a host/shared pointer), given the nbody slowdown?
2. Is it acceptable that `usm_shared_allocations` is reported while kernels
   storing USM pointers in USM fail to compile?
3. clspv assumes distinct bindings don't alias. The aliasing tests pass on all
   devices, but is that sufficient?
4. Logical addressing is bounded by `maxStorageBufferRange` and
   `maxPerStageDescriptorStorageBuffers`; physical addressing is not.
5. `VK_EXT_map_memory_placed` could instead give one allocation the same
   address on host and device, keeping physical addressing, where supported.

## References

* chipStar: `src/backend/Vulkan/CHIPBackendVulkan.cc`, `llvm_passes/HipPasses.cpp`,
  issues #2175 and #2138.
* AdaptiveCpp: `doc/install-vulkan.md`, `src/compiler/llvm-to-backend/clspv/llvm-to-clspv.md`.
* PoC findings: `tests/vk-logical-usm-poc/FINDINGS.md` on the PoC branch.
