# Vulkan host/shared USM via logical addressing: proof of concept findings

Branch `vk/host-shared-usm-poc`. Enabled with `ACPP_VK_LOGICAL_ADDRESSING=1`;
without it the backend behaves as on `develop`.

## Approach

Modelled on chipStar's Vulkan backend (see the issue draft for background).

* **Compiler.** clspv is run without `--physical-storage-buffers`, so each
  global pointer kernel argument becomes a `StorageBuffer` descriptor binding.
  `LogicalPointerArgPass` runs just before clspv, after dead argument
  elimination has fixed the kernel signature, and for each pointer argument:
  * appends a hidden `__acpp_ptroff_<n>` i64 argument with the pointer's byte
    offset into its allocation, applied in the entry block as a GEP typed with
    the element type inferred from the argument's accesses (byte typed GEPs
    make clspv split word accesses into byte accesses),
  * if the pointer, or a pointer derived from it through GEPs, casts, phis or
    selects, is compared or converted to an integer, appends a hidden
    `__acpp_ptraddr_<n>` i64 argument with the pointer's value and rewrites the
    compare/`ptrtoint` to integer operations on addresses,
  * rejects, with an error naming the instruction, loads of pointers and
    stores of pointer arguments to memory, which logical addressing can't
    express.
  Pointer fields of lambda captures need no extra handling, the SSCP
  `AggregateArgumentExpansionPass` already flattens them into arguments.
* **Runtime.**
  * Host and shared USM are persistently mapped `HOST_VISIBLE | HOST_COHERENT`
    (preferably `HOST_CACHED`) buffers, and the returned pointer is the host
    mapping. Shared USM is the same memory as host USM: no migration.
  * All allocations, device and host, are kept in one ordered map keyed by
    base address, so the allocation containing any pointer can be found.
    Allocations whose range would overlap an existing one are rejected.
  * At launch the allocation of each pointer argument is bound as a storage
    buffer descriptor (whole buffer, `VK_WHOLE_SIZE`), and the hidden
    arguments are filled from the reflection data, identified by name.
    Null and unknown pointers bind a placeholder buffer.
  * A host-domain memory barrier ends each command buffer so device writes
    are visible to host reads of USM.
  * `storageBuffer8BitAccess`/`storageBuffer16BitAccess` are enabled where
    supported, needed for 8/16-bit types in storage buffers.
  * Existing memcpy/fill paths work unchanged, since host USM allocations are
    found by the same pointer lookup as device allocations.

## Results

Devices: Intel Arc MTL (Mesa), NVIDIA RTX 500 Ada (proprietary 580), llvmpipe.
clspv `f7af02d0`.

### PoC tests (`tests/vk-logical-usm-poc/poc_usm.cpp`)

All pass on all three devices with zero Vulkan validation layer errors:
device USM regression, host USM vector add, shared USM host/device round
trips, interior pointers (incl. byte offsets), two aliasing tests (overlapping
pointer arguments into one allocation, incl. an in-place loop shift), mixed
device/host/shared arguments, struct captures, mixed float/int access through
one pointer, memcpy/fill/memset of host USM, and rejection of pointer chasing.

### SYCL unit tests (`sycl_tests -t '!buffer_tests/*'`)

| Configuration                      | Arc | NVIDIA | llvmpipe |
| ---------------------------------- | --- | ------ | -------- |
| `develop` baseline                 | pass | pass  | pass     |
| PoC, default (physical) addressing | pass | pass  | pass     |
| PoC, logical addressing            | 10 expected failures | 10 expected failures | 10 expected failures |

With logical addressing the only failures are the 10 `usm_tests/shared_*`
tests that store pointers in USM and chase them (linked lists, trees, graph
BFS, double indirection, ...). They were skipped before because the device
reported no shared USM, and each fails with the pass's compile error rather
than a wrong result. Everything else, including all reduction and accessor
tests, passes.

The first logical-mode run had 12k failures from three causes, all fixed:
pointer null checks (`if (ptr)`, used by the reduction engine), which needed
the address argument; a pointer argument passing through an unpromoted
`alloca`, fixed by running mem2reg first; and the pointer-chasing tests.

### Performance

`tests/vk-logical-usm-poc/bench.cpp`, average ms per kernel with warm JIT
cache (llvmpipe: single run). saxpy is 16M floats, nbody is 16384 bodies.

| Device   | saxpy physical | saxpy logical | nbody physical | nbody logical | saxpy host USM | saxpy shared USM |
| -------- | -------------- | ------------- | -------------- | ------------- | -------------- | ---------------- |
| Arc MTL  | 3.21           | 3.38 (+5%)    | 7.93           | 8.80 (+11%)   | 3.21           | 3.18             |
| RTX 500  | 1.80           | 1.83 (+1%)    | 3.29           | 4.36 (+32%)   | 18.5           | 19.0             |
| llvmpipe | 14.1           | 11.5 (-18%)   | 156            | 129 (-17%)    | 11.2           | 11.3             |

* Memory bound kernels on device USM are about the same speed with logical
  addressing.
* nbody is slower on the GPUs. Its SPIR-V has no byte accesses, but each
  `float4` load becomes four scalar `float` loads with 64-bit index arithmetic,
  as the element type inferred from the accesses is `float`; physical
  addressing can use one aligned 16-byte load. Inferring a vector element type
  when accesses form aligned vector groups is a likely improvement (untested).
* Host/shared USM on the integrated Arc GPU is as fast as device USM. On the
  discrete NVIDIA GPU it is ~10x slower, being read over PCIe (~11 GB/s), as
  expected without migration.

## Limitations

* Pointers stored in memory (pointer chasing) are unsupported, as with
  physical addressing today.
* No migration: shared USM accessed by a discrete GPU goes over PCIe.
* Storage buffer bindings are limited by `maxStorageBufferRange` and the
  number of pointer arguments by `maxPerStageDescriptorStorageBuffers`;
  physical addressing has neither limit.
* clspv assumes distinct bindings don't alias. The aliasing tests pass on all
  devices, but this is not a guarantee.
* Device and host addresses share one map, which relies on their ranges not
  overlapping (checked at allocation time).
* `ACPP_VK_LOGICAL_ADDRESSING` is process wide and requires 8/16-bit storage
  buffer features for kernels using those types; devices without them aren't
  handled.

## Next steps

* Infer vector element types to recover the nbody gap, then re-measure.
* Decide whether logical addressing is selected per device, per kernel (e.g.
  only when a kernel receives a host/shared USM pointer), or globally.
* Report the pointer-chasing limit in `has(aspect::usm_shared_allocations)`
  terms: kernels that store USM pointers will fail to compile.
* Upstream path for the hidden argument scheme, or a clspv option for it.

## Issues found along the way (not specific to this PoC)

* `sycl::event::wait_and_throw()` calls an empty async handler, giving
  `std::bad_function_call` instead of throwing.
* The OpenMP backend fails to load in `build_tests` (`libgomp` static TLS);
  `~/.local/lib/gomp-shim` works around it.
