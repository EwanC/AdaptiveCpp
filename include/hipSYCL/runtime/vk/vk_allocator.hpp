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

#include "../allocator.hpp"
#include "hipSYCL/runtime/vk/vk_native_objects.hpp"
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vulkan/vulkan_raii.hpp>

namespace hipsycl {
namespace rt {

class vk_hardware_context;

namespace detail {

inline uint32_t find_vk_device_memory_type(
    const vk::PhysicalDeviceMemoryProperties &mem_properties,
    uint32_t type_filter = UINT32_MAX) {
  uint32_t type_index = UINT32_MAX;
  vk::DeviceSize largest_heap_size = 0;
  for (uint32_t i = 0; i < mem_properties.memoryTypeCount; ++i) {
    const auto &type = mem_properties.memoryTypes[i];
    if (!(type_filter & (uint32_t{1} << i)) ||
        !(type.propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
      continue;
    }

    const auto heap_size = mem_properties.memoryHeaps[type.heapIndex].size;
    // Host-visible device-local memory can be a small aperture into VRAM.
    // Prefer capacity, retaining the driver's type order for equally sized heaps.
    if (type_index == UINT32_MAX || heap_size > largest_heap_size) {
      type_index = i;
      largest_heap_size = heap_size;
    }
  }
  return type_index;
}

} // namespace detail

enum class vk_alloc_type {
  USER = 0,    // User application allocated memory
  STAGING = 1, // Staging buffer to use for memcpy to/from host pointer
  UNIFORM = 2, // For passing uniform arguments to the kernel
};

// Kind of USM a USER allocation was made for
enum class vk_usm_kind { device, host, shared };

struct vk_alloc_info {
  vk_alloc_type _type;
  // For USER allocations only. For device USM, the buffer device address, and
  // for host or shared USM, the address the memory is mapped to on the host.
  std::optional<vk::DeviceAddress> _base_ptr;
  size_t bytes;
  vk::raii::Buffer _buffer;
  vk::raii::DeviceMemory _dev_mem;
  vk::MemoryPropertyFlags _mem_flags;
  vk_usm_kind _usm_kind = vk_usm_kind::device;
};

class vk_allocator : public backend_allocator,
                     public vk_native_allocation_provider {
public:
  vk_allocator() {}
  vk_allocator(vk_hardware_context *hw_ctx, rt::device_id dev);

  void *raw_allocate(size_t min_alignment, size_t size_bytes,
                     const allocation_hints &hints = {}) override;

  void *
  raw_allocate_optimized_host(size_t min_alignment, size_t bytes,
                              const allocation_hints &hints = {}) override;

  void raw_free(void *mem) override;

  void *raw_allocate_usm(size_t bytes,
                         const allocation_hints &hints = {}) override;
  bool is_usm_accessible_from(backend_descriptor b) const override;

  result query_pointer(const void *ptr, pointer_info &out) const override;

  result mem_advise(const void *addr, std::size_t num_bytes,
                    int advise) const override;

  device_id get_device() const override;

  std::size_t get_global_mem_size() const;

  vk_alloc_info *find_user_alloc(vk::DeviceAddress ptr);

  bool get_native_allocation(
      const void *ptr,
      sycl::ext::acpp::vk_allocation_native_handle &out) const override;

  // A small buffer to bind for pointer kernel arguments that aren't Vulkan
  // allocations, such as null pointers, with logical addressing.
  sycl::ext::acpp::vk_allocation_native_handle get_placeholder_allocation();

  vk_alloc_info *staging_allocate(size_t size_bytes);

  // Creates a single buffer backed by allocated device memory, and created with
  // properties which allow its device address returned
  std::tuple<vk::raii::Buffer, vk::raii::DeviceMemory, vk::MemoryPropertyFlags>
  create_device_address_buffer(vk::DeviceSize size);

  // Given a list of uniform buffers sets scraped from SPIR-V reflection
  // allocates enough memory for all of them, then creates buffers into the
  // memory which are bound to the appropriate offset
  std::tuple<std::vector<vk::raii::Buffer>, std::vector<vk::DeviceSize>,
             vk::raii::DeviceMemory>
  create_uniform_buffers(std::vector<vk::DeviceSize> sizes);

private:
  std::pair<uint32_t, vk::MemoryPropertyFlags>
  find_memory_type(vk::MemoryPropertyFlags properties,
                   uint32_t type_filter = UINT32_MAX) const;

  // Allocation containing ptr, or nullptr. Caller must hold _mutex.
  const vk_alloc_info *find_containing_alloc(vk::DeviceAddress ptr) const;

  // Host or shared USM, memory mapped on the host and accessible to kernels
  // with logical addressing.
  void *allocate_host_visible(size_t size_bytes, vk_usm_kind kind);

  // Registers a USER allocation, rejecting it if its address range overlaps
  // an existing one. Caller must hold _mutex.
  void insert_user_alloc(vk::DeviceAddress ptr, vk_alloc_info &&info);

  rt::device_id _dev;
  vk_hardware_context *_hw_ctx; // non owning
  mutable std::mutex _mutex;

  vk::PhysicalDeviceMemoryProperties _mem_properties;
  // Ordered by base address, so the allocation containing a pointer can be
  // found. Device addresses and host mapped addresses share this map.
  std::map<vk::DeviceAddress, vk_alloc_info> _allocs;
  std::unique_ptr<vk_alloc_info> _placeholder;
};

} // namespace rt
} // namespace hipsycl
