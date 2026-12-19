#include "vk_allocator.h"

#include "vk/check.h"

vk_allocator::vk_allocator(const VmaAllocatorCreateInfo& info, bool has_debug_utils) : has_debug_utils(has_debug_utils) {
  CHECK_VK(vmaCreateAllocator(&info, &handle));
}

vk_allocator::~vk_allocator() {
  if (handle)
    vmaDestroyAllocator(handle);
}
