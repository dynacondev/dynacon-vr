#pragma once

#include "utils/singleton.h"
#include "vk_mem_alloc.h"

class vk_allocator : public singleton<vk_allocator> {
  VmaAllocator handle = nullptr;

 public:
  const bool has_debug_utils;
  vk_allocator(const VmaAllocatorCreateInfo&, bool has_debug_utils);
  ~vk_allocator();

  operator VmaAllocator() {
    return handle;
  }
};
