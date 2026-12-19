#pragma once

#include <vulkan/vulkan.h>

#include <system_error>

namespace vk {
const std::error_category& error_category();
}

static inline VkResult check(VkResult result, const char* statement) {
  if (result != VK_SUCCESS)
    throw std::system_error(result, vk::error_category(), statement);

  return result;
}

static inline VkResult check(VkResult result, const char* /*statement*/, const char* message) {
  if (result != VK_SUCCESS)
    throw std::system_error(result, vk::error_category(), message);

  return result;
}

#define CHECK_VK(result, ...) check(result, #result __VA_OPT__(, ) __VA_ARGS__)
