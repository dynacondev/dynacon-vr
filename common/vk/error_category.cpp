#include <system_error>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_to_string.hpp>

#include "vk/check.h"

namespace {
struct : std::error_category {
  const char* name() const noexcept override {
    return "vulkan";
  }

  std::string message(int condition) const override {
    return vk::to_string(static_cast<vk::Result>(condition));
  }
} vulkan_error_category;
}  // namespace

const std::error_category& vk::error_category() {
  return vulkan_error_category;
}
