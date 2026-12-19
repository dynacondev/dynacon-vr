#pragma once

#ifdef XR_USE_PLATFORM_ANDROID
#include <android_native_app_glue.h>
#endif

#include <openxr/openxr.h>

#include <vector>
#include <vulkan/vulkan_raii.hpp>

#include "utils/handle.h"

namespace xr {
class instance;
class session;

class swapchain : public utils::handle<XrSwapchain, xrDestroySwapchain> {
 private:
  int32_t width_;
  int32_t height_;
  int sample_count_;
  vk::Format format_;

  std::vector<vk::Image> images_;

 public:
  swapchain() = default;
  swapchain(
      instance&,
      session&,
      vk::raii::Device& device,
      vk::Format format,
      int32_t width,
      int32_t height,
      int sample_count = 1,
      uint32_t array_size = 1);

  int32_t width() const {
    return width_;
  }
  int32_t height() const {
    return height_;
  }
  XrExtent2Di extent() const {
    return {width_, height_};
  }
  int sample_count() const {
    return sample_count_;
  }
  const std::vector<vk::Image>& images() const {
    return images_;
  }
  size_t image_count() const {
    return images_.size();
  }
  vk::Image image(size_t i) const {
    return images_[i];
  }
  vk::Format format() const {
    return format_;
  }

  int acquire();
  bool wait(XrDuration timeout = XR_INFINITE_DURATION);
  void release();
};
}  // namespace xr
