#include "swapchain.h"

#include "application.h"
#include "details/enumerate.h"
#include "session.h"

xr::swapchain::swapchain(
    xr::instance& inst,
    xr::session& s,
    vk::raii::Device& device,
    vk::Format format,
    int32_t width,
    int32_t height,
    int sample_count,
    uint32_t array_size) : width_(width),
                           height_(height),
                           sample_count_(sample_count),
                           format_(format) {
  assert(sample_count == 1);

  XrSwapchainUsageFlags usage_flags;

  switch (format) {
    case vk::Format::eD16Unorm:
    case vk::Format::eD16UnormS8Uint:
    case vk::Format::eD24UnormS8Uint:
    case vk::Format::eX8D24UnormPack32:
    case vk::Format::eD32Sfloat:
    case vk::Format::eD32SfloatS8Uint:
      usage_flags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      break;
    default:
      usage_flags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT;
      break;
  }

  XrSwapchainCreateInfo create_info{
      .type = XR_TYPE_SWAPCHAIN_CREATE_INFO,
      .createFlags = 0,
      .usageFlags = usage_flags,
      .format = static_cast<VkFormat>(format),
      .sampleCount = (uint32_t)sample_count,
      .width = (uint32_t)width,
      .height = (uint32_t)height,
      .faceCount = 1,
      .arraySize = array_size,
      .mipCount = 1,
  };

  CHECK_XR(xrCreateSwapchain(s, &create_info, &id));

  auto images = details::enumerate<XrSwapchainImageVulkanKHR>(xrEnumerateSwapchainImages, id);

  images_.reserve(images.size());
  for (auto& image : images)
    images_.push_back(image.image);
}

int xr::swapchain::acquire() {
  uint32_t index;

  XrSwapchainImageAcquireInfo acquire_info{
      .type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO,
  };

  auto lock = application::get_queue().lock();
  CHECK_XR(xrAcquireSwapchainImage(id, &acquire_info, &index));

  return index;
}

bool xr::swapchain::wait(XrDuration timeout) {
  XrSwapchainImageWaitInfo wait_info{
      .type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO,
      .timeout = timeout,
  };

  XrResult result = xrWaitSwapchainImage(id, &wait_info);
  CHECK_XR(result, "xrWaitSwapchainImage");
  return result == XR_SUCCESS;
}

void xr::swapchain::release() {
  XrSwapchainImageReleaseInfo release_info{
      .type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO,
  };

  auto lock = application::get_queue().lock();
  CHECK_XR(xrReleaseSwapchainImage(id, &release_info));
}
