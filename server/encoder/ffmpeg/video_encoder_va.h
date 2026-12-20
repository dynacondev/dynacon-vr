#pragma once

#include <vulkan/vulkan_raii.hpp>

#include "ffmpeg_helper.h"
#include "utils/gpu_timestamp_pool.h"
#include "video_encoder_ffmpeg.h"
#include <array>
#include <vector>

namespace dcvr {
struct encoder_settings;

class video_encoder_va : public video_encoder_ffmpeg {
  vk_bundle& vk;
  vk::raii::CommandPool cmd_pool;
  struct in_t {
    av_frame_ptr va_frame;
    av_frame_ptr drm_frame;
    vk::raii::Fence fence = nullptr;
    vk::raii::CommandBuffer cmd = nullptr;
    vk::raii::Image luma = nullptr;
    vk::raii::Image chroma = nullptr;
    std::vector<vk::raii::DeviceMemory> mem;
  };
  av_buffer_ptr drm_frame_ctx;
  std::array<in_t, num_slots> in;

  gpu_timestamp_pool ts_pool;

 public:
  video_encoder_va(dcvr::vk_bundle&, const dcvr::encoder_settings& settings, uint8_t stream_index);

  bool try_present_image(vk::Image y_cbcr, vk::SemaphoreSubmitInfo info, uint8_t slot, uint64_t frame_index) override;

 protected:
  void push_frame(bool idr, uint8_t slot) override;
};
}  // namespace dcvr
