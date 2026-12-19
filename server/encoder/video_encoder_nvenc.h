#pragma once

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/dynlink_loader.h>
#include <ffnvcodec/nvEncodeAPI.h>

#include <array>
#include <vulkan/vulkan_raii.hpp>

#include "utils/gpu_timestamp_pool.h"
#include "video_encoder.h"
#include "video_encoder_nvenc_shared_state.h"

namespace dcvr {

class video_encoder_nvenc : public video_encoder {
 private:
  dcvr::vk_bundle& vk;
  vk::raii::CommandPool cmd_pool;

  std::shared_ptr<video_encoder_nvenc_shared_state> shared_state;

  void* session_handle = nullptr;
  NV_ENC_OUTPUT_PTR outputBuffer;
  NV_ENC_CONFIG config;
  NV_ENC_INITIALIZE_PARAMS init_params;

  struct in_t {
    vk::raii::Fence fence = nullptr;
    vk::raii::CommandBuffer cmd = nullptr;
    vk::raii::Buffer yuv = nullptr;
    vk::raii::DeviceMemory mem = nullptr;
    NV_ENC_REGISTERED_PTR nvenc_resource;
  };
  std::array<in_t, num_slots> in;

  gpu_timestamp_pool ts_pool;

  float fps;
  uint64_t bitrate;
  int bytesPerPixel = 1;

  NV_ENC_RC_PARAMS get_rc_params(uint64_t bitrate, float framerate);
  void set_init_params_fps(float framerate);

 public:
  video_encoder_nvenc(dcvr::vk_bundle& vk, const encoder_settings& settings, uint8_t stream_idx);
  ~video_encoder_nvenc();

  bool try_present_image(vk::Image y_cbcr, vk::SemaphoreSubmitInfo info, uint8_t slot, uint64_t frame_index) override;
  std::optional<data> encode(uint8_t slot, uint64_t frame_index) override;

  static std::array<int, 2> get_max_size(video_codec);
};

}  // namespace dcvr
