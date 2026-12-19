#pragma once

#include <array>

#include "video_encoder.h"
#include "vk/allocation.h"

namespace dcvr {

class video_encoder_raw : public video_encoder {
  vk_bundle& vk;
  vk::raii::CommandPool cmd_pool;

  struct in_t {
    vk::raii::Fence fence = nullptr;
    vk::raii::CommandBuffer cmd = nullptr;
    buffer_allocation buffer;
    // True while the sender thread may still transmit this slot's
    // buffer (see encode()): present polls it so the commit thread
    // never overwrites a buffer still being sent.
    std::atomic<bool> sender_busy = false;
  };
  std::array<in_t, num_slots> in;

 public:
  video_encoder_raw(dcvr::vk_bundle& vk, const encoder_settings& settings, uint8_t stream_idx);

  bool try_present_image(vk::Image y_cbcr, vk::SemaphoreSubmitInfo info, uint8_t slot, uint64_t frame_index) override;

  std::optional<data> encode(uint8_t slot, uint64_t frame_id) override;
};
}  // namespace dcvr
