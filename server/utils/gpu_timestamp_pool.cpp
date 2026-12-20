#include "gpu_timestamp_pool.h"

#include "vk_bundle.h"

namespace dcvr {
gpu_timestamp_pool::gpu_timestamp_pool([[maybe_unused]] dcvr::vk_bundle& vk,
                                       [[maybe_unused]] uint32_t queue_family_index,
                                       [[maybe_unused]] uint32_t slot_count,
                                       [[maybe_unused]] const std::string& name) {
  // Tracing removed: GPU timestamp pool stays disabled.
}

void gpu_timestamp_pool::cmd_begin(const vk::raii::CommandBuffer& cmd, uint8_t slot, uint64_t frame_index, vk::PipelineStageFlagBits2 stage) {
  (void)cmd;
  (void)slot;
  (void)frame_index;
  (void)stage;
}

void gpu_timestamp_pool::cmd_end(const vk::raii::CommandBuffer& cmd, uint8_t slot, vk::PipelineStageFlagBits2 stage) const {
  (void)cmd;
  (void)slot;
  (void)stage;
}

std::optional<gpu_timestamp_pool::sample> gpu_timestamp_pool::collect(uint8_t slot) {
  (void)slot;
  return std::nullopt;
}
}  // namespace dcvr
