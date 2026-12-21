#pragma once

#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace dcvr {
struct vk_bundle;

// A begin/end GPU timestamp pair per slot, used to measure GPU-side encode and
// copy durations for tracing. Conversion to host monotonic ns goes through
// Tracing removed; pool stays disabled. If runtime tracing is off, the calibration source is missing, or
// the queue family doesn't support timestamps, the pool stays disabled and
// every method is a no-op. Default-constructed instances are also disabled,
// so members can be declared before being assigned.
class gpu_timestamp_pool {
  vk::raii::QueryPool pool = nullptr;
  std::vector<uint64_t> frame_indices;

 public:
  gpu_timestamp_pool() = default;
  gpu_timestamp_pool(dcvr::vk_bundle& vk, uint32_t queue_family_index, uint32_t slot_count, const std::string& name);

  void cmd_begin(const vk::raii::CommandBuffer& cmd, uint8_t slot, uint64_t frame_index, vk::PipelineStageFlagBits2 stage);
  void cmd_end(const vk::raii::CommandBuffer& cmd, uint8_t slot, vk::PipelineStageFlagBits2 stage) const;

  struct sample {
    int64_t begin_ns;
    int64_t end_ns;
    uint64_t frame_index;
  };
  std::optional<sample> collect(uint8_t slot);
};
}  // namespace dcvr
