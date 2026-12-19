/*
 * WiVRn VR streaming
 * Copyright (C) 2026  WiVRn Contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "gpu_timestamp_pool.h"
#include "wivrn_vk_bundle.h"

namespace wivrn {
gpu_timestamp_pool::gpu_timestamp_pool([[maybe_unused]] wivrn::vk_bundle& vk,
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
}  // namespace wivrn
