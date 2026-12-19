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

#include "wivrn_trace.h"

#include "util/u_trace_marker.h"

namespace wivrn::trace {
void init() {
  u_trace_marker_init();
}
void flush_session() {}
void shutdown() {}
bool is_enabled() {
  return false;
}
void set_calibration_source(::vk_bundle*) {}
::vk_bundle* calibration_source() {
  return nullptr;
}
void instant_feedback(const char*, int64_t, uint64_t, uint8_t) {}
void gpu_slice(gpu_track, const char*, int64_t, int64_t, uint64_t, uint8_t) {}
scope::scope(cpu_track which, uint8_t stream, uint64_t frame, const char* name) : which(which), stream(stream), frame(frame), name(name), begin_ns(0), active(false) {}
scope::~scope() {}
void cpu_instant(cpu_track, const char*, uint64_t, uint8_t) {}
void cpu_begin(cpu_track, uint8_t, uint64_t, const char*) {}
void cpu_end(cpu_track, uint8_t, uint64_t, const char*) {}
}  // namespace wivrn::trace
