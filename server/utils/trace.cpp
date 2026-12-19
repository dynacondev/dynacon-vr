#include "trace.h"

#include "util/u_trace_marker.h"

namespace dcvr::trace {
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
}  // namespace dcvr::trace
