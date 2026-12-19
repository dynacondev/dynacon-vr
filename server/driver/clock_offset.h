#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>

#include "packets.h"

namespace dcvr {

class dcvr_connection;

struct clock_offset {
  // y: headset time
  // x: server time
  // y = x+b
  int64_t b = 0;
  bool stable = false;

  operator bool() const {
    return stable;
  }

  XrTime from_headset(XrTime) const;

  XrTime to_headset(XrTime timestamp_ns) const;
};

class clock_offset_estimator {
  struct sample : public dcvr::from_headset::timesync_response {
    XrTime received;
  };

  std::mutex mutex;
  std::vector<sample> samples;
  size_t sample_index = 0;
  std::atomic<int64_t> b = 0;  // lest significant bit == stable

  std::chrono::steady_clock::time_point next_sample{};
  std::atomic<std::chrono::milliseconds> sample_interval = std::chrono::milliseconds(10);

 public:
  std::chrono::steady_clock::time_point next() const;
  void reset();
  void request_sample(std::chrono::steady_clock::time_point now, dcvr_connection& connection);
  void add_sample(const dcvr::from_headset::timesync_response& sample);

  clock_offset get_offset();
};
}  // namespace dcvr
