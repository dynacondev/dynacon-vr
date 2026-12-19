#pragma once

#include <magic_enum_containers.hpp>
#include <mutex>

#include "packets.h"

namespace dcvr {
class dcvr_connection;
class tracking_control {
  static constexpr std::chrono::milliseconds step{1000};
  struct requests {
    XrDuration min_prediction = std::numeric_limits<XrDuration>::max();
    XrDuration max_prediction = std::numeric_limits<XrDuration>::lowest();
  };

  std::mutex mutex;
  magic_enum::containers::array<device_id, requests> reqs;
  XrDuration motions_to_photons = 0;
  to_headset::tracking_control last_control;

  dcvr_connection& cnx;

 public:
  std::chrono::steady_clock::time_point next;

  tracking_control(dcvr_connection& cnx) : cnx(cnx), next(std::chrono::steady_clock::now() + step) {}
  bool advance(std::chrono::steady_clock::time_point now);
  void add_request(device_id device, int64_t now, int64_t at_ns, int64_t produced_ns);

  void resolve(XrDuration frame_time, XrDuration latency);
};
}  // namespace dcvr
