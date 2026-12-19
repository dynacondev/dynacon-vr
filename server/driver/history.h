#pragma once

#include <openxr/openxr.h>

#include <algorithm>
#include <cstddef>
#include <mutex>

#include "clock_offset.h"
#include "util/u_time.h"

namespace dcvr {

template <typename Derived, typename Data, size_t MaxSamples = 10>
class history {
  struct TimedData : public Data {
    XrTime produced_timestamp;
    XrTime at_timestamp_ns;
  };
  std::array<TimedData, MaxSamples> data{};

  std::mutex mutex;

 protected:
  // return true if object is active (last request is not too old)
  void add_sample(XrTime produced_timestamp, XrTime timestamp, const Data& sample, const clock_offset& offset) {
    XrTime produced = offset.from_headset(produced_timestamp);
    XrTime t = offset.from_headset(timestamp);
    std::lock_guard lock(mutex);

    TimedData* target = data.data();
    if (offset) {
      for (auto& item : data) {
        // Discard reordered packets
        if (item.produced_timestamp > produced)
          return;

        if (std::abs(item.at_timestamp_ns - t) < 2'000'000) {
          target = &item;
          break;
        }

        if (item.at_timestamp_ns < target->at_timestamp_ns)
          target = &item;
      }
    }
    *target = TimedData(sample, produced, t);
  }

 public:
  std::pair<XrTime, Data> get_at(XrTime at_timestamp_ns) {
    std::lock_guard lock(mutex);

    TimedData* before = nullptr;
    TimedData* after = nullptr;

    for (auto& item : data) {
      if (not item.at_timestamp_ns)
        continue;
      if (item.at_timestamp_ns < at_timestamp_ns) {
        if (not before or before->at_timestamp_ns < item.at_timestamp_ns)
          before = &item;
      } else {
        if (not after or after->at_timestamp_ns > item.at_timestamp_ns)
          after = &item;
      }
    }

    XrTime produced = 0;
    if (after)
      produced = std::max(produced, after->produced_timestamp);
    if (before)
      produced = std::max(produced, before->produced_timestamp);

    if (before and after) {
      float t = float(at_timestamp_ns - before->at_timestamp_ns) /
                (after->at_timestamp_ns - before->at_timestamp_ns);
      return {produced, static_cast<Derived*>(this)->interpolate(*before, *after, t)};
    }

    if (before) {
      if (at_timestamp_ns > before->at_timestamp_ns + U_TIME_1S_IN_NS)
        return {};
      return {produced, *before};
    }

    if (after)
      return {produced, *after};

    return {};
  }
  void reset() {
    std::lock_guard lock(mutex);
    data.fill({});
  }
};
}  // namespace dcvr
