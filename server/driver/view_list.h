#pragma once

#include <openxr/openxr.h>

#include <array>
#include <mutex>

#include "pose_list.h"

namespace dcvr {

struct tracked_views {
  XrViewStateFlags flags;
  xrt_space_relation relation = XRT_SPACE_RELATION_ZERO;
  std::array<xrt_pose, 2> poses;
  std::array<xrt_fov, 2> fovs;
};

class view_list {
  pose_list head_poses{device_id::HEAD};
  std::mutex mutex;
  XrViewStateFlags flags{};
  std::array<xrt_pose, 2> poses;
  std::array<xrt_fov, 2> fovs;

 public:
  void update_tracking(const from_headset::tracking& tracking, const clock_offset& offset);
  std::pair<XrTime, tracked_views> get_at(XrTime at_timestamp_ns);
};
}  // namespace dcvr
