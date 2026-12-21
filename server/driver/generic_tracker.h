#pragma once

#include "history.h"
#include "xrt/xrt_device.h"

namespace dcvr {
class dcvr_session;
struct clock_offset;

class tracker_pose_list : public history<tracker_pose_list, xrt_space_relation> {
 public:
  xrt_space_relation interpolate(const xrt_space_relation& a, const xrt_space_relation& b, float t);
  xrt_space_relation extrapolate(const xrt_space_relation& a, const xrt_space_relation& b, int64_t ta, int64_t tb, int64_t t);

  tracker_pose_list() = default;

  void update_tracking(XrTime produced_timestamp, XrTime timestamp, const xrt_space_relation& pose, const clock_offset& offset);
};

class dcvr_generic_tracker : public xrt_device {
  tracker_pose_list poses;
  xrt_input pose_input;

  dcvr_session& cnx;
  bool enabled = true;

 public:
  using base_t = xrt_device;
  dcvr_generic_tracker(std::string name, xrt_device* hmd, dcvr_session& cnx);

  xrt_result_t update_inputs();
  xrt_result_t get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* out_relation);

  void update_tracking(XrTime produced_timestamp, XrTime timestamp, const xrt_space_relation& pose, const clock_offset& offset);

  void set_enabled(bool enabled);
};
}  // namespace dcvr
