#pragma once

#include <cstdint>
#include <mutex>

#include "packets.h"
#include "pose_list.h"
#include "xrt/xrt_defines.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_tracking.h"

namespace dcvr {
class dcvr_session;

class dcvr_eye_tracker : public xrt_device {
  xrt_tracking_origin origin;
  std::mutex mutex;
  xrt_input gaze_input;
  pose_list gaze;
  dcvr_session& cnx;

 public:
  using base_t = xrt_device;
  dcvr_eye_tracker(dcvr_session&);

  xrt_result_t update_inputs();
  void update_tracking(const from_headset::tracking&, const clock_offset&);

  xrt_result_t get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* out_relation);
};
}  // namespace dcvr
