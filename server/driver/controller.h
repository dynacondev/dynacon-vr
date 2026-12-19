#pragma once

#include <mutex>
#include <vector>

#include "hand_joints_list.h"
#include "pose_list.h"
#include "xrt/xrt_device.h"

namespace dcvr {
class dcvr_session;

class dcvr_controller : public xrt_device {
  std::mutex mutex;

  pose_list grip;
  pose_list aim;
  pose_list palm;
  pose_list pinch_ext;
  pose_list poke_ext;
  hand_joints_list joints;

  std::vector<xrt_input> inputs_staging;
  std::vector<xrt_input> inputs_array;
  std::vector<xrt_output> outputs_array;

  dcvr::dcvr_session* cnx;

 public:
  using base_t = xrt_device;
  dcvr_controller(xrt_device_name name, int hand_id, xrt_device* hmd, dcvr::dcvr_session* cnx);

  xrt_result_t update_inputs();

  xrt_result_t get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* out_relation);
  xrt_result_t get_hand_tracking(xrt_input_name name, int64_t desired_timestamp_ns, xrt_hand_joint_set* out_value, int64_t* out_timestamp_ns);

  xrt_result_t set_output(xrt_output_name name, const xrt_output_value* value);

  void set_inputs(const from_headset::inputs&, const clock_offset&);

  void set_derived_pose(const from_headset::derived_pose&);
  void update_tracking(const from_headset::tracking&, const clock_offset&);
  void update_hand_tracking(const from_headset::hand_tracking&, const clock_offset&);

  void reset_history();
};

}  // namespace dcvr
