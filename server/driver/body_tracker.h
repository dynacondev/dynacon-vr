#pragma once

#include <atomic>
#include <unordered_map>

#include "driver/generic_tracker.h"
#include "history.h"
#include "packets.h"
#include "pose_list.h"
#include "utils/thread_safe.h"
#include "xrt/xrt_defines.h"
#include "xrt/xrt_device.h"

namespace dcvr {
class dcvr_session;
class dcvr_body_tracker;
struct clock_offset;

class body_joints_list : public history<body_joints_list, xrt_body_joint_set> {
  dcvr::from_headset::body_type type;
  dcvr_body_tracker& parent;

 public:
  body_joints_list(dcvr::from_headset::body_type type, dcvr_body_tracker& parent) : type(type), parent(parent) {}
  xrt_body_joint_set interpolate(const xrt_body_joint_set& a, const xrt_body_joint_set& b, float t);
  xrt_body_joint_set extrapolate(const xrt_body_joint_set& a, const xrt_body_joint_set& b, int64_t ta, int64_t tb, int64_t t);

  void update_tracking(const dcvr::from_headset::meta_body& tracking, const clock_offset& offset);
};

class dcvr_body_tracker : public xrt_device {
  friend body_joints_list;

  body_joints_list joints_list;
  std::vector<xrt_input> inputs_array;

  dcvr_session& cnx;

  thread_safe<xrt_body_skeleton> meta_skeleton;
  std::atomic_uint32_t meta_skeleton_generation;

 protected:
  // key is joint
  std::unordered_map<uint32_t, from_headset::body_part_mask> joint_body_parts;
  // key is joint
  std::unordered_map<uint32_t, dcvr_generic_tracker> virtual_trackers;

 public:
  using base_t = xrt_device;
  dcvr_body_tracker(xrt_device* hmd, dcvr_session& cnx, std::function<void(xrt_device&)> device_add_callback);

  xrt_result_t update_inputs();
  xrt_result_t get_body_skeleton(xrt_input_name body_tracking_type, xrt_body_skeleton* out_value);
  xrt_result_t get_body_joints(xrt_input_name body_tracking_type, int64_t at_timestamp_ns, xrt_body_joint_set* out_value);

  void update_tracking(const from_headset::meta_body&, const clock_offset&);
  void update_skeleton(const from_headset::meta_body_skeleton&);

  void operator()(const from_headset::settings_changed& settings);
};

}  // namespace dcvr
