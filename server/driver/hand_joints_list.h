#pragma once

#include "history.h"
#include "packets.h"
#include "xrt/xrt_defines.h"

namespace dcvr {
struct clock_offset;

class hand_joints_list : public history<hand_joints_list, xrt_hand_joint_set> {
 public:
  const int hand_id;

  xrt_hand_joint_set interpolate(const xrt_hand_joint_set& a, const xrt_hand_joint_set& b, float t);
  xrt_hand_joint_set extrapolate(const xrt_hand_joint_set& a, const xrt_hand_joint_set& b, int64_t ta, int64_t tb, int64_t t);

  hand_joints_list(int hand_id) : hand_id(hand_id) {}

  void update_tracking(const dcvr::from_headset::hand_tracking& tracking, const clock_offset& offset);
};
}  // namespace dcvr
