#pragma once

#include <openxr/openxr.h>

#include "utils/handle.h"
#include "packets.h"

namespace xr {
class instance;
class session;

class fb_body_tracker : public utils::handle<XrBodyTrackerFB> {
  PFN_xrRequestBodyTrackingFidelityMETA xrRequestBodyTrackingFidelityMETA{};
  PFN_xrLocateBodyJointsFB xrLocateBodyJointsFB{};
  PFN_xrGetBodySkeletonFB xrGetBodySkeletonFB{};

  XrBodyJointSetFB joint_set{};
  uint32_t last_sent_skeleton_generation = static_cast<uint32_t>(-1);
  uint32_t skeleton_generation = 0;

 public:
  using packet_type = dcvr::from_headset::meta_body;

  fb_body_tracker(instance& inst, session& s, bool full_body);

  packet_type locate_spaces(XrTime time, XrSpace reference);
  bool should_send_skeleton();
  dcvr::from_headset::meta_body_skeleton get_skeleton() noexcept(false);
};
}  // namespace xr
