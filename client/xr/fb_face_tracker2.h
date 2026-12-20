#pragma once

#include <openxr/openxr.h>

#include "packets.h"
#include "utils/handle.h"

namespace xr {
class instance;
class session;

class fb_face_tracker2 : public utils::handle<XrFaceTracker2FB> {
  PFN_xrGetFaceExpressionWeights2FB xrGetFaceExpressionWeights2FB{};

 public:
  using packet_type = dcvr::from_headset::tracking::fb_face2;
  fb_face_tracker2(instance& inst, session& s);

  void get_weights(XrTime time, packet_type& out_expressions);
};
}  // namespace xr
