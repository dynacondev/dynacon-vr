#pragma once

#include <array>
#include <mutex>

#include "packets.h"
#include "xrt/xrt_defines.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_tracking.h"

namespace dcvr {
class dcvr_session;

// A gamepad forwarded from the headset, exposed as an OpenXR xbox_controller (/user/gamepad).
// Inputs stay inactive until the headset reports a gamepad is connected.
class dcvr_gamepad : public xrt_device {
  std::mutex mutex;
  bool connected = false;

  xrt_tracking_origin origin;
  std::array<xrt_input, 18> inputs_array;
  std::array<xrt_input, 18> inputs_staging;  // written from the network thread, published by update_inputs
  std::array<xrt_output, 4> outputs_array;

  dcvr::dcvr_session* cnx;

 public:
  using base_t = xrt_device;
  dcvr_gamepad(dcvr::dcvr_session& cnx);

  xrt_result_t update_inputs();
  xrt_result_t get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* out_relation);
  xrt_result_t set_output(xrt_output_name name, const xrt_output_value* value);

  // Update from a forwarded inputs packet (gamepad device_ids).
  void set_inputs(const from_headset::inputs&);
  void set_connected(bool);
};

}  // namespace dcvr
