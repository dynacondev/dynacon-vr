#include "eye_tracker.h"

#include "packets.h"
#include "session.h"
#include "util/u_device_id.h"
#include "util/u_logging.h"
#include "util/u_tracking_origin_id.h"
#include "utils/method.h"
#include "xrt/xrt_defines.h"
#include "xrt/xrt_device.h"
#include <cstdint>
#include <openxr/openxr.h>

namespace dcvr {

dcvr_eye_tracker::dcvr_eye_tracker(dcvr_session& cnx) : xrt_device{
                                                            .id = u_device_id_generate(),
                                                            .name = XRT_DEVICE_EYE_GAZE_INTERACTION,
                                                            .device_type = XRT_DEVICE_TYPE_EYE_TRACKER,
                                                            .str = "DCVR Eye Tracker",
                                                            .serial = "DCVR Eye Tracker",
                                                            .tracking_origin = &origin,
                                                            .input_count = 1,
                                                            .inputs = &gaze_input,
                                                            .supported = {
                                                                .eye_gaze = true,
                                                            },
                                                            .update_inputs = method_pointer<&dcvr_eye_tracker::update_inputs>,
                                                            .get_tracked_pose = method_pointer<&dcvr_eye_tracker::get_tracked_pose>,
                                                            .destroy = [](xrt_device*) {},
                                                        },
                                                        origin{
                                                            .id = u_tracking_origin_id_generate(),
                                                            .name = "DCVR eye tracker origin",
                                                            .type = XRT_TRACKING_TYPE_ATTACHABLE,
                                                            .initial_offset = XRT_POSE_IDENTITY,
                                                        },
                                                        gaze_input{
                                                            .active = true,
                                                            .name = XRT_INPUT_GENERIC_EYE_GAZE_POSE,
                                                        },
                                                        gaze(device_id::EYE_GAZE),
                                                        cnx(cnx) {
}

xrt_result_t dcvr_eye_tracker::update_inputs() {
  return XRT_SUCCESS;
}

xrt_result_t dcvr_eye_tracker::get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* out_relation) {
  if (name == XRT_INPUT_GENERIC_EYE_GAZE_POSE) {
    if (auto [min, max] = gaze.get_bounds(); min <= max)
      at_timestamp_ns = std::clamp(at_timestamp_ns, min, max);
    auto [production_timestamp, relation] = gaze.get_at(at_timestamp_ns);
    *out_relation = relation;
    cnx.add_tracking_request(device_id::EYE_GAZE, at_timestamp_ns, production_timestamp);
    return XRT_SUCCESS;
  }

  U_LOG_XDEV_UNSUPPORTED_INPUT(this, u_log_get_global_level(), name);
  return XRT_ERROR_INPUT_UNSUPPORTED;
}

void dcvr_eye_tracker::update_tracking(const from_headset::tracking& tracking, const clock_offset& offset) {
  gaze.update_tracking(tracking, offset);
}
}  // namespace dcvr
