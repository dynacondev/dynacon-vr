#include "generic_tracker.h"

#include <format>

#include "util/u_device_id.h"
#include "util/u_logging.h"
#include "utils/method.h"
#include "session.h"
#include "xrt/xrt_defines.h"
#include "xrt/xrt_results.h"

namespace dcvr {

xrt_space_relation tracker_pose_list::interpolate(const xrt_space_relation& a, const xrt_space_relation& b, float t) {
  return pose_list::interpolate(a, b, t);
}

xrt_space_relation tracker_pose_list::extrapolate(const xrt_space_relation& a, const xrt_space_relation& b, int64_t ta, int64_t tb, int64_t t) {
  return pose_list::extrapolate(a, b, ta, tb, t);
}

void tracker_pose_list::update_tracking(XrTime produced_timestamp, XrTime timestamp, const xrt_space_relation& pose, const clock_offset& offset) {
  add_sample(produced_timestamp, timestamp, pose, offset);
}

dcvr_generic_tracker::dcvr_generic_tracker(std::string name, xrt_device* hmd, dcvr_session& cnx) : xrt_device{
                                                                                                          .id = u_device_id_generate(),
                                                                                                          .name = XRT_DEVICE_VIVE_TRACKER,
                                                                                                          .device_type = XRT_DEVICE_TYPE_GENERIC_TRACKER,
                                                                                                          .hmd = nullptr,
                                                                                                          .tracking_origin = hmd->tracking_origin,
                                                                                                          .supported = {
                                                                                                              .orientation_tracking = true,
                                                                                                              .position_tracking = true,
                                                                                                          },
                                                                                                          .update_inputs = method_pointer<&dcvr_generic_tracker::update_inputs>,
                                                                                                          .get_tracked_pose = method_pointer<&dcvr_generic_tracker::get_tracked_pose>,
                                                                                                          .destroy = [](xrt_device*) {},
                                                                                                      },
                                                                                                      cnx(cnx) {
  auto unique_name = std::format("DCVR generic tracker ({})", name);
  strlcpy(str, unique_name.c_str(), std::size(str));
  {
    std::string serial{};
    serial.reserve(name.size());
    std::ranges::transform(name, std::back_inserter(serial), [](auto c) { return tolower(c); });
    std::ranges::replace(serial, ' ', '-');
    auto unique_serial = std::format("dcvr-{}", serial);
    strlcpy(this->serial, unique_serial.c_str(), std::size(this->serial));
  }

  pose_input.name = XRT_INPUT_GENERIC_TRACKER_POSE;
  pose_input.active = true;

  inputs = &pose_input;
  input_count = 1;
}

xrt_result_t dcvr_generic_tracker::update_inputs() {
  return XRT_SUCCESS;
}

xrt_result_t dcvr_generic_tracker::get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation* res) {
  XrTime production_timestamp;

  if (!enabled) {
    *res = XRT_SPACE_RELATION_ZERO;
    return XRT_ERROR_INPUT_UNSUPPORTED;
  }

  if (name == XRT_INPUT_GENERIC_TRACKER_POSE) {
    std::tie(production_timestamp, *res) = poses.get_at(at_timestamp_ns);

    cnx.add_tracking_request(device_id::BODY, at_timestamp_ns, production_timestamp);
    return XRT_SUCCESS;
  }

  U_LOG_XDEV_UNSUPPORTED_INPUT(this, u_log_get_global_level(), name);
  return XRT_ERROR_INPUT_UNSUPPORTED;
}

void dcvr_generic_tracker::update_tracking(XrTime produced_timestamp, XrTime timestamp, const xrt_space_relation& pose, const clock_offset& offset) {
  poses.update_tracking(produced_timestamp, timestamp, pose, offset);
}

void dcvr_generic_tracker::set_enabled(bool enabled) {
  this->enabled = enabled;
}
}  // namespace dcvr
