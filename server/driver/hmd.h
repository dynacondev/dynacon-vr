#pragma once

#include "utils/thread_safe.h"
#include "view_list.h"
#include "xrt/xrt_compositor.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_tracking.h"
// monado main requires per-process unique tracking origin IDs; the space
// overseer rejects origins (and hence their devices) without one.
#include "util/u_tracking_origin_id.h"
#include <array>
#include <cstdint>
#include <inplace_vector.hpp>

namespace dcvr {
class dcvr_session;

struct dcvr_hmd_presence_data {
  bool value;
  int64_t change_time;
};

class dcvr_hmd : public xrt_device {
  beman::inplace_vector::inplace_vector<xrt_input, 2> inputs_array;
  xrt_hmd_parts hmd_parts{};
  xrt_tracking_origin tracking_origin{
      .id = u_tracking_origin_id_generate(),
      .name = "DCVR origin",
      .type = XRT_TRACKING_TYPE_OTHER,
      .initial_offset = {
          .orientation = {0, 0, 0, 1},
      },
  };

  view_list views;
  thread_safe<from_headset::battery> battery{};

  thread_safe<dcvr_hmd_presence_data> presence;
  thread_safe<std::array<std::optional<from_headset::visibility_mask_changed::masks>, 2>> visibility_mask;

  dcvr::dcvr_session* cnx;

  xrt_result_t get_visibility_mask(xrt_visibility_mask_type, uint32_t view_index, xrt_visibility_mask**);

 public:
  using base_t = xrt_device;
  dcvr_hmd(dcvr::dcvr_session* cnx,
           const from_headset::headset_info_packet& info);

  void set_foveated_size(uint32_t width, uint32_t height);

  xrt_result_t update_inputs();
  xrt_result_t get_tracked_pose(xrt_input_name name, int64_t at_timestamp_ns, xrt_space_relation*);
  xrt_result_t get_view_poses(const xrt_vec3* default_eye_relation,
                              int64_t at_timestamp_ns,
                              xrt_view_type view_type,
                              uint32_t view_count,
                              xrt_space_relation* out_head_relation,
                              xrt_fov* out_fovs,
                              xrt_pose* out_poses);
  xrt_result_t get_battery_status(bool* out_present,
                                  bool* out_charging,
                                  float* out_charge);

  void update_battery(const from_headset::battery&);
  void update_tracking(const from_headset::tracking&, const clock_offset&);
  void update_visibility_mask(const from_headset::visibility_mask_changed&);
  void update_presence(bool new_presence, int64_t timestamp);
};
}  // namespace dcvr
