#include "view_list.h"

#include "xrt_cast.h"

namespace dcvr {

void view_list::update_tracking(const from_headset::tracking& tracking, const clock_offset& offset) {
  if (not std::ranges::contains(tracking.device_poses, device_id::HEAD, &from_headset::tracking::pose::device))
    return;

  std::lock_guard lock(mutex);
  flags = tracking.view_flags;

  for (size_t eye = 0; eye < 2; ++eye) {
    poses[eye] = xrt_cast(tracking.views[eye].pose);
    fovs[eye] = xrt_cast(tracking.views[eye].fov);
  }

  head_poses.update_tracking(tracking, offset);
}

std::pair<XrTime, tracked_views> view_list::get_at(XrTime at_timestamp_ns) {
  std::lock_guard lock(mutex);
  auto [t, pose] = head_poses.get_at(at_timestamp_ns);
  return {
      t,
      tracked_views{
          .flags = flags,
          .relation = pose,
          .poses = poses,
          .fovs = fovs,
      },

  };
}
}  // namespace dcvr
