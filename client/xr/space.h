#pragma once

#include <openxr/openxr.h>

#include "utils/handle.h"

namespace xr {
using space = utils::handle<XrSpace, xrDestroySpace>;

enum class spaces {
  world,
  view,
  eye_gaze,
  grip_left,
  grip_right,
  aim_left,
  aim_right,
  palm_left,
  palm_right,
  // hand_interaction_ext
  pinch_left,
  pinch_right,
  poke_left,
  poke_right,

  count
};
}  // namespace xr
