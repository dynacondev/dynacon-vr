#pragma once

#include <openxr/openxr.h>

#include "xrt/xrt_defines.h"

xrt_pose xrt_cast(const XrPosef&);
xrt_vec3 xrt_cast(const XrVector3f&);
xrt_quat xrt_cast(const XrQuaternionf&);
xrt_fov xrt_cast(const XrFovf&);

XrPosef xrt_cast(const xrt_pose&);
XrFovf xrt_cast(const xrt_fov&);

xrt_space_relation_flags from_pose_flags(uint8_t in_flags);
