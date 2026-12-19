#pragma once

#include <variant>

#include "fb_face_tracker2.h"
#include "xr/system.h"

namespace xr {

class instance;
class session;

using face_tracker = std::variant<std::monostate, xr::fb_face_tracker2>;

face_tracker make_face_tracker(xr::instance&, xr::system&, xr::session&);

face_tracker_type face_tracker_supported(xr::instance&, xr::system&);

}  // namespace xr
