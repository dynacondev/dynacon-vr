#pragma once

#include <variant>

#include "fb_body_tracker.h"
#include "xr/system.h"

namespace xr {

class instance;
class session;

using body_tracker = std::variant<std::monostate, xr::fb_body_tracker>;

body_tracker make_body_tracker(xr::instance&, xr::system&, xr::session&);

body_tracker_type body_tracker_supported(xr::instance&, xr::system&);

}  // namespace xr
