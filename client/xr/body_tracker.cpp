#include "body_tracker.h"

#include <openxr/openxr.h>

#include "xr/fb_body_tracker.h"
#include "xr/instance.h"
#include "xr/system.h"

xr::body_tracker_type xr::body_tracker_supported(xr::instance& instance, xr::system& system) {
  if (instance.has_extension(XR_FB_BODY_TRACKING_EXTENSION_NAME)) {
    if (instance.has_extension(XR_META_BODY_TRACKING_FULL_BODY_EXTENSION_NAME) and system.meta_body_tracking_properties().supportsFullBodyTracking)
      return body_tracker_type::meta;
    if (system.fb_body_tracking_properties().supportsBodyTracking)
      return body_tracker_type::fb;
  }

  return xr::body_tracker_type::none;
}

xr::body_tracker xr::make_body_tracker(xr::instance& instance, xr::system& system, xr::session& session) {
  switch (body_tracker_supported(instance, system)) {
    case body_tracker_type::meta:
      return xr::body_tracker(std::in_place_type_t<xr::fb_body_tracker>(),
                              instance,
                              session,
                              true);
    case body_tracker_type::fb:
      return xr::body_tracker(std::in_place_type_t<xr::fb_body_tracker>(),
                              instance,
                              session,
                              false);
    default:
      break;
  }

  return std::monostate();
}
