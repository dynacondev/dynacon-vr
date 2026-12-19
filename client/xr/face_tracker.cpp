#include "face_tracker.h"

#include "xr/instance.h"
#include "xr/system.h"

xr::face_tracker_type xr::face_tracker_supported(xr::instance& instance, xr::system& system) {
  if (instance.has_extension(XR_FB_FACE_TRACKING2_EXTENSION_NAME)) {
    auto properties = system.fb_face_tracking2_properties();
    if (properties.supportsVisualFaceTracking)
      return xr::face_tracker_type::fb;
  }

  return xr::face_tracker_type::none;
}

xr::face_tracker xr::make_face_tracker(xr::instance& instance, xr::system& system, xr::session& session) {
  if (instance.has_extension(XR_FB_FACE_TRACKING2_EXTENSION_NAME)) {
    auto properties = system.fb_face_tracking2_properties();
    if (properties.supportsVisualFaceTracking)
      return xr::face_tracker(std::in_place_type_t<xr::fb_face_tracker2>(), instance, session);
  }

  return std::monostate();
}
