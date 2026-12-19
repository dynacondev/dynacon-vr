#pragma once

#include <openxr/openxr_reflection.h>

#include <format>
#include <string>

namespace xr {
#define XR_ENUM_CASE_STR(name, val) \
  case name:                        \
    return #name;
#define XR_ENUM_STR(enumType)                                               \
  constexpr const char* to_string(enumType e) {                             \
    switch (e) {                                                            \
      XR_LIST_ENUM_##enumType(XR_ENUM_CASE_STR) default : return "Unknown"; \
    }                                                                       \
  }

XR_ENUM_STR(XrResult);
XR_ENUM_STR(XrFormFactor);
XR_ENUM_STR(XrViewConfigurationType);
XR_ENUM_STR(XrEnvironmentBlendMode);
XR_ENUM_STR(XrReferenceSpaceType);
XR_ENUM_STR(XrActionType);
XR_ENUM_STR(XrEyeVisibility);
XR_ENUM_STR(XrSessionState);
XR_ENUM_STR(XrObjectType);
XR_ENUM_STR(XrStructureType);

inline std::string to_string(XrVersion version) {
  return std::format("{}.{}.{}", XR_VERSION_MAJOR(version), XR_VERSION_MINOR(version), XR_VERSION_PATCH(version));
}

}  // namespace xr
