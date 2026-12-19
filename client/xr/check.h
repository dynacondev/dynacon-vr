#pragma once

#include <openxr/openxr.h>

#include <system_error>

namespace xr {
const std::error_category& error_category();
}

static inline XrResult check(XrResult result, const char* statement) {
  if (!XR_SUCCEEDED(result))
    throw std::system_error(result, xr::error_category(), statement);

  return result;
}

static inline XrResult check(XrResult result, const char* /*statement*/, const char* message) {
  if (!XR_SUCCEEDED(result))
    throw std::system_error(result, xr::error_category(), message);

  return result;
}

#define CHECK_XR(result, ...) check(result, #result __VA_OPT__(, ) __VA_ARGS__)
