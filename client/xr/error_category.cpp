#include <system_error>

#include "xr/check.h"
#include "xr/to_string.h"

namespace {
struct : std::error_category {
  const char* name() const noexcept override {
    return "openxr";
  }

  std::string message(int condition) const override {
    return xr::to_string(static_cast<XrResult>(condition));
  }
} openxr_error_category;
}  // namespace

const std::error_category& xr::error_category() {
  return openxr_error_category;
}
