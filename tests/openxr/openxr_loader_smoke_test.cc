#include <cassert>
#include <cstdint>

#include "openxr/openxr.h"

static_assert(XR_VERSION_MAJOR(XR_CURRENT_API_VERSION) == 1);
static_assert(XR_VERSION_MINOR(XR_CURRENT_API_VERSION) == 1);

namespace {

void check_loader() {
  // No runtime is installed in the build environment, so only loader-local
  // queries are exercised: this one scans layer manifests, no runtime needed.
  uint32_t count = 0;
  const XrResult result = xrEnumerateApiLayerProperties(0, &count, nullptr);
  assert(result == XR_SUCCESS);
}

}  // namespace

int main() {
  check_loader();
  return 0;
}
