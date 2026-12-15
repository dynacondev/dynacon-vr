#include <cassert>
#include <cstdint>

#include "os/os_time.h"
#include "util/u_logging.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_results.h"

namespace {

void check_time() {
  const uint64_t now = os_monotonic_get_ns();
  assert(now > 0);
}

void check_logging() {
  U_LOG_D("smoke %d", 42);
}

void check_results() {
  assert(XRT_SUCCESS == 0);
}

}  // namespace

int main() {
  check_time();
  check_logging();
  check_results();
  return 0;
}
