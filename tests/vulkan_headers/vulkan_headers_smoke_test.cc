#include <cassert>

#include "vulkan/vulkan.hpp"

// Single SDK line: headers, loader, SPIRV-Reflect and VVL all ride 1.4.328.1
// (server floor is 1.4.304, so this also satisfies //server's video-encode
// and Vulkan-Hpp needs).
static_assert(VK_HEADER_VERSION >= 328, "need Vulkan-Headers 1.4.328+");

namespace {

void check_version() {
  assert(VK_API_VERSION_MAJOR(VK_API_VERSION_1_4) == 1);
  assert(VK_HEADER_VERSION_COMPLETE >= VK_MAKE_API_VERSION(0, 1, 4, 328));
}

}  // namespace

int main() {
  check_version();
  return 0;
}
