#include <cassert>
#include <string>

#include "spdlog/fmt/fmt.h"
#include "spdlog/spdlog.h"

namespace {

void check_logging() {
  std::string s = fmt::format("hello {}", 42);
  assert(s == "hello 42");
  spdlog::debug("smoke debug {}", 1);
  spdlog::info("smoke info {}", 2);
  spdlog::warn("smoke warn {}", 3);
}

}  // namespace

int main() {
  check_logging();
  return 0;
}
