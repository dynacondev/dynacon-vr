#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace utils {
struct backtrace_entry {
  std::string library;
  uintptr_t library_base;
  uintptr_t pc;
};

std::vector<backtrace_entry> backtrace(size_t max = 10);
}  // namespace utils
