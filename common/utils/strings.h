#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace utils {
std::vector<std::string> split(std::string_view s, std::string_view = "\n");

// https://www.cppstories.com/2021/heterogeneous-access-cpp20/
struct string_hash {
  using is_transparent = void;
  [[nodiscard]] size_t operator()(const char* txt) const {
    return std::hash<std::string_view>{}(txt);
  }
  [[nodiscard]] size_t operator()(std::string_view txt) const {
    return std::hash<std::string_view>{}(txt);
  }
  [[nodiscard]] size_t operator()(const std::string& txt) const {
    return std::hash<std::string>{}(txt);
  }
};

}  // namespace utils
