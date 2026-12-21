#include "strings.h"

std::vector<std::string> utils::split(std::string_view s, std::string_view sep) {
  std::string::size_type i = 0;
  std::vector<std::string> v;

  while (true) {
    auto j = s.find_first_of(sep, i);
    if (j == std::string_view::npos) {
      v.emplace_back(s.substr(i));
      return v;
    }

    v.emplace_back(s.substr(i, j - i));
    i = j + 1;
  }
}
