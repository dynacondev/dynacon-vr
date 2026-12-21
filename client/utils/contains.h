#pragma once

#include <algorithm>

namespace utils {

template <typename Rng, typename T>
bool contains(Rng&& range, const T& value) {
  if constexpr (std::is_convertible_v<T, const char*> and
                std::is_convertible_v<typename std::decay_t<Rng>::value_type, const char*>) {
    auto it = std::find_if(range.begin(), range.end(), [&](const char* i) { return strcmp(i, value) == 0; });
    return it != range.end();
  } else {
    auto it = std::find(range.begin(), range.end(), value);
    return it != range.end();
  }
}

// Check if all values of range2 are in range1
template <typename Rng1, typename Rng2>
bool contains_all(Rng1&& range1, Rng2&& range2) {
  for (const auto& i : range2) {
    if (!contains(range1, i))
      return false;
  }

  return true;
}

}  // namespace utils
