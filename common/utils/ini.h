#pragma once

#include <charconv>
#include <istream>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace dcvr {
class ini {
 public:
  struct key_value {
    std::string_view section;
    std::string_view key;
    std::string_view value;
  };

 private:
  std::string contents;
  std::vector<key_value> lines;

 public:
  ini() = default;
  ini(ini&&) = default;
  ini(const ini&) = delete;
  ini& operator=(ini&&) = default;
  ini& operator=(const ini&) = delete;

  ini(std::istream& file);

  std::optional<std::string_view> get_optional(std::string_view section, std::string_view key) const;

  template <typename T>
  T get(std::string_view section, std::string_view key, const T& default_value = T{}) const {
    using return_type = std::decay_t<T>;

    auto value = get_optional(section, key);

    if (not value)
      return default_value;

    if constexpr (std::is_same_v<return_type, std::string_view>)
      return *value;

    if constexpr (std::is_same_v<return_type, std::string>)
      return std::string{*value};

    if constexpr (std::is_integral_v<return_type>) {
      return_type v;
      if (std::from_chars(value->data(), value->data() + value->size(), v).ec != std::errc{})
        return default_value;

      return v;
    }
  }
};
}  // namespace dcvr
