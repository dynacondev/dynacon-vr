#pragma once

#include <any>
#include <filesystem>
#include <string_view>
#include <variant>
#include <vector>

namespace dcvr {

namespace vdf {
struct string {
  std::string_view data;

  bool operator==(const char*) const;
};

struct keyvalue {
  string key;
  std::variant<string, std::vector<keyvalue>> value;
};

struct root : public keyvalue {
  root(const std::filesystem::path&);

 private:
  std::any opaque;
};
}  // namespace vdf

}  // namespace dcvr
