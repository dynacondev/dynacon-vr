#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>

namespace dcvr {

struct application {
  std::string name;
  std::string exec;
  std::optional<std::filesystem::path> icon_path;
  std::optional<std::string> path;
};

std::unordered_map<std::string, application> list_applications();
}  // namespace dcvr
