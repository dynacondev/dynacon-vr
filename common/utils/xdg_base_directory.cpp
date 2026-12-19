#include <cstdlib>
#include <filesystem>

#include "strings.h"

std::filesystem::path xdg_config_home() {
  if (const char* xdg_config_home = std::getenv("XDG_CONFIG_HOME"))
    return xdg_config_home;

  if (const char* home = std::getenv("HOME"))
    return std::filesystem::path(home) / ".config";

  return ".";
}

std::filesystem::path xdg_cache_home() {
  if (const char* xdg_cache_home = std::getenv("XDG_CACHE_HOME"))
    return xdg_cache_home;

  if (const char* home = std::getenv("HOME"))
    return std::filesystem::path(home) / ".cache";

  return ".";
}

std::filesystem::path xdg_data_home() {
  if (const char* xdg_data_home = std::getenv("XDG_DATA_HOME"); xdg_data_home and *xdg_data_home)
    return xdg_data_home;

  if (const char* home = std::getenv("HOME"))
    return std::filesystem::path(home) / ".local/share";

  return ".";
}

std::filesystem::path xdg_runtime_dir() {
  if (const char* xdg_runtime_dir = std::getenv("XDG_RUNTIME_DIR"); xdg_runtime_dir and *xdg_runtime_dir)
    return xdg_runtime_dir;

  return "/tmp";
}

std::vector<std::filesystem::path> xdg_config_dirs() {
  std::vector<std::filesystem::path> paths;

  if (const char* xdg_config_dirs = std::getenv("XDG_CONFIG_DIRS")) {
    for (const auto& path : utils::split(xdg_config_dirs, ":"))
      paths.push_back(path);
  } else {
    paths.push_back("/etc/xdg");
  }

  return paths;
}

std::vector<std::filesystem::path> xdg_data_dirs(bool include_data_home) {
  std::vector<std::filesystem::path> paths;
  if (include_data_home)
    paths.push_back(xdg_data_home());

  if (const char* xdg_config_dirs = std::getenv("XDG_DATA_DIRS")) {
    for (const auto& path : utils::split(xdg_config_dirs, ":"))
      paths.push_back(path);
  } else {
    paths.push_back("/usr/local/share");
    paths.push_back("/usr/share");
  }

  return paths;
}
