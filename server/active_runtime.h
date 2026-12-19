#pragma once

#include <unistd.h>

#include <filesystem>
#include <vector>

namespace dcvr {

class active_runtime {
  std::vector<std::filesystem::path> active_runtime_json;
  std::filesystem::path openvr_manifest;
  pid_t pid;

 public:
  active_runtime();
  active_runtime(const active_runtime&) = delete;
  active_runtime& operator=(const active_runtime&) = delete;
  ~active_runtime();

  static std::vector<std::filesystem::path> manifest_path();
  static std::filesystem::path openvr_compat_path();

  static void cleanup_openxr();
};
}  // namespace dcvr
