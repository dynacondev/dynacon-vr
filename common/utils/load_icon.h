#pragma once

#include <filesystem>
#include <vector>

namespace dcvr {
struct icon {
  int width;
  int height;
  int bpp;
  std::vector<std::byte> png_data;
};

const std::vector<icon>& load_icon(const std::filesystem::path& filename);
}  // namespace dcvr
