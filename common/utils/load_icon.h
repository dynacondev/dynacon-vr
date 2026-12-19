#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace dcvr {

// An icon normalized to PNG bytes (the application_icon IPC payload).
struct icon_png {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t bpp = 0;
  std::vector<std::byte> png_data;
};

// Loads the best icon from an image file and returns it as PNG bytes: SVG via
// the hermetic resvg C ABI (//third_party/resvg:c_api), ICO/ZIP/PNG via the
// Rust icon crate (//third_party/dcvr_icons), which also performs the
// best-icon ranking (highest bpp, then largest area). Results are cached per
// path. Throws std::runtime_error when the file is none of the above.
const icon_png& load_icon(const std::filesystem::path& filename);

}  // namespace dcvr
