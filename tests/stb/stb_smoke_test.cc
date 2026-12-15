#include <cassert>
#include <cstdint>
#include <cstdlib>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {

// Minimal 1x1 24-bit BMP: 14-byte file header + 40-byte DIB + 4-byte pixel row.
const std::uint8_t kBmp[] = {
    0x42,
    0x4d,
    0x3a,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x36,
    0x00,
    0x00,
    0x00,
    0x28,
    0x00,
    0x00,
    0x00,
    0x01,
    0x00,
    0x00,
    0x00,
    0x01,
    0x00,
    0x00,
    0x00,
    0x01,
    0x00,
    0x18,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x04,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0xff,
    0x00,
};

void check_decode_encode() {
  int w = 0;
  int h = 0;
  int comp = 0;
  stbi_uc* pixels = stbi_load_from_memory(kBmp, sizeof(kBmp), &w, &h, &comp, 3);
  assert(pixels != nullptr);
  assert(w == 1 && h == 1);
  stbi_image_free(pixels);

  const stbi_uc rgb[3] = {0xff, 0x00, 0x00};
  int png_len = 0;
  unsigned char* png = stbi_write_png_to_mem(rgb, 0, 1, 1, 3, &png_len);
  assert(png != nullptr);
  assert(png_len > 0);
  STBIW_FREE(png);
}

}  // namespace

int main() {
  check_decode_encode();
  return 0;
}
