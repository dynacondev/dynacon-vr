#include "load_icon.h"

#include <dcvr_icons.h>
#include <resvg.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>

namespace {
std::vector<std::byte> load_file(const std::filesystem::path& filename) {
  std::ifstream file(filename, std::ios::binary | std::ios::ate);
  file.exceptions(std::ios_base::badbit | std::ios_base::failbit);

  size_t size = file.tellg();
  file.seekg(0);

  std::vector<std::byte> bytes(size);

  file.read(reinterpret_cast<char*>(bytes.data()), size);
  return bytes;
}

const char* resvg_error_message(int32_t err) {
  switch (err) {
    case RESVG_ERROR_NOT_AN_UTF8_STR:
      return "not an UTF-8 string";
    case RESVG_ERROR_SVGZ_UNSUPPORTED:
      return "SVGZ is unsupported";
    case RESVG_ERROR_FILE_OPEN_FAILED:
      return "failed to open file";
    case RESVG_ERROR_MALFORMED_GZIP:
      return "malformed gzip data";
    case RESVG_ERROR_ELEMENTS_LIMIT_REACHED:
      return "elements limit reached";
    case RESVG_ERROR_INVALID_SIZE:
      return "SVG has no valid size";
    case RESVG_ERROR_PARSING_FAILED:
      return "failed to parse SVG";
    default:
      return "unknown error";
  }
}

dcvr::icon_png take_png_bytes(uint32_t width, uint32_t height, uint32_t bpp, uint8_t* png, size_t png_len) {
  std::vector<std::byte> png_data(png_len);
  memcpy(png_data.data(), png, png_len);
  dcvr_icons_free(png);
  return dcvr::icon_png{width, height, bpp, std::move(png_data)};
}

dcvr::icon_png try_load_svg(const std::vector<std::byte>& data, int size) {
  // Renders via the hermetic resvg C ABI (//third_party/resvg:c_api),
  // replacing the previous librsvg+cairo path. The document is scaled, aspect
  // preserved, into a size×size viewport and encoded as straight-alpha PNG
  // bytes (resvg emits premultiplied pixels, so un-premultiply first).

  struct deleter {
    void operator()(resvg_options* ptr) {
      resvg_options_destroy(ptr);
    }

    void operator()(resvg_render_tree* ptr) {
      resvg_tree_destroy(ptr);
    }
  };

  using resvg_options_ptr = std::unique_ptr<resvg_options, deleter>;
  using resvg_render_tree_ptr = std::unique_ptr<resvg_render_tree, deleter>;

  resvg_options_ptr opt{resvg_options_create()};
  if (!opt)
    throw std::runtime_error{"Could not create resvg options"};

  resvg_options_set_dpi(opt.get(), 96.0);
  resvg_options_load_system_fonts(opt.get());

  resvg_render_tree* raw_tree{};
  auto err = resvg_parse_tree_from_data(reinterpret_cast<const char*>(data.data()), data.size(), opt.get(), &raw_tree);
  if (err != RESVG_OK)
    throw std::runtime_error{std::string{"Could not parse SVG: "} + resvg_error_message(err)};
  resvg_render_tree_ptr tree{raw_tree};

  const auto image_size = resvg_get_image_size(tree.get());
  if (image_size.width <= 0.0f or image_size.height <= 0.0f)
    throw std::runtime_error{"SVG has no valid size"};

  // Scale-to-fit the document into the size×size viewport, anchored
  // top-left (what librsvg's render_document did).
  const auto scale = std::min(float(size) / image_size.width, float(size) / image_size.height);
  auto transform = resvg_transform_identity();
  transform.a = scale;
  transform.d = scale;

  // resvg renders premultiplied RGBA8888.
  std::vector<uint8_t> pixels(size * size * 4);
  resvg_render(tree.get(), transform, size, size, reinterpret_cast<char*>(pixels.data()));

  // Un-premultiply to straight alpha for the PNG (fully opaque and fully
  // transparent pixels pass through unchanged).
  for (size_t i = 0; i < pixels.size(); i += 4) {
    const auto a = pixels[i + 3];
    if (a == 0) {
      pixels[i + 0] = pixels[i + 1] = pixels[i + 2] = 0;
    } else if (a != 255) {
      for (int c = 0; c < 3; c++)
        pixels[i + c] = std::min<int>((pixels[i + c] * 255 + a / 2) / a, 255);
    }
  }

  uint8_t* png = nullptr;
  size_t png_len = 0;
  if (dcvr_icons_encode_png(size, size, pixels.data(), &png, &png_len) != 0)
    throw std::runtime_error{std::string{"Could not encode PNG: "} + dcvr_icons_last_error()};

  return take_png_bytes(uint32_t(size), uint32_t(size), 32, png, png_len);
}

}  // namespace

const dcvr::icon_png& dcvr::load_icon(const std::filesystem::path& filename) {
  // The launcher re-requests the application list; cache per path.
  static std::unordered_map<std::filesystem::path, icon_png> icon_cache;

  auto it = icon_cache.find(filename);
  if (it != icon_cache.end())
    return it->second;

  auto data = load_file(filename);

  try {
    return icon_cache.emplace(filename, try_load_svg(data, 256)).first->second;
  } catch (...) {
  }

  // ICO / ZIP / PNG via the Rust icon crate, which also performs the
  // best-icon ranking the consumer used to do.
  uint32_t width = 0, height = 0, bpp = 0;
  uint8_t* png = nullptr;
  size_t png_len = 0;
  if (dcvr_icons_best_png(reinterpret_cast<const uint8_t*>(data.data()), data.size(), &width, &height, &bpp, &png, &png_len) == 0)
    return icon_cache.emplace(filename, take_png_bytes(width, height, bpp, png, png_len)).first->second;

  throw std::runtime_error{"Cannot load icon: " + filename.native() + ": " + dcvr_icons_last_error()};
}
