#include "load_icon.h"

#include <archive.h>
#include <archive_entry.h>
#include <png.h>
#include <resvg.h>

#include <algorithm>
#include <bit>
#include <fstream>
#include <span>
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

template <typename T>
  requires std::is_integral_v<T>
T read(std::span<const std::byte>& buffer) {
  if (sizeof(T) > buffer.size())
    throw std::runtime_error{"File truncated"};

  T value;
  memcpy(&value, buffer.data(), sizeof(T));
  buffer = buffer.subspan(sizeof(T));

  static_assert(std::endian::native == std::endian::big or std::endian::native == std::endian::little);

  if constexpr (std::endian::native == std::endian::big)
    return std::byteswap(value);
  else
    return value;
}

template <typename T>
  requires std::is_integral_v<T>
std::span<const T> read(std::span<const std::byte>& buffer, size_t count) {
  if (count * sizeof(T) > buffer.size())
    throw std::runtime_error{"File truncated"};

  std::span<const T> value{reinterpret_cast<const T*>(buffer.data()), count};
  buffer = buffer.subspan(count * sizeof(T));
  return value;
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

std::vector<dcvr::icon> try_load_svg(const std::vector<std::byte>& data, int size) {
  // Renders via the hermetic resvg C ABI (//third_party/resvg:c_api), replacing
  // the previous librsvg+cairo path. Payload parity is kept: the document is
  // scaled, aspect preserved, into a size×size viewport and encoded as
  // straight-alpha PNG bytes (cairo's PNG writer un-premultiplied for us; here
  // it is done explicitly below).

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
  // Parity with the old path, where librsvg resolved fonts through
  // fontconfig: icons containing <text> keep rendering with system fonts.
  resvg_options_load_system_fonts(opt.get());

  resvg_render_tree* raw_tree{};
  auto err = resvg_parse_tree_from_data(reinterpret_cast<const char*>(data.data()), data.size(), opt.get(), &raw_tree);
  if (err != RESVG_OK)
    throw std::runtime_error{std::string{"Could not parse SVG: "} + resvg_error_message(err)};
  resvg_render_tree_ptr tree{raw_tree};

  const auto image_size = resvg_get_image_size(tree.get());
  if (image_size.width <= 0.0f or image_size.height <= 0.0f)
    throw std::runtime_error{"SVG has no valid size"};

  // Scale-to-fit the document into the size×size viewport (what librsvg's
  // render_document did), anchored top-left.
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

  png_image png{
      .version = PNG_IMAGE_VERSION,
      .width = uint32_t(size),
      .height = uint32_t(size),
      .format = PNG_FORMAT_RGBA,
  };

  std::vector<std::byte> png_data{65536};
  png_alloc_size_t png_size = png_data.size();
  int ok = png_image_write_to_memory(&png, png_data.data(), &png_size, false /* convert_to_8_bit*/, pixels.data(), size * 4, nullptr);

  if (png_size > png_data.size()) {
    png_data.resize(png_size);
    ok = png_image_write_to_memory(&png, png_data.data(), &png_size, false /* convert_to_8_bit*/, pixels.data(), size * 4, nullptr);
  } else
    png_data.resize(png_size);

  if (ok == 0)
    throw std::runtime_error{"Could not encode PNG"};

  return {{size, size, 32, std::move(png_data)}};
}

std::vector<dcvr::icon> try_load_ico(const std::vector<std::byte>& ico) {
  const uint32_t ICO_PNG_MAGIC = 0x474e5089;

  // See https://gitlab.gnome.org/GNOME/gimp/-/tree/master/plug-ins/file-ico?ref_type=heads
  auto rowstride = [](int width, int bpp) {
    int words_per_line = (width * bpp + 31) / 32;
    return words_per_line * 4;
  };

  static_assert(rowstride(1, 1) == 4);
  static_assert(rowstride(8, 1) == 4);
  static_assert(rowstride(16, 1) == 4);
  static_assert(rowstride(32, 1) == 4);
  static_assert(rowstride(33, 1) == 8);

  static_assert(rowstride(1, 4) == 4);
  static_assert(rowstride(8, 4) == 4);
  static_assert(rowstride(16, 4) == 8);
  static_assert(rowstride(32, 4) == 16);
  static_assert(rowstride(33, 4) == 20);

  static_assert(rowstride(1, 8) == 4);
  static_assert(rowstride(8, 8) == 8);
  static_assert(rowstride(16, 8) == 16);
  static_assert(rowstride(32, 8) == 32);
  static_assert(rowstride(33, 8) == 36);

  static_assert(rowstride(1, 24) == 4);
  static_assert(rowstride(8, 24) == 24);
  static_assert(rowstride(16, 24) == 48);
  static_assert(rowstride(32, 24) == 96);
  static_assert(rowstride(33, 24) == 100);

  static_assert(rowstride(1, 32) == 4);
  static_assert(rowstride(8, 32) == 32);
  static_assert(rowstride(16, 32) == 64);
  static_assert(rowstride(32, 32) == 128);
  static_assert(rowstride(33, 32) == 132);

  std::span header{ico};

  auto reserved = read<uint16_t>(header);
  auto resource_type = read<uint16_t>(header);
  auto icon_count = read<uint16_t>(header);

  if (reserved != 0 or resource_type != 1)
    throw std::runtime_error{"Cannot read icon"};

  std::vector<dcvr::icon> icons;

  for (int i = 0; i < icon_count; i++) {
    auto width = read<uint8_t>(header);
    auto height = read<uint8_t>(header);
    auto num_colors = read<uint8_t>(header);
    auto reserved = read<uint8_t>(header);  // reserved
    auto planes = read<uint16_t>(header);
    auto bpp = read<uint16_t>(header);
    auto size = read<uint32_t>(header);
    auto offset = read<uint32_t>(header);

    if (offset + size > ico.size())
      throw std::runtime_error{"Cannot read icon"};

    auto data = std::span{ico}.subspan(offset, size);
    if (reserved != 0)
      throw std::runtime_error{"Cannot read icon"};
    if (planes != 0 and planes != 1)
      throw std::runtime_error{"Cannot read icon"};

    auto magic = read<uint32_t>(data);

    if (magic == ICO_PNG_MAGIC) {
      // PNG file
      std::vector<std::byte> png_data;

      // The PNG magic has already been consumed, put it back
      png_data.insert(png_data.end(), data.begin() - 4, data.end());

      // Check if the PNG is valid
      std::vector<uint8_t> pixels;
      png_image png_ref{
          .version = PNG_IMAGE_VERSION,
          .format = PNG_FORMAT_BGRA,
      };
      if (not png_image_begin_read_from_memory(&png_ref, png_data.data(), png_data.size()))
        continue;
      // throw std::runtime_error{"Cannot read icon: " + filename.native()};

      pixels.resize(PNG_IMAGE_SIZE(png_ref));

      if (!png_image_finish_read(&png_ref, nullptr, pixels.data(), 0, nullptr)) {
        png_image_free(&png_ref);
        continue;
        // throw std::runtime_error{"Cannot read icon: " + filename.native()};
      }

      // TODO: get bit depth from PNG instead of trusting the ico header
      icons.emplace_back(png_ref.width, png_ref.height, bpp, std::move(png_data));
      png_image_free(&png_ref);
    } else if (magic == 40) {
      auto width = read<uint32_t>(data);        // Width of image in pixels
      auto height = read<uint32_t>(data);       // Height of image in pixels
      auto planes = read<uint16_t>(data);       // Must be 1
      auto bpp = read<uint16_t>(data);          // 1, 4, 8, 16, 24, 32
      auto compression = read<uint32_t>(data);  // Must be 0 for icons
      auto image_size = read<uint32_t>(data);   // Size of image (without this header)
      auto x_res = read<uint32_t>(data);
      auto y_res = read<uint32_t>(data);
      auto used_colors = read<uint32_t>(data);
      auto important_colors = read<uint32_t>(data);

      if (planes != 1 or compression != 0)
        return {};

      if (bpp != 1 and
          bpp != 4 and
          bpp != 8 and
          bpp != 16 and
          bpp != 24 and
          bpp != 32)
        return {};

      auto w = width;
      auto h = height / 2;

      std::span<const uint8_t> palette;  // BGRX

      if (bpp <= 16) {
        // Load the palette
        if (used_colors == 0)
          used_colors = 1 << bpp;

        palette = read<uint8_t>(data, used_colors * 4);
      }

      size_t xor_stride = rowstride(w, bpp);
      size_t and_stride = rowstride(w, 1);
      size_t dst_stride = 4 * w;

      std::span xor_map = read<uint8_t>(data, xor_stride * h);
      std::span and_map = read<uint8_t>(data, and_stride * h);

      std::vector<uint8_t> dest_buffer;
      dest_buffer.resize(h * dst_stride);

      switch (bpp) {
        case 1:
          for (int y = 0; y < h; y++) {
            const uint8_t* src_xor_row = xor_map.data() + xor_stride * y;
            const uint8_t* src_and_row = and_map.data() + and_stride * y;
            uint8_t* dst_row = dest_buffer.data() + dst_stride * (h - 1 - y);

            for (int x = 0, i = 0; x < w; x++) {
              int colour = (src_xor_row[x / 8] >> (7 - (x % 8))) & 0x1;
              if (colour >= used_colors)
                return {};

              uint8_t b = palette[4 * colour + 0];  // Blue
              uint8_t g = palette[4 * colour + 1];  // Green
              uint8_t r = palette[4 * colour + 2];  // Red

              // Get alpha from AND mask (0: opaque => 0xff, 1: transparent => 0)
              uint8_t a = src_and_row[x / 8] & (1 << (7 - x % 8)) ? 0 : 0xff;

              *dst_row++ = b;
              *dst_row++ = g;
              *dst_row++ = r;
              *dst_row++ = a;
            }
          }
          break;

        case 4:
          for (int y = 0; y < h; y++) {
            const uint8_t* src_xor_row = xor_map.data() + xor_stride * y;
            const uint8_t* src_and_row = and_map.data() + and_stride * y;
            uint8_t* dst_row = dest_buffer.data() + dst_stride * (h - 1 - y);

            for (int x = 0, i = 0; x < w; x++) {
              int colour = (src_xor_row[x / 2] >> (4 - 4 * (x % 2))) & 0xf;
              if (colour >= used_colors)
                return {};

              uint8_t b = palette[4 * colour + 0];  // Blue
              uint8_t g = palette[4 * colour + 1];  // Green
              uint8_t r = palette[4 * colour + 2];  // Red

              // Get alpha from AND mask (0: opaque => 0xff, 1: transparent => 0)
              uint8_t a = src_and_row[x / 8] & (1 << (7 - x % 8)) ? 0 : 0xff;

              *dst_row++ = b;
              *dst_row++ = g;
              *dst_row++ = r;
              *dst_row++ = a;
            }
          }
          break;

        case 8:
          for (int y = 0; y < h; y++) {
            const uint8_t* src_xor_row = xor_map.data() + xor_stride * y;
            const uint8_t* src_and_row = and_map.data() + and_stride * y;
            uint8_t* dst_row = dest_buffer.data() + dst_stride * (h - 1 - y);

            for (int x = 0, i = 0; x < w; x++) {
              int colour = *src_xor_row++;
              if (colour >= used_colors)
                return {};

              uint8_t b = palette[4 * colour + 0];  // Blue
              uint8_t g = palette[4 * colour + 1];  // Green
              uint8_t r = palette[4 * colour + 2];  // Red

              // Get alpha from AND mask (0: opaque => 0xff, 1: transparent => 0)
              uint8_t a = src_and_row[x / 8] & (1 << (7 - x % 8)) ? 0 : 0xff;

              *dst_row++ = b;
              *dst_row++ = g;
              *dst_row++ = r;
              *dst_row++ = a;
            }
          }
          break;

        case 16:
          for (int y = 0; y < h; y++) {
            const uint8_t* src_xor_row = xor_map.data() + xor_stride * y;
            const uint8_t* src_and_row = and_map.data() + and_stride * y;
            uint8_t* dst_row = dest_buffer.data() + dst_stride * (h - 1 - y);

            for (int x = 0, i = 0; x < w; x++) {
              int colour = (src_xor_row[1] << 8) | src_xor_row[0];
              src_xor_row += 2;

              if (colour >= used_colors)
                return {};

              uint8_t b = palette[4 * colour + 0];  // Blue
              uint8_t g = palette[4 * colour + 1];  // Green
              uint8_t r = palette[4 * colour + 2];  // Red

              // Get alpha from AND mask (0: opaque => 0xff, 1: transparent => 0)
              uint8_t a = src_and_row[x / 8] & (1 << (7 - x % 8)) ? 0 : 0xff;

              *dst_row++ = b;
              *dst_row++ = g;
              *dst_row++ = r;
              *dst_row++ = a;
            }
          }
          break;

        case 24:
          for (int y = 0; y < h; y++) {
            const uint8_t* src_xor_row = xor_map.data() + xor_stride * y;
            const uint8_t* src_and_row = and_map.data() + and_stride * y;
            uint8_t* dst_row = dest_buffer.data() + dst_stride * (h - 1 - y);

            for (int x = 0, i = 0; x < w; x++) {
              uint8_t b = *src_xor_row++;  // Blue
              uint8_t g = *src_xor_row++;  // Green
              uint8_t r = *src_xor_row++;  // Red

              // Get alpha from AND mask (0: opaque => 0xff, 1: transparent => 0)
              uint8_t a = src_and_row[x / 8] & (1 << (7 - x % 8)) ? 0 : 0xff;

              *dst_row++ = b;
              *dst_row++ = g;
              *dst_row++ = r;
              *dst_row++ = a;
            }
          }
          break;

        case 32:
          for (int y = 0; y < h; y++) {
            const uint8_t* src_xor_row = xor_map.data() + xor_stride * y;
            uint8_t* dst_row = dest_buffer.data() + dst_stride * (h - 1 - y);

            memcpy(dst_row, src_xor_row, dst_stride);
          }
          break;
      }

      png_image png{
          .version = PNG_IMAGE_VERSION,
          .width = w,
          .height = h,
          .format = PNG_FORMAT_BGRA,
      };

      std::vector<std::byte> png_data{65536};
      png_alloc_size_t png_size = png_data.size();
      png_image_write_to_memory(&png, png_data.data(), &png_size, false /* convert_to_8_bit*/, dest_buffer.data(), w * 4, nullptr);

      if (png_size > png_data.size()) {
        png_data.resize(png_size);
        png_image_write_to_memory(&png, png_data.data(), &png_size, false /* convert_to_8_bit*/, dest_buffer.data(), w * 4, nullptr);
      } else
        png_data.resize(png_size);

      icons.emplace_back(w, h, bpp, std::move(png_data));
    }
  }

  return icons;
}

std::vector<dcvr::icon> try_load_zip(const std::vector<std::byte>& data) {
  std::unique_ptr<archive, decltype(&archive_read_free)> zip{archive_read_new(), &archive_read_free};

  archive_read_support_filter_all(zip.get());
  archive_read_support_format_all(zip.get());

  if (auto rc = archive_read_open_memory(zip.get(), data.data(), data.size()); rc != ARCHIVE_OK)
    throw std::runtime_error{std::string("Cannot open ZIP: ") + archive_error_string(zip.get())};

  archive_entry* entry;
  std::vector<dcvr::icon> icons;

  while (archive_read_next_header(zip.get(), &entry) == ARCHIVE_OK) {
    std::vector<std::byte> buffer;
    buffer.resize(archive_entry_size(entry));

    if (auto status = archive_read_data(zip.get(), buffer.data(), buffer.size()); status < 0)
      continue;

    // Try reading the PNG
    std::vector<uint8_t> pixels;
    png_image png_ref{
        .version = PNG_IMAGE_VERSION,
        .format = PNG_FORMAT_BGRA,
    };

    if (not png_image_begin_read_from_memory(&png_ref, buffer.data(), buffer.size())) {
      png_image_free(&png_ref);
      continue;
    }

    pixels.resize(PNG_IMAGE_SIZE(png_ref));

    if (!png_image_finish_read(&png_ref, nullptr, pixels.data(), 0, nullptr)) {
      png_image_free(&png_ref);
      continue;
    }

    // PNG read successfully
    icons.emplace_back(png_ref.width, png_ref.height, 32, std::move(buffer));  // TODO: check how to get bit depth

    png_image_free(&png_ref);
  }

  return icons;
}

std::vector<dcvr::icon> try_load_png(const std::vector<std::byte>& png_data) {
  std::vector<dcvr::icon> icons;

  // Try reading the PNG
  std::vector<uint8_t> pixels;
  png_image png_ref{
      .version = PNG_IMAGE_VERSION,
      .format = PNG_FORMAT_BGRA,
  };

  if (not png_image_begin_read_from_memory(&png_ref, png_data.data(), png_data.size())) {
    png_image_free(&png_ref);
    throw std::runtime_error("");
  }

  pixels.resize(PNG_IMAGE_SIZE(png_ref));

  if (!png_image_finish_read(&png_ref, nullptr, pixels.data(), 0, nullptr)) {
    png_image_free(&png_ref);
    throw std::runtime_error("");
  }

  // PNG read successfully
  icons.emplace_back(png_ref.width, png_ref.height, 32, std::move(png_data));  // TODO: check how to get bit depth

  png_image_free(&png_ref);

  return icons;
}

std::unordered_map<std::filesystem::path, std::vector<dcvr::icon>> icon_cache;

}  // namespace

const std::vector<dcvr::icon>& dcvr::load_icon(const std::filesystem::path& filename) {
  auto it = icon_cache.find(filename);
  if (it != icon_cache.end() and not it->second.empty())
    return it->second;

  auto data = load_file(filename);

  try {
    return icon_cache.emplace(filename, try_load_svg(data, 256)).first->second;
  } catch (...) {
  }

  try {
    return icon_cache.emplace(filename, try_load_ico(data)).first->second;
  } catch (...) {
  }

  try {
    return icon_cache.emplace(filename, try_load_zip(data)).first->second;
  } catch (...) {
  }

  try {
    return icon_cache.emplace(filename, try_load_png(data)).first->second;
  } catch (...) {
  }

  throw std::runtime_error{"Cannot load icon: " + filename.native()};
}
