#pragma once

#include <map>
#include <optional>
#include <string>

#include "packets.h"

namespace dcvr {
struct vk_bundle;
class dcvr_session;

struct encoder_settings {
  uint16_t width;
  uint16_t height;
  video_codec codec;  // left, right, alpha, depth (index-matched)
  float fps;
  // encoder identifier, such as nvenc, vaapi or x264
  std::string encoder_name;
  uint64_t bitrate;                            // bit/s
  double bitrate_multiplier;                   // encoder bitrate / global bitrate
  std::map<std::string, std::string> options;  // additional encoder-specific configuration
  int bit_depth;
  std::optional<std::string> device;
  // Depth stream only: false when H.265 Main10 virtual depth is
  // unavailable (headset or GPU). The encoder keeps benign fallback
  // settings but is never fed; the client falls back to no-virtual.
  bool enabled = true;
};

std::array<encoder_settings, 4> get_encoder_settings(dcvr::vk_bundle&, dcvr_session&);

void print_encoders(const std::array<dcvr::encoder_settings, 4>& encoders);

}  // namespace dcvr
