#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "crypto.h"

struct secrets {
  std::array<std::uint8_t, 16> control_key;
  std::array<std::uint8_t, 16> control_iv_to_headset;
  std::array<std::uint8_t, 16> control_iv_from_headset;

  std::array<std::uint8_t, 16> stream_key;
  std::array<std::uint8_t, 8> stream_iv_header_to_headset;
  std::array<std::uint8_t, 8> stream_iv_header_from_headset;

  secrets(crypto::key& my_key, crypto::key& peer_key, const std::string& pin);
};
