#pragma once

#include <filesystem>
#include <optional>

#include "packets.h"

namespace dcvr {

// Path of the single last-headset spec cache, next to known_keys.json.
std::filesystem::path headset_cache_file();

// Persist the latest headset spec for early-start boots.
void save_headset_cache(const from_headset::headset_info_packet& info);

// Load the cached spec, or nullopt when missing/invalid.
// Strict: any unknown version or implausible value rejects the file and
// the server falls back to waiting for a headset.
std::optional<from_headset::headset_info_packet> load_headset_cache();

}  // namespace dcvr
