#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace dcvr {
std::optional<std::filesystem::path> xdg_icon_lookup(const std::string& icon_name, int size, int scale = 1);
}
