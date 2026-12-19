#include "steam.h"

#include <filesystem>

bool steam::snap() const {
  return std::filesystem::exists("/snap/bin/steam");
}
