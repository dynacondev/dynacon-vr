#pragma once

#include <optional>

struct battery_status {
  std::optional<float> charge = std::nullopt;
  bool charging = false;
};

battery_status get_battery_status();
