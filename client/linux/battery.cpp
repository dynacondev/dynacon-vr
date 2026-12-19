#include "battery.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>

namespace {
std::mutex last_status_lock;
battery_status last_status;
std::chrono::steady_clock::time_point last_read;

std::optional<std::string> read_line(const std::filesystem::path& path) {
  std::ifstream file(path);
  std::string line;
  if (file and std::getline(file, line))
    return line;
  return std::nullopt;
}

std::optional<float> read_percent(const std::filesystem::path& path) {
  std::ifstream file(path);
  float percent;
  if (file >> percent and percent >= 0 and percent <= 100)
    return percent / 100;
  return std::nullopt;
}

battery_status read_battery_status(const std::filesystem::path& percent_path, const std::filesystem::path& status_path) {
  auto charge = read_percent(percent_path);
  if (not charge)
    return {};
  auto status = read_line(status_path);
  return {
      .charge = charge,
      .charging = status == "Charging" or status == "Full",
  };
}

battery_status read_battery_status() {
  // SteamOS on the Steam Frame: the charger daemon's percentage is what the system UI shows
  const std::filesystem::path deckard = "/run/deckardcharger";
  if (auto battery = read_battery_status(deckard / "battery_percent", deckard / "battery_status"); battery.charge)
    return battery;

  // Generic Linux: the first battery in sysfs
  std::error_code ec;
  for (const auto& supply : std::filesystem::directory_iterator("/sys/class/power_supply", ec)) {
    if (read_line(supply.path() / "type") != "Battery")
      continue;
    if (auto battery = read_battery_status(supply.path() / "capacity", supply.path() / "status"); battery.charge)
      return battery;
  }

  return {};
}
}  // namespace

battery_status get_battery_status() {
  // The lobby asks every frame, the files only change every few seconds
  std::unique_lock _{last_status_lock};
  auto now = std::chrono::steady_clock::now();
  if (now - last_read > std::chrono::seconds(5)) {
    last_status = read_battery_status();
    last_read = now;
  }
  return last_status;
}
