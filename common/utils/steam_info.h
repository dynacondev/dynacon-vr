#pragma once

#include <filesystem>
#include <optional>
#include <unordered_map>
#include <vector>

namespace dcvr {

class steam {
 public:
  struct application {
    uint64_t appid;
    std::string name;
    std::string url;
  };
  struct icon {
    std::string clienticon;
    std::string linuxclienticon;
  };

 private:
  std::filesystem::path root;
  std::optional<uint32_t> default_userid;
  std::optional<std::unordered_map<uint32_t, icon>> icons;
  std::unordered_map<uint32_t, std::filesystem::path> shortcut_icons;

  steam(std::filesystem::path root);

 public:
  static std::vector<steam> find_installations();

  std::vector<application> list_applications();
  std::optional<std::filesystem::path> get_icon(uint64_t app_id);
  std::string get_steam_command() const;
};

struct steam_shortcut {
  uint32_t appid;
  std::string name;
  std::optional<std::filesystem::path> icon;
};

}  // namespace dcvr
