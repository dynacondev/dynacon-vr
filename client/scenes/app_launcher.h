#pragma once

#include <chrono>
#include <unordered_map>

#include "imgui.h"
#include "render/imgui_impl.h"
#include "packets.h"

namespace scenes {
class stream;
}

class app_launcher {
  struct app {
    std::string id;
    std::string name;
    std::vector<std::byte> image;
  };

  std::chrono::steady_clock::time_point start_time{};
  std::string server_name;
  scenes::stream& stream;
  imgui_textures textures;
  ImTextureID default_icon;
  std::unordered_map<std::string, ImTextureID> app_icons;
  // Last application list received from server
  thread_safe<std::vector<app>> applications;

 public:
  app_launcher(scenes::stream&, std::string server_name);
  enum clicked {
    None,
    Cancel,
    Start,
  };
  // cancel: text to display on the quit/disconnect/cancel button
  clicked draw_gui(imgui_context&, const std::string& cancel);

  void reset() {
    start_time = {};
  }

  void operator()(dcvr::to_headset::application_list&& apps);
  void operator()(dcvr::to_headset::application_icon&& icon);
};
