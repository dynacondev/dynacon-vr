#pragma once

#include <cstdint>
#include <functional>

class configuration;
class imgui_context;

namespace xr {
class instance;
class session;
class system;
}  // namespace xr

namespace dcvr::gui {

// what the shared settings pages need, in the lobby or the in-stream window
struct settings_context {
  configuration& config;
  configuration& default_config;
  xr::instance& instance;
  xr::session& session;
  xr::system& system;
  imgui_context& imgui_ctx;

  // recommended per-eye render resolution, for the resolution description
  uint32_t recommended_width = 0;
  uint32_t recommended_height = 0;

  // streaming: connection-time settings are disabled, in-stream controls appear
  bool in_game = false;

  std::optional<bool> server_hid_forwarding;

  // in-stream hooks, empty in the lobby
  std::function<void()> on_streaming_changed;           // refresh rate / spacewarp / bitrate
  std::function<void()> enter_foveation_adjust;         // thumbstick foveation sub-mode
  std::function<void()> on_foveation_override_changed;  // foveation override toggled
};

void settings_video(const settings_context&);
void settings_streaming(const settings_context&);
void settings_post_processing(const settings_context&);
void settings_audio(const settings_context&);
void settings_devices(const settings_context&);
bool settings_tracking(const settings_context&);
void settings_system(const settings_context&);
void settings_theme(const settings_context&);

}  // namespace dcvr::gui
