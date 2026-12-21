// lobby-side settings pages, shared with the in-stream window (see gui_settings.cpp)

#include "application.h"
#include "gui_settings.h"
#include "lobby.h"

namespace {
dcvr::gui::settings_context lobby_settings_context(xr::instance& instance, xr::session& session, xr::system& system, imgui_context& imgui_ctx, const XrViewConfigurationView& stream_view, std::optional<bool> server_hid_forwarding) {
  return {
      .config = application::get_config(),
      .default_config = application::get_default_config(),
      .instance = instance,
      .session = session,
      .system = system,
      .imgui_ctx = imgui_ctx,
      .recommended_width = stream_view.recommendedImageRectWidth,
      .recommended_height = stream_view.recommendedImageRectHeight,
      .in_game = false,
      .server_hid_forwarding = server_hid_forwarding,
  };
}
}  // namespace

void scenes::lobby::gui_video() {
  dcvr::gui::settings_video(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_streaming() {
  dcvr::gui::settings_streaming(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_post_processing() {
  dcvr::gui::settings_post_processing(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_audio() {
  dcvr::gui::settings_audio(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_devices() {
  dcvr::gui::settings_devices(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_tracking() {
  dcvr::gui::settings_tracking(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_system() {
  dcvr::gui::settings_system(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}

void scenes::lobby::gui_theme() {
  dcvr::gui::settings_theme(lobby_settings_context(instance, session, system, *imgui_ctx, stream_view, server_hid_forwarding));
}
