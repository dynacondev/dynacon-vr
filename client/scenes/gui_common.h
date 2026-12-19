#pragma once

#include <openxr/openxr.h>

#include <optional>
#include <string>

#include "render/ui_widgets.h"

class configuration;
class imgui_context;

namespace xr {
class instance;
class session;
class system;
}  // namespace xr

namespace dcvr {

namespace gui {

bool refresh_rate(
    xr::instance& instance,
    xr::session& session,
    imgui_context& imgui_ctx,
    configuration& config);

bool post_processing(
    imgui_context& imgui_ctx,
    configuration& config);

float toggle_width();

// top-bar battery pill: icon+percent label and threshold colour
struct battery_indicator {
  std::string label;
  dcvr::ui::chip_style style;
};

// headset battery as a top-bar pill, nullopt when unavailable, now drives the charging animation
std::optional<battery_indicator> battery_status_indicator(XrTime now);

}  // namespace gui
}  // namespace dcvr
