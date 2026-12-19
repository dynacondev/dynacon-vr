#include <string>

#include "application.h"
#include "configuration.h"
#include "lobby.h"
#include "render/ui_theme.h"

namespace ui = dcvr::ui;

void scenes::lobby::apply_theme_settings() {
  auto& config = application::get_config();

  // preset by name, surfaces only, accent applied separately below
  for (const auto& p : ui::presets()) {
    if (p.name == config.theme_preset) {
      ui::set_theme(p);
      break;
    }
  }

  for (const auto& swatch : ui::accent_swatches()) {
    if (swatch.name == config.theme_accent) {
      ui::set_accent(swatch);
      break;
    }
  }

  ui::theme& theme = ui::current();
  theme.rounding = config.theme_rounding;
  theme.card_rounding = config.theme_card_rounding;
  theme.font_scale = config.theme_font_scale;
  ui::background_alpha() = config.theme_background_alpha;
}
