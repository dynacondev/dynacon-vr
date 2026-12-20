#include "application.h"
#include "configuration.h"
#include "constants.h"
#include "gui_common.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "lobby.h"
#include "render/ui_theme.h"
#include "render/ui_widgets.h"
#include "scenes/stream.h"  // IWYU pragma: keep
#include "utils/async.h"
#include "utils/mapped_file.h"
#if DCVR_CLIENT_DEBUG_MENU
#include "utils/ranges.h"
#endif
#include <spdlog/fmt/fmt.h>
#include <uni_algo/case.h>
#include <utils/strings.h>

#include <algorithm>
#include <cassert>
#include <chrono>  // IWYU pragma: keep
#include <entt/entity/fwd.hpp>
#include <fastgltf/math.hpp>
#include <fastgltf/types.hpp>
#include <filesystem>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_access.hpp>
#include <glm/gtc/quaternion.hpp>
#include <magic_enum.hpp>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vulkan/vulkan_to_string.hpp>

#include "IconsFontAwesome7.h"
#include "IconsFontAwesome7Brands.h"
#include "version.h"
#include "xr/body_tracker.h"

using namespace std::chrono_literals;

static void display_recentering_tip(imgui_context& ctx, const std::string& tip) {
  ImGui::PushFont(nullptr, constants::gui::font_size_large);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, dcvr::ui::metrics::window_padding);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2);
  ImGui::SetNextWindowPos(ctx.layers()[3].vp_center(), ImGuiCond_Always, {0.5, 0.5});
  ImGui::Begin("Recentering tip", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize);

  std::vector<std::string> lines = utils::split(tip);
  std::vector<float> widths;
  float max_width = 0;

  for (auto& line : lines) {
    widths.push_back(ImGui::CalcTextSize(line.c_str()).x);
    max_width = std::max(max_width, widths.back());
  }

  for (auto [width, line] : std::views::zip(widths, lines)) {
    ImGui::Dummy({(max_width - width) / 2, 0});
    ImGui::SameLine();
    ImGui::TextUnformatted(line.data(), line.data() + line.size());
  }

  ImGui::End();
  ImGui::PopStyleVar(2);
  ImGui::PopFont();
}

void scenes::lobby::gui_connecting(locked_notifiable<pin_request_data>& pin_request) {
  namespace ui = dcvr::ui;
  const ImGuiStyle& style = ImGui::GetStyle();
  const auto& t = ui::current();

  std::string close_button_label = "Disconnect";

  std::string status;
  if (next_scene and not restart_retry_pending()) {
    current_tab = tab::connected;
    ImGui::CloseCurrentPopup();
    return;
  } else if (async_session.valid())
    status = async_session.get_progress();
  else if (restart_retry_pending() and not async_error)
    status = "Server is restarting, reconnecting...";
  else if (async_error)
    status = *async_error;
  else {
    ImGui::CloseCurrentPopup();
    return;
  }

  if (async_error)
    close_button_label = "Close";

  // minimum width as the status text changes between stages
  ImGui::Dummy({420, 0});

  ImGui::PushFont(nullptr, style.FontSizeBase * ui::metrics::font_modal_title);
  if (server_name == "")
    ImGui::TextUnformatted("Connection");
  else
    ImGui::TextUnformatted(fmt::format("Connection to {}", server_name).c_str());
  ImGui::PopFont();
  ImGui::Dummy({0, style.ItemSpacing.y});

  ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
  ImGui::TextWrapped("%s", status.c_str());
  ImGui::PopStyleColor();
  ImGui::Dummy({0, 12});

  const float bw = ui::button_width(close_button_label);
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - bw);
  if (ui::button(close_button_label, ui::button_style::secondary, {bw, 0})) {
    async_session.cancel();
    next_scene.reset();
    async_error.reset();

    disarm_server_restart_retry();
    pin_request->pin_cancelled = true;

    ImGui::CloseCurrentPopup();
  }
}

void scenes::lobby::gui_enter_pin(locked_notifiable<pin_request_data>& pin_request) {
  namespace ui = dcvr::ui;
  const int pin_size = 6;

  const ImGuiStyle& style = ImGui::GetStyle();
  const auto& t = ui::current();

  // modal heading, matching begin_modal's title style
  ImGui::PushFont(nullptr, style.FontSizeBase * ui::metrics::font_modal_title);
  ImGui::TextUnformatted("Enter PIN");
  ImGui::PopFont();
  ImGui::Dummy({0, style.ItemSpacing.y});

  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ui::metrics::pin_entry_item_spacing);

  // PIN display: big digits, muted placeholder while empty
  const std::string displayed_text = pin_buffer == "" ? "PIN" : pin_buffer;
  ImGui::PushFont(nullptr, constants::gui::font_size_large);
  const auto window = ImGui::GetCurrentWindow();
  const ImGuiID id = window->GetID("PIN");
  const ImVec2 label_size = ImGui::CalcTextSize(displayed_text.c_str(), nullptr, true);
  const ImVec2 size = {ui::metrics::pin_entry_popup_width, label_size.y + style.FramePadding.y * 2.0f};
  const ImRect bb(window->DC.CursorPos, window->DC.CursorPos + size);
  ImGui::ItemSize(size, style.FramePadding.y);
  if (!ImGui::ItemAdd(bb, id)) {
    ImGui::PopFont();
    ImGui::PopStyleVar();
    return;
  }

  ImGui::RenderFrame(bb.Min, bb.Max, t.col(t.control), true, t.rounding);
  const ImVec2 alignment = pin_buffer == "" ? ImVec2{0.5, 0.5} : ImVec2{0, 0.5};
  ImGui::PushStyleColor(ImGuiCol_Text, pin_buffer == "" ? t.text_muted : t.text);
  ImGui::RenderTextClipped(bb.Min + style.FramePadding, bb.Max - style.FramePadding, displayed_text.c_str(), nullptr, &label_size, alignment, &bb);
  ImGui::PopStyleColor();
  ImGui::PopFont();
  if (ImGui::IsItemHovered())
    imgui_ctx->tooltip("Input the PIN displayed on the dashboard");

  using ui::metrics::pin_entry_key_size;

  ImGui::BeginDisabled(pin_buffer.size() == pin_size);
  for (int i = 1; i <= 9;) {
    for (int j = 0; j < 3; j++, i++) {
      char button_text[] = {char('0' + i), 0};
      if (ui::button(button_text, ui::button_style::secondary, pin_entry_key_size))
        pin_buffer += button_text;

      if (j < 2)
        ImGui::SameLine();
    }
  }

  if (ui::button(ICON_FA_RECTANGLE_XMARK, ui::button_style::danger, pin_entry_key_size)) {
    async_session.cancel();
    next_scene.reset();
    pin_request->pin_cancelled = true;
    pin_request.notify_one();

    ImGui::CloseCurrentPopup();
  }

  ImGui::SameLine();
  if (ui::button("0", ui::button_style::secondary, pin_entry_key_size))
    pin_buffer += "0";
  ImGui::EndDisabled();

  ImGui::SameLine();
  ImGui::BeginDisabled(pin_buffer.size() == 0);
  if (ui::button(ICON_FA_DELETE_LEFT, ui::button_style::secondary, pin_entry_key_size))
    pin_buffer.resize(pin_buffer.size() - 1);
  ImGui::EndDisabled();

  ImGui::PopStyleVar();  // ImGuiStyleVar_ItemSpacing

  if (pin_buffer.size() == pin_size) {
    pin_request->pin = pin_buffer;
    pin_request->pin_requested = false;
    pin_request.notify_one();
  }
}

void scenes::lobby::gui_connected(XrTime predicted_display_time) {
  namespace ui = dcvr::ui;
  const ImGuiStyle& style = ImGui::GetStyle();
  const auto& t = ui::current();

  assert(next_scene);

  const ImVec2 content_pad = {34, 34};
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, content_pad);
  ImGui::BeginChild("connected", {0, 0}, ImGuiChildFlags_AlwaysUseWindowPadding);

  const float header_top = ImGui::GetCursorPosY();
  const std::string subtitle = "Waiting for an application to start on the server.";
  if (server_name.empty())
    ui::page_header("Connected", subtitle);
  else
    ui::page_header(fmt::format("Connected to {}", server_name), subtitle);
  const float content_y = ImGui::GetCursorPosY();

  const std::string close_button_label = "Disconnect";
  const float disconnect_w = ui::button_width(close_button_label);
  const float right = ImGui::GetContentRegionAvail().x + ImGui::GetCursorScreenPos().x - ImGui::GetWindowPos().x;
  ImGui::SetCursorPos({right - disconnect_w, header_top});
  if (ui::button(close_button_label, ui::button_style::danger, {disconnect_w, 0})) {
    if (next_scene)
      next_scene->exit();
    disarm_server_restart_retry();
    current_tab = tab::server_list;
  }

  ImGui::SetCursorPos({ImGui::GetCursorStartPos().x, content_y});
  ImGui::Spacing();
  ImGui::TextWrapped("%s", "The stream will start automatically once an application is running.");

  ImGui::EndChild();
  ImGui::PopStyleVar();
}

void scenes::lobby::gui_disconnected() {
  namespace ui = dcvr::ui;
  const ImGuiStyle& style = ImGui::GetStyle();
  const auto& t = ui::current();

  if (!async_error) {
    async_error = next_scene->pop_stream_error();

    if (!async_error) {
      next_scene.reset();
      ImGui::CloseCurrentPopup();
      return;
    }
  }

  ImGui::Dummy({420, 0});

  ImGui::PushFont(nullptr, style.FontSizeBase * ui::metrics::font_modal_title);
  if (server_name == "")
    ImGui::TextUnformatted("Disconnected");
  else
    ImGui::TextUnformatted(fmt::format("Disconnected from {}", server_name).c_str());
  ImGui::PopFont();
  ImGui::Dummy({0, style.ItemSpacing.y});

  ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
  ImGui::TextWrapped("%s", async_error->c_str());
  ImGui::PopStyleColor();
  ImGui::Dummy({0, 12});

  const std::string close_button_label = "Close";
  const float bw = ui::button_width(close_button_label);
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - bw);
  if (ui::button(close_button_label, ui::button_style::primary, {bw, 0}))
    async_error.reset();
}

void scenes::lobby::gui_new_server() {
  namespace ui = dcvr::ui;

  auto reset = [&] {
    add_server_window_prettyname = "";
    add_server_window_hostname = "";
    add_server_window_port = dcvr::default_port;
    add_server_tcp_only = false;
    add_server_cookie = "";
  };

  const float w = ImGui::GetContentRegionAvail().x;

  ImGui::TextUnformatted("Name");
  if (ImGui::IsWindowAppearing())
    ImGui::SetKeyboardFocusHere();
  ui::input_text("##name", add_server_window_prettyname, "My gaming PC", w);
  ImGui::Dummy({0, 6});

  ImGui::TextUnformatted("Address");
  ui::input_text("##hostname", add_server_window_hostname, "192.168.1.10 or host.local", w);
  ImGui::Dummy({0, 6});

  ImGui::TextUnformatted("Port");
  ui::input_int("##port", &add_server_window_port, 1, 1, 65535, w);
  ImGui::Dummy({0, 6});

  ImGui::TextUnformatted("TCP only");
  ImGui::SameLine();
  ui::toggle("##tcp", &add_server_tcp_only);

  ImGui::Dummy({0, 12});

  const float gap = ImGui::GetStyle().ItemSpacing.x;
  const std::string cancel_l = "Cancel";
  const std::string save_l = "Save";
  const float cancel_w = ui::button_width(cancel_l);
  const float save_w = ui::button_width(save_l);
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - cancel_w - save_w - gap);

  if (ui::button(cancel_l, ui::button_style::secondary, {cancel_w, 0})) {
    reset();
    ImGui::CloseCurrentPopup();
  }
  ImGui::SameLine();
  ImGui::BeginDisabled(add_server_window_hostname.empty());
  if (ui::button(save_l, ui::button_style::primary, {save_w, 0})) {
    configuration::server_data data{
        .manual = true,
        .service = {
            .name = add_server_window_prettyname.empty() ? add_server_window_hostname : add_server_window_prettyname,
            .hostname = add_server_window_hostname,
            .port = add_server_window_port,
            .tcp_only = add_server_tcp_only,
        },
    };

    auto& config = application::get_config();
    if (add_server_cookie != "")
      config.servers.erase(add_server_cookie);
    config.servers.emplace("manual-" + data.service.name, data);
    config.save();

    reset();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
}

void scenes::lobby::gui_server_list() {
  namespace ui = dcvr::ui;
  auto& config = application::get_config();
  const auto& t = ui::current();

  // header with an Add server button on the right
  const ImVec2 hstart = ImGui::GetCursorPos();
  const float header_avail = ImGui::GetContentRegionAvail().x;
  ui::page_header("Computers", "Pick a PC running the DynaconVR Server to stream from.");
  const ImVec2 hend = ImGui::GetCursorPos();

  const std::string add_label = "Add server";
  const float add_w = ui::button_width(ICON_FA_PLUS, add_label);
  ImGui::SetCursorPos({hstart.x + header_avail - add_w, hstart.y});
  if (ui::button(ICON_FA_PLUS, add_label, ui::button_style::primary)) {
    add_server_cookie = "";
    add_server_window_prettyname = "";
    add_server_window_hostname = "";
    add_server_window_port = dcvr::default_port;
    add_server_tcp_only = false;
    ImGui::OpenPopup("add or edit server");
  }
  ImGui::SetCursorPos(hend);

  std::multimap<std::string, std::string> sorted_cookies;
  for (auto&& [cookie, data] : config.servers)
    sorted_cookies.emplace(data.service.name, cookie);

  // open below at this scope so OpenPopup and begin_modal hash to the same id
  bool open_add_edit = false;
  bool open_delete = false;

  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ui::metrics::card_item_spacing);
  ui::begin_list_card("##servers");
  {
    if (sorted_cookies.empty()) {
      ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
      ImGui::TextUnformatted("Start a DynaconVR Server on your local network.");
      ImGui::PopStyleColor();
    }

    bool first = true;
    for (const auto& [name, cookie] : sorted_cookies) {
      configuration::server_data& data = config.servers.at(cookie);
      ImGui::PushID(cookie.c_str());
      if (not first)
        ui::row_separator();
      first = false;

      // reachable: manual or discovered with matching protocol
      // incompatible: discovered but protocol version differs, otherwise still searching
      const bool reachable = (data.visible and data.compatible) or data.manual;
      const bool incompatible = data.visible and data.service.txt.contains("protocol") and not data.compatible;
      const float gap = ImGui::GetStyle().ItemSpacing.x;
      const float bh = ImGui::GetFrameHeight() * ui::metrics::control_height;
      const std::string sub = fmt::format("{} : {}", data.service.hostname, data.service.port);

      // trailing controls [Auto chip] [Connect] [menu], measured up front to exclude from the row click area
      const char* c_icon = reachable ? ICON_FA_PLAY : (incompatible ? ICON_FA_TRIANGLE_EXCLAMATION : ICON_FA_MAGNIFYING_GLASS);
      const std::string c_label = ui::icon_label(c_icon, reachable ? "Connect" : (incompatible ? "Incompatible" : "Searching…"));
      const std::string c_tooltip = reachable ? std::string{} : (incompatible ? "Incompatible server version" : "Looking for this server on your network");
      const float cw = ui::button_width(c_label);
      const std::string chip_label = ui::icon_label(ICON_FA_BOLT, "Auto");
      const ImVec2 chip_sz = ui::chip_size(chip_label);
      float trailing = bh + gap + cw + (data.autoconnect ? gap + chip_sz.x : 0) + ui::metrics::list_row_pad;

      const auto server_icon = [](const dcvr_discover::service& service) {
        if (not service.addresses.empty()) {
          const auto& interface = service.addresses.front().interface;
          if (interface.starts_with("usb"))
            return ICON_FA_USB;
          if (interface.starts_with("w"))
            return ICON_FA_TOWER_BROADCAST;
        }
        return ICON_FA_SERVER;
      }(data.service);

      const auto row = ui::begin_list_row("##row", server_icon, 0, name, sub, false, trailing);
      float x = row.max.x;

      // overflow menu
      const std::string auto_l = "Autoconnect";
      const std::string edit_l = "Edit server";
      const std::string del_l = "Delete server";
      std::vector<ui::action_item> actions;
      ImGui::SetCursorScreenPos(row.trailing(x, {bh, bh}));
      if (data.manual) {
        actions.push_back({ICON_FA_PEN, edit_l.c_str(), false, false});
        actions.push_back({ICON_FA_TRASH, del_l.c_str(), true, false});
        switch (ui::action_menu("##menu", ICON_FA_ELLIPSIS_VERTICAL, actions)) {
          case 0:
            add_server_cookie = cookie;
            add_server_window_prettyname = data.service.name;
            add_server_window_hostname = data.service.hostname;
            add_server_window_port = data.service.port;
            add_server_tcp_only = data.service.tcp_only;
            open_add_edit = true;
            break;
          case 1:
            delete_server_cookie = cookie;
            open_delete = true;
            break;
        }
      } else {
        actions.push_back({ICON_FA_BOLT, auto_l.c_str(), false, data.autoconnect});
        switch (ui::action_menu("##menu", ICON_FA_ELLIPSIS_VERTICAL, actions)) {
          case 0:
            data.autoconnect = not data.autoconnect;
            config.save();
            break;
        }
      }
      x -= bh + gap;

      // connect / searching / incompatible
      ImGui::SetCursorScreenPos(row.trailing(x, {cw, bh}));
      ImGui::BeginDisabled(not reachable);
      if (ui::button(c_label, reachable ? ui::button_style::primary : ui::button_style::secondary, {cw, 0})) {
        connect(data);
        // popup opened at window scope below, outside begin_card's PushID so the id matches BeginPopupModal
      }
      if (not c_tooltip.empty() and ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        imgui_ctx->tooltip(c_tooltip);
      ImGui::EndDisabled();
      x -= cw + gap;

      // Auto chip
      if (data.autoconnect) {
        ImGui::SetCursorScreenPos(row.trailing(x, chip_sz));
        ui::chip(chip_label, ui::chip_style::accent);
      }

      ui::end_list_row();
      ImGui::PopID();
    }

    ui::end_card();
  }
  ImGui::PopStyleVar();

  if (open_add_edit)
    ImGui::OpenPopup("add or edit server");

  if (open_delete)
    ImGui::OpenPopup("delete server");

  // Check if we need to report errors after a disconnect
  if (next_scene and next_scene->current_state() == scenes::stream::state::shutdown and not ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup) and not restart_retry_pending())
    ImGui::OpenPopup("disconnected");

  // Check if an automatic connection has started
  if ((async_session.valid() || next_scene) and not ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup))
    ImGui::OpenPopup("connecting");

  if (dcvr::ui::begin_modal("connecting", "")) {
    auto pin_request = this->pin_request.lock();
    if (pin_request->pin_requested)
      gui_enter_pin(pin_request);
    else
      gui_connecting(pin_request);
    dcvr::ui::end_modal();
  }

  if (dcvr::ui::begin_modal("disconnected", "")) {
    gui_disconnected();
    dcvr::ui::end_modal();
  }

  if (dcvr::ui::begin_modal("add or edit server", add_server_cookie.empty() ? "Add server" : "Edit server", 620)) {
    gui_new_server();
    dcvr::ui::end_modal();
  }

  if (not delete_server_cookie.empty()) {
    std::string name;
    if (auto it = config.servers.find(delete_server_cookie); it != config.servers.end())
      name = it->second.service.name;

    switch (dcvr::ui::confirm_modal("delete server", "Delete server", fmt::format("Remove \"{}\" from your saved computers?", name), "Delete", "Cancel", true)) {
      case 1:
        config.servers.erase(delete_server_cookie);
        config.save();
        delete_server_cookie = "";
        break;
      case -1:
        delete_server_cookie = "";
        break;
    }
  }
}

#if DCVR_CLIENT_DEBUG_MENU
void scenes::lobby::gui_debug_node_hierarchy(entt::entity root) {
  for (auto&& [entity, node] : world.view<components::node>().each()) {
    if (node.parent != root)
      continue;

    std::string id = "entity-" + std::to_string((int)entity);
    const std::string& name = node.name == "" ? id : node.name;

    // See ImGui::StyleColorsDark
    if (node.global_visible)
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.00f, 1.00f, 1.00f, 1.00f));
    else
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.50f, 0.50f, 0.50f, 1.00f));

    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (ImGui::TreeNodeEx(id.c_str(), ImGuiTreeNodeFlags_None, "%s", name.c_str())) {
      glm::vec3 scale{
          glm::length(glm::column(node.transform_to_root, 0)),
          glm::length(glm::column(node.transform_to_root, 1)),
          glm::length(glm::column(node.transform_to_root, 2)),
      };

      gui_debug_node_hierarchy(entity);

      if (node.mesh)
        for (auto [index, primitive] : utils::enumerate(node.mesh->primitives)) {
          ImGui::TableNextRow();
          ImGui::TableNextColumn();
          std::string name = "Primitive " + std::to_string(index + 1);

          ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_Leaf;
          if (debug_primitive_to_highlight == std::pair{entity, index})
            flags |= ImGuiTreeNodeFlags_Selected;

          if (ImGui::TreeNodeEx(name.c_str(), flags)) {
            if (ImGui::IsItemClicked())
              debug_primitive_to_highlight = {entity, index};

            if (ImGui::IsItemHovered()) {
              std::string tooltip = fmt::format(
                  "Name: {}\n"
                  "Topology: {}\n"
                  "Vertices: {}\n"
                  "Material: {}\n"
                  "vertex shader: {}\n"
                  "Fragment shader: {}\n",
                  name,
                  vk::to_string(primitive.topology),
                  primitive.vertex_count,
                  primitive.material_->name,
                  primitive.vertex_shader,
                  primitive.material_->fragment_shader);

              imgui_ctx->tooltip(tooltip);
            }

            ImGui::TreePop();
          }

          ImGui::TableNextColumn();

          glm::vec3 size = scale * (primitive.obb_max - primitive.obb_min);
          ImGui::Text("%s", fmt::format("{} vertices, {:.3f} x {:.3f} x {:.3f} m", primitive.vertex_count, size.x, size.y, size.z).c_str());
        }

      ImGui::TreePop();
    }
    ImGui::TableNextRow();
    ImGui::PopStyleColor();  // ImGuiCol_Text
  }
}

void scenes::lobby::gui_debug() {
  ImGui::GetIO().ConfigDragClickToInputText = true;

  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(20, 20));

  if (ImGui::CollapsingHeader("Tune controller offset")) {
    imgui_ctx->vibrate_on_hover();
    ImGui::Checkbox("Display debug axes", &display_debug_axes);
    imgui_ctx->vibrate_on_hover();

    if (display_debug_axes) {
      ImGui::Checkbox("Display grip instead of aim", &display_grip_instead_of_aim);
      imgui_ctx->vibrate_on_hover();
    }

    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("##offset x", &offset_position.x, 0.0001);
    imgui_ctx->vibrate_on_hover();

    ImGui::SameLine();
    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("##offset y", &offset_position.y, 0.0001);
    imgui_ctx->vibrate_on_hover();

    ImGui::SameLine();
    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("Position", &offset_position.z, 0.0001);
    imgui_ctx->vibrate_on_hover();

    ImGui::SameLine();
    if (ImGui::Button("Reset##position"))
      offset_position = {0, 0, 0};
    imgui_ctx->vibrate_on_hover();

    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("##offset roll", &offset_orientation.x, 0.01);
    imgui_ctx->vibrate_on_hover();

    ImGui::SameLine();
    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("##offset pitch", &offset_orientation.y, 0.01);
    imgui_ctx->vibrate_on_hover();

    ImGui::SameLine();
    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("Rotation", &offset_orientation.z, 0.01);
    imgui_ctx->vibrate_on_hover();

    ImGui::SameLine();
    if (ImGui::Button("Reset##orientation"))
      offset_orientation = {0, 0, 0};
    imgui_ctx->vibrate_on_hover();

    ImGui::SetNextItemWidth(140);
    ImGui::DragFloat("Ray offset", &ray_offset, 0.0001);
    imgui_ctx->vibrate_on_hover();
  } else
    imgui_ctx->vibrate_on_hover();

  if (ImGui::Button("Delete configuration file"))
    std::filesystem::remove(application::get_config_path() / "client.json");
  imgui_ctx->vibrate_on_hover();

  if (ImGui::CollapsingHeader("CPU / GPU stats")) {
    imgui_ctx->vibrate_on_hover();
    float win_width = ImGui::GetWindowSize().x;
    float win_height = ImGui::GetWindowSize().y;

    ImGuiStyle& style = ImGui::GetStyle();
    ImVec2 plot_size{
        win_width / 2 - style.ItemSpacing.x / 2,
        win_height / 2};

    static std::array<float, 300> cpu_time;
    static std::array<float, 300> gpu_time;
    static int offset = 0;

    float min_v = 0;
    float max_v = 20;

    cpu_time[offset] = application::get_cpu_time().count() * 1.0e-6;
    gpu_time[offset] = renderer->get_gpu_time() * 1'000;
    offset = (offset + 1) % cpu_time.size();

    ImPlot::PushStyleColor(ImPlotCol_PlotBg, IM_COL32(32, 32, 32, 64));
    ImPlot::PushStyleColor(ImPlotCol_FrameBg, IM_COL32(0, 0, 0, 0));
    ImPlot::PushStyleColor(ImPlotCol_AxisBg, IM_COL32(0, 0, 0, 0));
    ImPlot::PushStyleColor(ImPlotCol_AxisBgActive, IM_COL32(0, 0, 0, 0));
    ImPlot::PushStyleColor(ImPlotCol_AxisBgHovered, IM_COL32(0, 0, 0, 0));

    if (ImPlot::BeginPlot("CPU time", plot_size, ImPlotFlags_CanvasOnly)) {
      auto color = ImPlot::GetColormapColor(0);

      ImPlot::SetupAxes(nullptr, "CPU time [ms]", ImPlotAxisFlags_NoDecorations, 0);
      ImPlot::SetupAxesLimits(0, cpu_time.size() - 1, min_v, max_v, ImGuiCond_Always);
      ImPlotSpec spec;
      spec.LineColor = color;
      spec.FillColor = color;
      spec.FillAlpha = 0.25;
      spec.Flags = ImPlotLineFlags_Shaded;
      spec.Offset = offset;

      ImPlot::PlotLine("CPU time", cpu_time.data(), cpu_time.size(), 1, 0, spec);
      ImPlot::EndPlot();
    }

    ImGui::SameLine();

    if (ImPlot::BeginPlot("GPU time", plot_size, ImPlotFlags_CanvasOnly)) {
      auto color = ImPlot::GetColormapColor(1);

      ImPlot::SetupAxes(nullptr, "GPU time [ms]", ImPlotAxisFlags_NoDecorations, 0);
      ImPlot::SetupAxesLimits(0, gpu_time.size() - 1, min_v, max_v, ImGuiCond_Always);
      ImPlotSpec spec;
      spec.LineColor = color;
      spec.FillColor = color;
      spec.FillAlpha = 0.25;
      spec.Flags = ImPlotLineFlags_Shaded;
      spec.Offset = offset;
      ImPlot::PlotLine("GPU time", gpu_time.data(), gpu_time.size(), 1, 0, spec);
      ImPlot::EndPlot();
    }
    ImPlot::PopStyleColor(5);
  } else
    imgui_ctx->vibrate_on_hover();

  if (ImGui::CollapsingHeader("Renderer stats")) {
    imgui_ctx->vibrate_on_hover();

    const auto& stats = renderer->last_frame_stats();

    ImGui::Text("Primitives: %zd total, %zd culled", stats.count_primitives, stats.count_culled_primitives);
    ImGui::Text("Triangles: %zd total, %zd culled", stats.count_triangles, stats.count_culled_triangles);

    if (ImGui::BeginTable("Node hierarchy", 2, ImGuiTableFlags_None)) {
      gui_debug_node_hierarchy();
      ImGui::EndTable();
    }
  } else
    imgui_ctx->vibrate_on_hover();

  ImGui::PopStyleVar();  // ImGuiStyleVar_ItemSpacing
}
#endif

void scenes::lobby::gui_about() {
  ImGui::PushFont(nullptr, constants::gui::font_size_large);
  CenterTextH(std::string("DynaconVR ") + dcvr::display_version());
  ImGui::PopFont();

  ImGui::Dummy(ImVec2(0, 60));

  float win_width = ImGui::GetWindowSize().x;
  ImGui::SetCursorPosX(win_width / 4);

  ImGui::Image(about_picture, {win_width / 2, win_width / 2});
}

void scenes::lobby::gui_kiosk() {
  namespace ui = dcvr::ui;
  const auto& t = ui::current();

  // title on its own row, live connection stage below while dialling
  ImGui::PushFont(nullptr, constants::gui::font_size_large);
  // connected but no video yet: the simulation hasn't started
  ImGui::TextUnformatted(next_scene ? "Waiting for Simulation" : "Waiting for Connection");
  ImGui::PopFont();

  if (async_session.valid()) {
    // progress is empty until the worker thread sets its first stage
    const std::string progress = async_session.get_progress();
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
    ImGui::TextWrapped("%s", progress.empty() ? "Connecting…" : progress.c_str());
    ImGui::PopStyleColor();
  }
}

void scenes::lobby::gui_first_run() {
  float win_width = ImGui::GetWindowSize().x;
  auto& config = application::get_config();
  const ImGuiStyle& style = ImGui::GetStyle();

  struct item {
    feature f;
    std::string text;
    bool supported;
  };

  std::array optional_features{
      item{
          .f = feature::microphone,
          .text = "Enable the microphone?",
          .supported = true,
      },
      item{
          .f = feature::hand_tracking,
          .text = "Enable hand tracking?",
          .supported = system.hand_tracking_supported(),
      },
      item{
          .f = feature::eye_gaze,
          .text = "Enable eye tracking?",
          .supported = application::get_eye_gaze_supported(),
      },
      item{
          .f = feature::face_tracking,
          .text = "Enable face tracking?",
          .supported = not std::holds_alternative<std::monostate>(face_tracker),
      },
      item{
          .f = feature::body_tracking,
          .text = "Enable body tracking?",
          .supported = system.body_tracker_supported() != xr::body_tracker_type::none,
      },
  };

  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {20, 40});

  ImGui::PushFont(nullptr, constants::gui::font_size_large);
  CenterTextH("Welcome to DynaconVR");
  ImGui::PopFont();

  while (optional_feature_index < optional_features.size() and
         (not optional_features[optional_feature_index].supported or
          config.check_feature(optional_features[optional_feature_index].f)))

    optional_feature_index++;

  if (optional_feature_index == optional_features.size()) {
    current_tab = tab::server_list;
    config.first_run = false;
    config.save();
    ImGui::PopStyleVar();  // ImGuiStyleVar_ItemSpacing
    return;
  }

  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10);

  CenterTextH(optional_features[optional_feature_index].text);

  float button_width = dcvr::ui::metrics::button_size.x;
  float buttons_width = 2 * button_width + style.ItemSpacing.x;
  ImGui::SetCursorPosX((win_width - buttons_width) / 2);

  if (ImGui::Button("Yes", dcvr::ui::metrics::button_size)) {
    config.set_feature(optional_features[optional_feature_index].f, true);
  }
  imgui_ctx->vibrate_on_hover();

  ImGui::SameLine();
  if (ImGui::Button("No", dcvr::ui::metrics::button_size)) {
    config.set_feature(optional_features[optional_feature_index].f, false);
    optional_feature_index++;
  }
  imgui_ctx->vibrate_on_hover();
  ImGui::PopStyleVar(2);  // ImGuiStyleVar_ItemSpacing

  if (optional_feature_index == optional_features.size()) {
    current_tab = tab::server_list;
    config.first_run = false;
    config.save();
  }
}

void scenes::lobby::gui_licenses() {
  namespace ui = dcvr::ui;
  const auto& t = ui::current();

  ui::page_header("Licenses", "Open-source components bundled with DynaconVR.");

  // Components shipping a license file, probed once
  static const std::vector<std::string> components = [] {
    std::vector<std::string> v;
    for (const char* c : {"DynaconVR", "FontAwesome", "openxr-loader", "simdjson"}) {
      try {
        utils::mapped_file probe(std::filesystem::path("assets://licenses") / c);
        v.emplace_back(c);
      } catch (...) {
        spdlog::debug("No license file for {}", c);
      }
    }
    return v;
  }();

  if (components.empty())
    return;

  if (selected_item.empty())
    selected_item = components.front();

  int selected = 0;
  for (size_t i = 0; i < components.size(); ++i)
    if (components[i] == selected_item)
      selected = int(i);

  std::vector<ui::combo_item> items;
  for (const auto& c : components)
    items.push_back({c.c_str()});

  if (ui::combo("##component", "Component", items, &selected, ui::metrics::setting_control_width) or not license) {
    selected_item = components[selected];
    try {
      license = std::make_unique<utils::mapped_file>(std::filesystem::path("assets://licenses") / selected_item);
    } catch (...) {
      license.reset();
      spdlog::warn("No license file for {}", selected_item);
    }
  }

  if (license) {
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ui::metrics::card_item_spacing);
    ui::begin_card("##license_text");
    ImGui::PushStyleColor(ImGuiCol_Text, t.text_muted);
    ImGui::TextUnformatted((const char*)license->data(), (const char*)license->data() + license->size());
    ImGui::PopStyleColor();
    ui::end_card();
    ImGui::PopStyleVar();
  }
}

void scenes::lobby::gui_keyboard() {
  keyboard.display(*imgui_ctx);

  auto& config = application::get_config();

  if (keyboard.get_layout() != config.virtual_keyboard_layout) {
    config.virtual_keyboard_layout = keyboard.get_layout();
    config.save();
  }
}

static bool is_gui_visible(imgui_context& ctx, XrTime predicted_display_time) {
  // Get the GUI position in the view reference frame
  if (auto pos = application::locate_controller(application::space(xr::spaces::world), application::space(xr::spaces::view), predicted_display_time)) {
    glm::vec3 view_gui_position = pos->first + pos->second * ctx.layers()[0].position;

    float gui_distance = glm::length(view_gui_position);
    glm::vec3 direction = view_gui_position / gui_distance;

    if (view_gui_position.z > 0 or view_gui_position.z < -1.5)
      return false;

    if (std::abs(direction.x) > 0.8)
      return false;

    if (std::abs(direction.y) > 0.8)
      return false;

    return true;
  }

  return true;
}

void scenes::lobby::update_transfers() {
  for (auto& [name, transfer] : current_transfers) {
    transfer.first.sync();
    if (transfer.first.get_state() == libcurl::state::done and transfer.second)
      transfer.second(transfer.first);
  }

  std::erase_if(current_transfers, [](auto& x) {
    auto state = x.second.first.get_state();
    return state == libcurl::state::done or state == libcurl::state::reset;
  });
}

void scenes::lobby::download(const std::string& url, const std::filesystem::path& path, std::function<void(libcurl::curl_handle& handle)> callback) {
  current_transfers.emplace(url, std::make_pair(curl.download(url, path), std::move(callback)));
}

void scenes::lobby::download(const std::string& url, std::function<void(libcurl::curl_handle& handle)> callback) {
  current_transfers.emplace(url, std::make_pair(curl.download(url), std::move(callback)));
}

libcurl::curl_handle* scenes::lobby::try_get_download_handle(const std::string& url) {
  auto iter = current_transfers.find(url);
  if (iter == current_transfers.end())
    return nullptr;
  else
    return &iter->second.first;
}

std::vector<std::pair<int, XrCompositionLayerQuad>> scenes::lobby::draw_gui(XrTime predicted_display_time) {
  imgui_ctx->new_frame(predicted_display_time);
  update_transfers();
  update_file_picker();

  // kiosk overlay is display-only: no controller interaction
  imgui_ctx->set_controllers_enabled(!kiosk_shown);

  // model planes parked around the overlay panel (hidden otherwise).
  // Swatters are gathered in the height-offset world space the planes
  // live in: hand palms + index tips when tracked, grips when located.
  if (kiosk_planes_) {
    XrSpace world_space = height_offset_space;
    auto swatters = dcvr::kiosk_planes::gather_swatters(predicted_display_time, world_space, left_hand, right_hand);
    kiosk_planes_->update(predicted_display_time, imgui_ctx->layers()[0].position, imgui_ctx->layers()[0].orientation, kiosk_shown, kiosk_camera, swatters);
  }

  ImGuiStyle& style = ImGui::GetStyle();
  style.FontScaleMain = dcvr::ui::current().font_scale * dcvr::ui::metrics::font_base;

  // rounding follows the theme so every window/popup gets rounded corners
  style.WindowRounding = dcvr::ui::current().card_rounding;
  style.ChildRounding = dcvr::ui::current().card_rounding;
  style.PopupRounding = dcvr::ui::current().card_rounding;
  style.FrameRounding = dcvr::ui::current().rounding;
  style.GrabRounding = dcvr::ui::current().rounding;
  style.TabRounding = dcvr::ui::current().rounding;

  // base text colour follows the theme so plain ImGui text stays legible
  style.Colors[ImGuiCol_Text] = dcvr::ui::current().text;
  style.Colors[ImGuiCol_TextDisabled] = dcvr::ui::current().text_muted;

  // combo modals open centred on the popup layer
  const auto& ui_popup_layer = imgui_ctx->layers()[1];
  dcvr::ui::set_popup_center(ui_popup_layer.vp_center(), float(ui_popup_layer.vp_size.y));

  // let the themed widgets fire the hover haptic and show tooltips
  dcvr::ui::set_hover_haptic([this] { imgui_ctx->vibrate_on_hover(); });
  dcvr::ui::set_tooltip_hook([this](const char* text) { imgui_ctx->tooltip(text); });

  const float TabWidth = dcvr::ui::metrics::sidebar_width;

  if (ImGui::GetIO().WantTextInput) {
    ImGui::SetNextWindowPos(imgui_ctx->layers()[2].vp_center(), ImGuiCond_Always, {0.5, 0.5});
    gui_keyboard();
  }

  ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 30);
  // window background follows the theme, with a user-controlled opacity
  const dcvr::ui::theme& th = dcvr::ui::current();
  ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4{th.background.x, th.background.y, th.background.z, dcvr::ui::background_alpha()});

  ImGui::SetNextWindowPos(imgui_ctx->layers()[0].vp_center(), ImGuiCond_Always, {0.5, 0.5});

  if (current_tab == tab::first_run) {
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, dcvr::ui::metrics::window_padding * 2);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, dcvr::ui::metrics::window_rounding);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, dcvr::ui::metrics::window_border_size);
    ImGui::Begin("DCVR", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_AlwaysAutoResize);
    gui_first_run();
    ImGui::End();
    ImGui::PopStyleVar(4);  // ImGuiStyleVar_FrameRounding, ImGuiStyleVar_WindowPadding, ImGuiStyleVar_WindowRounding, ImGuiStyleVar_WindowBorderSize
  }
  // kiosk overlay wins over the connected launcher while a connection is
  // pending without video; the launcher still shows when revealed or
  // with kiosk mode off
  else if (kiosk_shown) {
    // minimal waiting panel over passthrough instead of the full shell,
    // centred on the (soft head-following) main layer; fully opaque so
    // spawning planes stay hidden behind it
    const dcvr::ui::theme& kiosk_th = dcvr::ui::current();
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4{kiosk_th.background.x, kiosk_th.background.y, kiosk_th.background.z, 1.f});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, dcvr::ui::metrics::window_padding);
    ImGui::SetNextWindowPos(imgui_ctx->layers()[0].vp_center(), ImGuiCond_Always, {0.5, 0.5});
    ImGui::Begin("Kiosk", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize);
    gui_kiosk();
    ImGui::End();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
  } else if (current_tab == tab::connected) {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    ImGui::SetNextWindowSize({1400, 900});
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10);
    ImGui::Begin("DCVR", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove);
    gui_connected(predicted_display_time);
    ImGui::End();
    ImGui::PopStyleVar(2);  // ImGuiStyleVar_WindowPadding, ImGuiStyleVar_FrameRounding
  } else {
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
    ImGui::SetNextWindowSize({1400, 900});
    ImGui::Begin("DCVR", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove);

    auto& config = application::get_config();
    const float TopBarH = dcvr::ui::metrics::top_bar_height;

    // Top bar: logo left, feature toggles / battery / connection status right
    const float side = ImGui::GetFrameHeight() * dcvr::ui::metrics::control_height;
    std::vector<dcvr::ui::top_bar_item> top_items;

    // feature toggle slot: reads its state, toggles on click
    auto toggle_item = [&](const char* icon, const std::string& label, feature f) {
      top_items.push_back({side, [icon, label, f] {
                             const float s = ImGui::GetFrameHeight() * dcvr::ui::metrics::control_height;
                             auto& config = application::get_config();
                             const bool on = config.check_feature(f);
                             if (dcvr::ui::icon_button(icon, {s, s}, on, label))
                               config.set_feature(f, not on);
                           }});
    };

    toggle_item(ICON_FA_MICROPHONE, "Microphone", feature::microphone);
    if (system.hand_tracking_supported())
      toggle_item(ICON_FA_HAND, "Hand tracking", feature::hand_tracking);
    if (application::get_eye_gaze_supported())
      toggle_item(ICON_FA_EYE, "Eye tracking", feature::eye_gaze);
    if (system.face_tracker_supported() != xr::face_tracker_type::none)
      toggle_item(ICON_FA_FACE_SMILE, "Face tracking", feature::face_tracking);
    if (system.body_tracker_supported() != xr::body_tracker_type::none)
      toggle_item(ICON_FA_PERSON, "Body tracking", feature::body_tracking);

    if (auto bat = dcvr::gui::battery_status_indicator(instance.now()))
      top_items.push_back({dcvr::ui::chip_width(bat->label, false, side),
                           [bat = *bat, side] { dcvr::ui::chip(bat.label, bat.style, false, side); }});

    const std::string conn = "Not connected";
    top_items.push_back({dcvr::ui::chip_width(conn, true, side),
                         [conn, side] { dcvr::ui::chip(conn, dcvr::ui::chip_style::muted, true, side); }});

    dcvr::ui::top_bar(TopBarH, about_picture, top_items);

    // content area: content_margin from the sidebar, panel runs to the window's right edge so the scrollbar sits at the edge
    const float content_margin = dcvr::ui::metrics::content_margin;
    ImGui::SetCursorPos({TabWidth + content_margin, TopBarH});

    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {content_margin, 20});
    ImGui::BeginChild("Main", ImVec2(ImGui::GetWindowSize().x - ImGui::GetCursorPosX(), 0), 0);

    // pull the work area in on the right to keep a gap from the wide scrollbar
    {
      ImGuiWindow* main_child = ImGui::GetCurrentWindow();
      main_child->WorkRect.Max.x -= content_margin;
      main_child->ContentRegionRect.Max.x -= content_margin;
    }
    ImGui::SetCursorPosY(20);

    switch (current_tab) {
      case tab::first_run:
      case tab::connected:
        __builtin_unreachable();

      case tab::server_list:
        gui_server_list();
        break;

      case tab::video:
        gui_video();
        break;

      case tab::audio:
        gui_audio();
        break;

      case tab::streaming:
        gui_streaming();
        break;

      case tab::post_processing:
        gui_post_processing();
        break;

      case tab::devices:
        gui_devices();
        break;

      case tab::tracking:
        gui_tracking();
        break;

      case tab::system:
        gui_system();
        break;

      case tab::customize:
        gui_customize(predicted_display_time);
        break;

      case tab::theme:
        gui_theme();
        break;

#if DCVR_CLIENT_DEBUG_MENU
      case tab::debug:
        gui_debug();
        break;
#endif

      case tab::about:
        gui_about();
        break;

      case tab::licenses:
        gui_licenses();
        break;

      case tab::exit:
        application::pop_scene();
        break;
    }

    if (current_tab != last_current_tab) {
      last_current_tab = current_tab;
      ImGui::SetScrollY(0);
    }

    ImGui::Dummy(ImVec2(0, 20));

    ScrollWhenDragging();
    ImGui::EndChild();
    ImGui::PopStyleVar(2);  // ImGuiStyleVar_FrameRounding, ImGuiStyleVar_WindowPadding

    dcvr::ui::begin_sidebar(TopBarH, TabWidth, 3);
    {
      if (dcvr::ui::nav_item(ICON_FA_COMPUTER, "Computers", current_tab == tab::server_list))
        current_tab = tab::server_list;

      dcvr::ui::nav_section("SETTINGS");
      if (dcvr::ui::nav_item(ICON_FA_IMAGE, "Video", current_tab == tab::video))
        current_tab = tab::video;
      if (dcvr::ui::nav_item(ICON_FA_VOLUME_HIGH, "Audio", current_tab == tab::audio))
        current_tab = tab::audio;
      if (dcvr::ui::nav_item(ICON_FA_TOWER_BROADCAST, "Streaming", current_tab == tab::streaming))
        current_tab = tab::streaming;
      if (dcvr::ui::nav_item(ICON_FA_WAND_MAGIC_SPARKLES, "Post-processing", current_tab == tab::post_processing))
        current_tab = tab::post_processing;
      if (dcvr::ui::nav_item(ICON_FA_KEYBOARD, "Devices", current_tab == tab::devices))
        current_tab = tab::devices;
      if (dcvr::ui::nav_item(ICON_FA_LOCATION_CROSSHAIRS, "Tracking", current_tab == tab::tracking))
        current_tab = tab::tracking;
      if (dcvr::ui::nav_item(ICON_FA_GEARS, "System", current_tab == tab::system))
        current_tab = tab::system;

      dcvr::ui::nav_section("PERSONALIZE");
      if (dcvr::ui::nav_item(ICON_FA_IMAGE, "Environment", current_tab == tab::customize))
        current_tab = tab::customize;
      if (dcvr::ui::nav_item(ICON_FA_PALETTE, "Theme", current_tab == tab::theme))
        current_tab = tab::theme;
#if DCVR_CLIENT_DEBUG_MENU
      if (dcvr::ui::nav_item(ICON_FA_BUG_SLASH, "Debug", current_tab == tab::debug))
        current_tab = tab::debug;
#endif

      // pinned to the bottom
      dcvr::ui::sidebar_footer();
      if (dcvr::ui::nav_item(ICON_FA_CIRCLE_INFO, "About", current_tab == tab::about))
        current_tab = tab::about;
      if (dcvr::ui::nav_item(ICON_FA_SCALE_BALANCED, "Licenses", current_tab == tab::licenses))
        current_tab = tab::licenses;
      if (dcvr::ui::nav_item(ICON_FA_DOOR_OPEN, "Exit", current_tab == tab::exit))
        current_tab = tab::exit;
    }
    dcvr::ui::end_sidebar();

    dcvr::ui::shell_dividers(TopBarH, TabWidth);

    ImGui::End();
    ImGui::PopStyleVar();  // ImGuiStyleVar_WindowPadding
  }

  ImGui::PopStyleColor();  // ImGuiCol_WindowBg
  ImGui::PopStyleVar();    // ImGuiStyleVar_ScrollbarSize

  if (not is_gui_visible(*imgui_ctx, predicted_display_time)) {
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4{th.background.x, th.background.y, th.background.z, dcvr::ui::background_alpha()});
    if (system.hand_tracking_supported())
      display_recentering_tip(*imgui_ctx, "Press the grip button or put your palm up\nto move the main window");
    else
      display_recentering_tip(*imgui_ctx, "Press the grip button to move the main window");
    ImGui::PopStyleColor();  // ImGuiCol_WindowBg
  }

#if DCVR_CLIENT_DEBUG_MENU
  {
    input->offset[xr::spaces::grip_left].first = offset_position;
    input->offset[xr::spaces::grip_right].first = offset_position;

    glm::quat qx = glm::quat(std::cos(offset_orientation.x * M_PI / 360), sin(offset_orientation.x * M_PI / 360), 0, 0);
    glm::quat qy = glm::quat(std::cos(offset_orientation.y * M_PI / 360), 0, sin(offset_orientation.y * M_PI / 360), 0);
    glm::quat qz = glm::quat(std::cos(offset_orientation.z * M_PI / 360), 0, 0, sin(offset_orientation.z * M_PI / 360));
    glm::quat q = qz * qy * qx;

    input->offset[xr::spaces::grip_left].second = q;
    input->offset[xr::spaces::grip_right].second = q;

    input->offset[xr::spaces::aim_left].first.z = ray_offset;
    input->offset[xr::spaces::aim_right].first.z = ray_offset;
  }
#endif

  return imgui_ctx->end_frame();
}
