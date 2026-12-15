#include <cassert>

#include "imgui.h"
#include "implot.h"

namespace {

void check_context() {
  assert(IMGUI_VERSION_NUM >= 19260);
  ImGuiContext* imgui_ctx = ImGui::CreateContext();
  assert(imgui_ctx != nullptr);
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  io.LogFilename = nullptr;
  io.DisplaySize = ImVec2(1280.0f, 720.0f);
  io.DeltaTime = 1.0f / 60.0f;
  unsigned char* pixels = nullptr;
  int tex_w = 0;
  int tex_h = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &tex_w, &tex_h);

  ImPlotContext* plot_ctx = ImPlot::CreateContext();
  assert(plot_ctx != nullptr);
  ImPlot::DestroyContext(plot_ctx);
  ImGui::DestroyContext(imgui_ctx);
  ImGui::SetCurrentContext(nullptr);
}

}  // namespace

int main() {
  check_context();
  return 0;
}
