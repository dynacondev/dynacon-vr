// Smoke for //client:imgui (shipped client static lib): proves the single-ABI
// static lib links — imgui core + freetype backend + vulkan backend + implot —
// and that IMGUI_USE_WCHAR32 / IMGUI_ENABLE_FREETYPE are active for consumers.
// Headless by design: the Vulkan backend is link-referenced only (no VkInstance
// or device), font baking + frame render run CPU-only with no GPU.
#include <cassert>

#include "backends/imgui_impl_vulkan.h"
#include "imgui.h"
#include "implot.h"
#include "misc/freetype/imgui_freetype.h"

static_assert(sizeof(ImWchar) == 4, "IMGUI_USE_WCHAR32 must make ImWchar 32-bit");

int main() {
  ImGuiContext* ctx = ImGui::CreateContext();
  assert(ctx != nullptr);
  ImGui::SetCurrentContext(ctx);

  // FreeType backend compiled in (IMGUI_ENABLE_FREETYPE): loader exists and
  // can be selected as the atlas font loader, as client/render/imgui_impl.cpp
  // relies on file-based font loading. Baking proves the rasterizer path.
  const ImFontLoader* loader = ImGuiFreeType::GetFontLoader();
  assert(loader != nullptr);
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  io.LogFilename = nullptr;
  io.Fonts->SetFontLoader(loader);
  io.DisplaySize = ImVec2(1280.0f, 720.0f);
  io.DeltaTime = 1.0f / 60.0f;
  unsigned char* pixels = nullptr;
  int tex_w = 0;
  int tex_h = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &tex_w, &tex_h);
  assert(pixels != nullptr);
  assert(tex_w > 0 && tex_h > 0);

  ImPlotContext* plot_ctx = ImPlot::CreateContext();
  assert(plot_ctx != nullptr);
  ImPlot::SetCurrentContext(plot_ctx);

  // Vulkan backend linked in (proves backends/imgui_impl_vulkan.cpp compiled
  // against vendored headers). Referenced only — calling Init needs a device.
  (void)sizeof(ImGui_ImplVulkan_InitInfo);
  auto shutdown_fn = &ImGui_ImplVulkan_Shutdown;
  auto new_frame_fn = &ImGui_ImplVulkan_NewFrame;
  assert(shutdown_fn != nullptr);
  assert(new_frame_fn != nullptr);

  ImGui::NewFrame();
  ImGui::Text("smoke %d", 42);
  ImGui::Render();

  ImPlot::DestroyContext(plot_ctx);
  ImGui::DestroyContext(ctx);
  ImGui::SetCurrentContext(nullptr);
  return 0;
}
