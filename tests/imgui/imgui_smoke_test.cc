#include <cassert>

#include "imgui.h"

namespace {

void check_context() {
  assert(IMGUI_VERSION_NUM >= 19260);
  ImGuiContext* ctx = ImGui::CreateContext();
  assert(ctx != nullptr);
  ImGui::SetCurrentContext(ctx);
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;
  io.LogFilename = nullptr;
  io.DisplaySize = ImVec2(1280.0f, 720.0f);
  io.DeltaTime = 1.0f / 60.0f;
  unsigned char* pixels = nullptr;
  int tex_w = 0;
  int tex_h = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &tex_w, &tex_h);
  assert(pixels != nullptr);
  ImGui::NewFrame();
  ImGui::Text("smoke %d", 42);
  ImGui::Render();
  ImGui::DestroyContext(ctx);
  ImGui::SetCurrentContext(nullptr);
}

}  // namespace

int main() {
  check_context();
  return 0;
}
