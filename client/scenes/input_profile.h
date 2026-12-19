#pragma once

#include <openxr/openxr.h>
#include <xr/space.h>

#include <cstdint>
#include <entt/fwd.hpp>
#include <filesystem>
#include <glm/glm.hpp>
#include <magic_enum_containers.hpp>
#include <span>

#include "scene.h"

struct input_profile {
  std::string id;

  entt::entity left_ray;
  entt::entity right_ray;

  magic_enum::containers::array<xr::spaces, std::pair<glm::vec3, glm::quat>> offset;

  input_profile(scene& scene, const std::filesystem::path& json_profile, uint32_t layer_mask_controller, uint32_t layer_mask_ray, XrAction left_trigger = XR_NULL_HANDLE, XrAction right_trigger = XR_NULL_HANDLE);

  // application::poll_actions() must have been called before
  void apply(
      entt::registry& scene,
      XrSpace world_space,
      XrTime predicted_display_time,
      bool hide_left_controller,
      bool hide_left_ray,
      bool hide_right_controller,
      bool hide_right_ray,
      std::span<glm::mat4> world_to_window);
};
