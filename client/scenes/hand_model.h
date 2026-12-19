#pragma once

#include <openxr/openxr.h>

#include <entt/fwd.hpp>
#include <filesystem>

#include "scene.h"
#include "xr/hand_tracker.h"

namespace hand_model {
void add_hand(scene& scene,
              XrHandEXT hand,
              const std::filesystem::path& gltf_path,
              uint32_t layer_mask);

void add_hand(scene& scene,
              XrHandEXT hand,
              const xr::hand_tracker::mesh_data& mesh,
              uint32_t layer_mask);

void apply(entt::registry& scene,
           const xr::hand_tracker::joint_array* left_hand,
           const xr::hand_tracker::joint_array* right_hand);
};  // namespace hand_model
