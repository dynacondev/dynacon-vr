#pragma once

#include <vulkan/vulkan_raii.hpp>

#include "scene_components.h"
#include "utils/thread_safe.h"
#include <entt/core/fwd.hpp>
#include <filesystem>
#include <functional>

class scene_loader {
  vk::raii::Device& device;
  vk::raii::PhysicalDevice physical_device;
  thread_safe<vk::raii::Queue>& queue;
  uint32_t queue_family_index;
  std::shared_ptr<renderer::material> default_material;
  std::filesystem::path texture_cache;

  std::shared_ptr<entt::registry> operator()(
      std::span<const std::byte> data,
      const std::string& name = "",
      const std::filesystem::path& parent_path = "",
      const std::filesystem::path& gltf_texture_cache = "",
      std::function<void(float)> progress_cb = {});

 public:
  scene_loader(
      vk::raii::Device& device,
      vk::raii::PhysicalDevice physical_device,
      thread_safe<vk::raii::Queue>& queue,
      uint32_t queue_family_index,
      std::shared_ptr<renderer::material> default_material,
      std::filesystem::path texture_cache);

  scene_loader(const scene_loader&) = default;

  std::shared_ptr<entt::registry> operator()(
      const std::filesystem::path& gltf_path,
      std::function<void(float)> progress_cb = {});

  void clear_texture_cache();
};
