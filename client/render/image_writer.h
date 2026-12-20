#pragma once

#include <vulkan/vulkan.hpp>

#include "utils/thread_safe.h"
#include "vk/allocation.h"
#include <filesystem>

void write_image(
    vk::raii::Device& device,
    thread_safe<vk::raii::Queue>& queue,
    uint32_t queue_family_index,
    const std::filesystem::path& path,
    vk::Image image,
    const vk::ImageCreateInfo& info);

inline void write_image(
    vk::raii::Device& device,
    thread_safe<vk::raii::Queue>& queue,
    uint32_t queue_family_index,
    const std::filesystem::path& path,
    const image_allocation& image) {
  write_image(device, queue, queue_family_index, path, (vk::Image)image, image.info());
}
