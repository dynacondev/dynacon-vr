#pragma once

#include <vulkan/vulkan_raii.hpp>

#include <span>
#include <vector>

class growable_descriptor_pool {
  friend struct descriptor_set;

  struct pool {
    int free_count;
    vk::raii::DescriptorPool descriptor_pool;
  };

  vk::raii::Device& device;
  vk::DescriptorSetLayout layout_;

  int descriptorsets_per_pool;
  std::vector<vk::DescriptorPoolSize> size;
  std::vector<pool> pools;

 public:
  growable_descriptor_pool(vk::raii::Device& device, vk::raii::DescriptorSetLayout& layout, std::span<const vk::DescriptorSetLayoutBinding> bindings, int descriptorsets_per_pool = 100);

  std::shared_ptr<vk::raii::DescriptorSet> allocate();
};
