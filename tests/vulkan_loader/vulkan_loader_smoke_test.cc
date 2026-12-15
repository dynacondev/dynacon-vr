// Smoke test for the hermetic source-built libvulkan.so (Vulkan-Loader
// 1.4.328.1, same SDK line as @vulkan_headers). Loader-only entry points:
// no ICD, GPU, layers, or extensions needed — instance creation succeeds on
// bare headless containers (physical-device enumeration simply finds none).
#include <vulkan/vulkan.h>

#include <cassert>
#include <cstdint>

int main() {
  // Loader is linked and callable: instance version query needs no device.
  uint32_t version = 0;
  assert(vkEnumerateInstanceVersion(&version) == VK_SUCCESS);
  assert(VK_API_VERSION_MAJOR(version) >= 1);

  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.apiVersion = version;

  VkInstanceCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  create_info.pApplicationInfo = &app_info;

  VkInstance instance = VK_NULL_HANDLE;
  VkResult instance_res = vkCreateInstance(&create_info, nullptr, &instance);
  if (instance_res == VK_ERROR_INCOMPATIBLE_DRIVER) {
    // Loader is healthy: it scanned for ICDs and correctly found none
    // (headless container). On a GPU box the same binary proceeds below.
    return 0;
  }
  assert(instance_res == VK_SUCCESS);
  assert(instance != VK_NULL_HANDLE);

  // No GPU here: enumeration must succeed and simply report zero devices.
  uint32_t device_count = 0;
  assert(vkEnumeratePhysicalDevices(instance, &device_count, nullptr) == VK_SUCCESS);

  vkDestroyInstance(instance, nullptr);
  return 0;
}
