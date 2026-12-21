# Minimal hand-written config so the loader's find_package(VulkanHeaders <ver> CONFIG QUIET) resolves against our vendored headers instead of a host install. VULKAN_HEADERS_INCLUDE_DIR is pre-seeded from cache entries (see //third_party/vulkan_loader); VulkanHeaders_ROOT points here (find_package checks <prefix>/VulkanHeadersConfig.cmake directly).
# Version file next to this one satisfies the loader's versioned lookup (project version 1.4.370 against headers 1.4.370.0, same SDK line).
add_library(Vulkan::Headers INTERFACE IMPORTED)
set_target_properties(
    Vulkan::Headers
    PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${VULKAN_HEADERS_INCLUDE_DIR}"
)
set(VulkanHeaders_VERSION "1.4.370.0")
set(VulkanHeaders_INCLUDE_DIRS "${VULKAN_HEADERS_INCLUDE_DIR}")
