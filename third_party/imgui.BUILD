load("@rules_cc//cc:defs.bzl", "cc_library")

# Core only. imgui_freetype.cpp + backends/imgui_impl_vulkan.* (used by client/render/imgui_impl.cpp) compile in //client:imgui, which also sets IMGUI_ENABLE_FREETYPE / IMGUI_USE_WCHAR32 (see client/BUILD.bazel).
# Do not mix this default-ABI target with //client:imgui in one binary (ImWchar width ODR violation: 16-bit here vs 32-bit there).
cc_library(
    name = "imgui",
    srcs = [":core_srcs"],
    hdrs = [":core_hdrs"],
    includes = ["."],
    visibility = ["//visibility:public"],
)

# Header-only shim for //client:imgui. It recompiles the core sources above with IMGUI_USE_WCHAR32 / IMGUI_ENABLE_FREETYPE (ABI: ImWchar width), so it must NOT link :imgui (duplicate symbols). Depending on :imgui_hdrs provides the -I external/imgui root (for <backends/...>, <imgui.h>) with no symbols. Consume only via //client:imgui (32-bit ABI); direct consumers silently get the 16-bit headers.
cc_library(
    name = "imgui_hdrs",
    hdrs = [":core_hdrs"],
    includes = ["."],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "core_srcs",
    srcs = [
        "imgui.cpp",
        "imgui_demo.cpp",
        "imgui_draw.cpp",
        "imgui_tables.cpp",
        "imgui_widgets.cpp",
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "core_hdrs",
    srcs = [
        "imconfig.h",
        "imgui.h",
        "imgui_internal.h",
        "imstb_rectpack.h",
        "imstb_textedit.h",
        "imstb_truetype.h",
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "freetype_srcs",
    srcs = ["misc/freetype/imgui_freetype.cpp"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "freetype_hdrs",
    srcs = ["misc/freetype/imgui_freetype.h"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "vulkan_backend_srcs",
    srcs = ["backends/imgui_impl_vulkan.cpp"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "vulkan_backend_hdrs",
    srcs = ["backends/imgui_impl_vulkan.h"],
    visibility = ["//visibility:public"],
)
