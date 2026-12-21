load("@rules_cc//cc:defs.bzl", "cc_library")

filegroup(
    name = "src",
    srcs = glob(["**"]),
    visibility = ["//visibility:public"],
)

# Monado's bundled OpenXR headers (the old CMake xrt-external-openxr
# INTERFACE target) are exposed via the header include root in xrt_headers.
# The server shader pipeline compiles monado's render layer.comp; export the
# files so //server can address layer.comp as a genrule src directly.
exports_files(
    glob(["src/xrt/auxiliary/render/shaders/*"]),
    visibility = ["//visibility:public"],
)

filegroup(
    name = "render_shader_incs",
    srcs = glob(["src/xrt/auxiliary/render/shaders/*.inc.glsl"]),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "xrt_headers",
    hdrs = glob(
        [
            "src/external/openxr_includes/**/*.h",
            "src/xrt/**/*.h",
            "src/xrt/**/*.hpp",
            "src/xrt/auxiliary/render/shaders/*.inc.glsl",
        ],
    ),
    includes = [
        "src/external/openxr_includes",
        "src/xrt/auxiliary",
        # main (Dec 2026): upstream split the base headers into per-lib
        # subdirs, each a PUBLIC include root of its static lib.
        "src/xrt/base",
        "src/xrt/base/app",
        "src/xrt/base/devices",
        "src/xrt/base/sinks",
        "src/xrt/base/space",
        "src/xrt/compositor",
        "src/xrt/include",
        "src/xrt/ipc",
        "src/xrt/targets/helpers",
    ],
    visibility = ["//visibility:public"],
)

exports_files(
    ["cmake/openxr_runtime/generate_openxr_runtime_manifest.py"],
    visibility = ["//visibility:public"],
)
