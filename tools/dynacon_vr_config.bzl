"""wivrn_config.h generation (mirrors configure_file(wivrn_config.h.in)).

Feature flags are single-sourced here: string attrs fed by select() in the
BUILD file, so the header carries the right values for every consumer
(//common, //client and //server alike) with no command-line -D duplication
that -Wmacro-redefined would reject.

The server-facing defaults below mirror the old CMake option defaults (the
`server` preset): all four encoders and PipeWire ON, Lighthouse/SolarXR ON,
debug-GUI/RenderDoc/V4L2 OFF. They are shared by every consumer because the
header is generated once and rides //common's common_hdrs; //client currently
only reads PipeWire behind #ifndef __ANDROID__ (and V4L2/RenderDoc, both 0),
so Android is unaffected, but the shared default needs revisiting when the
Linux client wires its own backends. Full `--define` + select() wiring for
these switches is intentionally left for follow-up (noted in
//server/BUILD.bazel); this stage builds the default server configuration.
"""

_ALL_FLAGS = [
    "WIVRN_USE_NVENC",
    "WIVRN_USE_VAAPI",
    "WIVRN_USE_VULKAN_ENCODE",
    "WIVRN_USE_X264",
    "WIVRN_USE_V4L2",
    "WIVRN_USE_PIPEWIRE",
    "WIVRN_FEATURE_DEBUG_GUI",
    "WIVRN_FEATURE_RENDERDOC",
    "WIVRN_FEATURE_STEAMVR_LIGHTHOUSE",
    "WIVRN_FEATURE_SOLARXR",
    "WIVRN_CLIENT_DEBUG_MENU",
]

def _dynacon_vr_config_impl(ctx):
    out = ctx.actions.declare_file("wivrn_config.h")
    values = {
        "WIVRN_USE_NVENC": ctx.attr.use_nvenc,
        "WIVRN_USE_VAAPI": ctx.attr.use_vaapi,
        "WIVRN_USE_VULKAN_ENCODE": ctx.attr.use_vulkan_encode,
        "WIVRN_USE_X264": ctx.attr.use_x264,
        "WIVRN_USE_V4L2": ctx.attr.use_v4l2,
        "WIVRN_USE_PIPEWIRE": ctx.attr.use_pipewire,
        "WIVRN_FEATURE_DEBUG_GUI": ctx.attr.feature_debug_gui,
        "WIVRN_FEATURE_RENDERDOC": ctx.attr.feature_renderdoc,
        "WIVRN_FEATURE_STEAMVR_LIGHTHOUSE": ctx.attr.feature_steamvr_lighthouse,
        "WIVRN_FEATURE_SOLARXR": ctx.attr.feature_solarxr,
        "WIVRN_CLIENT_DEBUG_MENU": ctx.attr.client_debug_menu,
    }
    cmd = ["sed"]
    for flag in _ALL_FLAGS:
        cmd.append("-e 's/#cmakedefine01 {flag}/#define {flag} {value}/'".format(
            flag = flag,
            value = values[flag],
        ))
    cmd += [
        "-e 's,@CMAKE_INSTALL_PREFIX@,/usr/local,'",
        "-e 's,@OVR_COMPAT_SEARCH_PATH@,/opt/xrizer:/usr/local/lib/OpenComposite:/usr/lib/OpenComposite:/opt/OpenComposite:/opt/opencomposite:/opt/VapoR:/usr/local/lib/VapoR,'",
        "-e 's,@WIVRN_ENVIRONMENTS_URL@,https://github.com/WiVRn/WiVRn-environments/releases/latest/download/index.json,'",
        ctx.file.src.path,
        ">",
        out.path,
    ]

    # NB: no stamped values here (unlike version.cpp): the inputs are the
    # template plus configuration, both fully tracked.
    ctx.actions.run_shell(
        inputs = [ctx.file.src],
        outputs = [out],
        command = " ".join(cmd),
    )
    return [DefaultInfo(files = depset([out]))]

dynacon_vr_config = rule(
    implementation = _dynacon_vr_config_impl,
    attrs = {
        "src": attr.label(
            allow_single_file = True,
            mandatory = True,
            doc = "wivrn_config.h.in template.",
        ),
        "client_debug_menu": attr.string(
            default = "0",
            doc = "WIVRN_CLIENT_DEBUG_MENU (old default OFF).",
        ),
        "use_nvenc": attr.string(
            default = "1",
            doc = "WIVRN_USE_NVENC (old CMake default ON).",
        ),
        "use_vaapi": attr.string(
            default = "1",
            doc = "WIVRN_USE_VAAPI (old CMake default ON).",
        ),
        "use_vulkan_encode": attr.string(
            default = "1",
            doc = "WIVRN_USE_VULKAN_ENCODE (old CMake default ON).",
        ),
        "use_x264": attr.string(
            default = "1",
            doc = "WIVRN_USE_X264 (old CMake default ON).",
        ),
        "use_v4l2": attr.string(
            default = "0",
            doc = "WIVRN_USE_V4L2 (old CMake default OFF; server has no readers).",
        ),
        "use_pipewire": attr.string(
            default = "1",
            doc = "WIVRN_USE_PIPEWIRE (old CMake default ON).",
        ),
        "feature_debug_gui": attr.string(
            default = "0",
            doc = "WIVRN_FEATURE_DEBUG_GUI (old CMake default OFF).",
        ),
        "feature_renderdoc": attr.string(
            default = "0",
            doc = "WIVRN_FEATURE_RENDERDOC (old CMake default OFF).",
        ),
        "feature_steamvr_lighthouse": attr.string(
            default = "1",
            doc = "WIVRN_FEATURE_STEAMVR_LIGHTHOUSE (old CMake default ON).",
        ),
        "feature_solarxr": attr.string(
            default = "1",
            doc = "WIVRN_FEATURE_SOLARXR (old CMake default ON).",
        ),
    },
)
