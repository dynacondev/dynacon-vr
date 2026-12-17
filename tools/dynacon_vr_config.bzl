"""wivrn_config.h generation (mirrors configure_file(wivrn_config.h.in)).

Feature flags are single-sourced here: string attrs fed by select() in the
BUILD file, so the header carries the right values for every consumer
(//common and //client alike) with no command-line -D duplication that
-Wmacro-redefined would reject. Flags that are unconditionally OFF for the
client build (encoders, debug-GUI, lighthouse/solarxr, ...) are pinned 0,
matching the old CMake defaults; pipewire/V4L2 gain select()s at the
Linux-client stage.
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
        "WIVRN_CLIENT_DEBUG_MENU": ctx.attr.client_debug_menu,
    }
    cmd = ["sed"]
    for flag in _ALL_FLAGS:
        cmd.append("-e 's/#cmakedefine01 {flag}/#define {flag} {value}/'".format(
            flag = flag,
            value = values.get(flag, "0"),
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
    },
)
