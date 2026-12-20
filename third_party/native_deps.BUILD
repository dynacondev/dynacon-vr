load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

# Exposed so //packaging can derive the native-deps library directory for
# dpkg-shlibdeps' -l search path (the staged binaries' RPATHs point into the
# Bazel execroot, which does not exist in the package tree).
exports_files(["usr/lib/x86_64-linux-gnu/libavcodec.so.62"])

cc_library(
    name = "glib",
    srcs = [
        "usr/lib/x86_64-linux-gnu/libgio-2.0.so.0",
        "usr/lib/x86_64-linux-gnu/libglib-2.0.so.0",
        "usr/lib/x86_64-linux-gnu/libgmodule-2.0.so.0",
        "usr/lib/x86_64-linux-gnu/libgobject-2.0.so.0",
    ],
    hdrs = glob([
        "usr/include/glib-2.0/**/*.h",
        "usr/include/gio-unix-2.0/**/*.h",
        "usr/lib/x86_64-linux-gnu/glib-2.0/include/**/*.h",
    ]),
    includes = [
        "usr/include",
        "usr/include/gio-unix-2.0",
        "usr/include/glib-2.0",
        "usr/lib/x86_64-linux-gnu/glib-2.0/include",
    ],
    target_compatible_with = ["@platforms//os:linux"],
)

cc_library(
    name = "ffmpeg",
    srcs = [
        "usr/lib/x86_64-linux-gnu/libavcodec.so.62",
        "usr/lib/x86_64-linux-gnu/libavutil.so.60",
        "usr/lib/x86_64-linux-gnu/libswresample.so.6",
        "usr/lib/x86_64-linux-gnu/libswscale.so.9",
    ],
    hdrs = glob([
        "usr/include/x86_64-linux-gnu/libavcodec/**/*.h",
        "usr/include/x86_64-linux-gnu/libavutil/**/*.h",
        "usr/include/x86_64-linux-gnu/libswscale/**/*.h",
    ]),
    includes = [
        "usr/include/x86_64-linux-gnu",
    ],
    target_compatible_with = ["@platforms//os:linux"],
)

cc_library(
    name = "libdrm",
    srcs = ["usr/lib/x86_64-linux-gnu/libdrm.so.2"],
    hdrs = glob(["usr/include/libdrm/*.h"]),
    includes = [
        "usr/include",
        "usr/include/libdrm",
    ],
    target_compatible_with = ["@platforms//os:linux"],
)

cc_library(
    name = "x264",
    srcs = ["usr/lib/x86_64-linux-gnu/libx264.so.165"],
    hdrs = [
        "usr/include/x264.h",
        "usr/include/x264_config.h",
    ],
    includes = ["usr/include"],
    target_compatible_with = ["@platforms//os:linux"],
)

cc_library(
    name = "pipewire",
    srcs = ["usr/lib/x86_64-linux-gnu/libpipewire-0.3.so.0"],
    hdrs = glob([
        "usr/include/pipewire-0.3/**/*.h",
        "usr/include/spa-0.2/**/*.h",
    ]),
    includes = [
        "usr/include/pipewire-0.3",
        "usr/include/spa-0.2",
    ],
    target_compatible_with = ["@platforms//os:linux"],
)
