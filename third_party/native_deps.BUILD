load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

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
    name = "avahi",
    srcs = [
        "usr/lib/x86_64-linux-gnu/libavahi-client.so.3",
        "usr/lib/x86_64-linux-gnu/libavahi-common.so.3",
        "usr/lib/x86_64-linux-gnu/libavahi-glib.so.1",
    ],
    hdrs = glob([
        "usr/include/avahi-client/*.h",
        "usr/include/avahi-common/*.h",
        "usr/include/avahi-glib/*.h",
    ]),
    includes = ["usr/include"],
    target_compatible_with = ["@platforms//os:linux"],
    deps = [":glib"],
)

cc_library(
    name = "ffmpeg",
    srcs = [
        "usr/lib/x86_64-linux-gnu/libavcodec.so.62",
        "usr/lib/x86_64-linux-gnu/libavutil.so.60",
        "usr/lib/x86_64-linux-gnu/libswscale.so.9",
        "usr/lib/x86_64-linux-gnu/libswresample.so.6",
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

cc_library(
    name = "libpng",
    srcs = ["usr/lib/x86_64-linux-gnu/libpng16.so.16"],
    hdrs = glob([
        "usr/include/png*.h",
        "usr/include/libpng16/**/*.h",
    ]),
    includes = ["usr/include"],
    target_compatible_with = ["@platforms//os:linux"],
)

cc_library(
    name = "libxml2",
    srcs = ["usr/lib/x86_64-linux-gnu/libxml2.so.16"],
    hdrs = glob(["usr/include/libxml2/**/*.h"]),
    includes = [
        "usr/include/libxml2",
    ],
    target_compatible_with = ["@platforms//os:linux"],
)

cc_library(
    name = "librsvg",
    srcs = [
        "usr/lib/x86_64-linux-gnu/libcairo.so.2",
        "usr/lib/x86_64-linux-gnu/libgdk_pixbuf-2.0.so.0",
        "usr/lib/x86_64-linux-gnu/librsvg-2.so.2",
    ],
    hdrs = glob([
        "usr/include/librsvg-2.0/**/*.h",
        "usr/include/cairo/**/*.h",
        "usr/include/gdk-pixbuf-2.0/**/*.h",
    ]),
    includes = [
        "usr/include/cairo",
        "usr/include/gdk-pixbuf-2.0",
        "usr/include/librsvg-2.0",
    ],
    target_compatible_with = ["@platforms//os:linux"],
    deps = [
        ":glib",
        ":libpng",
    ],
)

cc_library(
    name = "libarchive",
    srcs = ["usr/lib/x86_64-linux-gnu/libarchive.so.13"],
    hdrs = [
        "usr/include/archive.h",
        "usr/include/archive_entry.h",
    ],
    includes = ["usr/include"],
    target_compatible_with = ["@platforms//os:linux"],
    deps = [":libxml2"],
)

cc_library(
    name = "libnotify",
    srcs = ["usr/lib/x86_64-linux-gnu/libnotify.so.4"],
    hdrs = glob(["usr/include/libnotify/*.h"]),
    includes = ["usr/include"],
    target_compatible_with = ["@platforms//os:linux"],
)
