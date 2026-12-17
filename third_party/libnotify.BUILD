load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

# libnotify from Debian bookworm .debs (runtime lib + -dev), extracted into one
# tree by //third_party:deb_repository.bzl. Both amd64 and arm64 packages are
# in @libnotify; pick the host triple's shared library by target CPU. The
# server/common-server targets that consume this are Linux-only.
config_setting(
    name = "linux_aarch64",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:linux",
    ],
)

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

filegroup(
    name = "smoke_files",
    srcs = [
        "usr/include/libnotify/notification.h",
        "usr/include/libnotify/notify.h",
        "usr/include/libnotify/notify-enum-types.h",
        "usr/include/libnotify/notify-features.h",
    ] + select({
        ":linux_aarch64": ["usr/lib/aarch64-linux-gnu/libnotify.so.4.0.0"],
        ":linux_x86_64": ["usr/lib/x86_64-linux-gnu/libnotify.so.4.0.0"],
    }),
    target_compatible_with = ["@platforms//os:linux"],
    visibility = ["//visibility:public"],
)

cc_import(
    name = "notify_import",
    shared_library = select({
        ":linux_aarch64": "usr/lib/aarch64-linux-gnu/libnotify.so.4.0.0",
        ":linux_x86_64": "usr/lib/x86_64-linux-gnu/libnotify.so.4.0.0",
    }),
    target_compatible_with = ["@platforms//os:linux"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "libnotify",
    # The SONAME symlink alongside the real archive: Bazel places shared inputs in per-target _solib dirs on the binary's RUNPATH, and the loader looks up exactly `libnotify.so.4` (DT_SONAME) there.
    srcs = select({
        ":linux_aarch64": ["usr/lib/aarch64-linux-gnu/libnotify.so.4"],
        ":linux_x86_64": ["usr/lib/x86_64-linux-gnu/libnotify.so.4"],
    }),
    hdrs = glob(["usr/include/libnotify/*.h"]),
    includes = ["usr/include"],
    target_compatible_with = ["@platforms//os:linux"],
    visibility = ["//visibility:public"],
    deps = [":notify_import"],
)
