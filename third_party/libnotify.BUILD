load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

# libnotify from two Debian bookworm .debs (runtime lib + -dev), extracted into one tree by //third_party:deb_repository.bzl
filegroup(
    name = "smoke_files",
    srcs = [
        "usr/include/libnotify/notification.h",
        "usr/include/libnotify/notify.h",
        "usr/include/libnotify/notify-enum-types.h",
        "usr/include/libnotify/notify-features.h",
        "usr/lib/x86_64-linux-gnu/libnotify.so.4.0.0",
    ],
    visibility = ["//visibility:public"],
)

cc_import(
    name = "notify_import",
    shared_library = "usr/lib/x86_64-linux-gnu/libnotify.so.4.0.0",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "libnotify",
    # The SONAME symlink alongside the real archive: Bazel places shared inputs in per-target _solib dirs on the binary's RUNPATH, and the loader looks up exactly `libnotify.so.4` (DT_SONAME) there.
    srcs = ["usr/lib/x86_64-linux-gnu/libnotify.so.4"],
    hdrs = glob(["usr/include/libnotify/*.h"]),
    includes = ["usr/include"],
    visibility = ["//visibility:public"],
    deps = [":notify_import"],
)
