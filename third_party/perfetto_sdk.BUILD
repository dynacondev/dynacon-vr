load("@rules_cc//cc:defs.bzl", "cc_library")

# Perfetto C++ SDK sources (flat zip: perfetto.h + perfetto.cc). Compiled in place — the amalgamation is self-contained
filegroup(
    name = "src",
    srcs = glob(["**"]),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "perfetto",
    srcs = ["perfetto.cc"],
    hdrs = ["perfetto.h"],
    copts = ["-w"],
    includes = ["."],
    # dl/pthread exist on glibc hosts only (Bionic/macOS have no -lpthread).
    linkopts = select({
        "@platforms//os:linux": [
            "-ldl",
            "-lpthread",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)
