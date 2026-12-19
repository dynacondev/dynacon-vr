load("@rules_cc//cc:defs.bzl", "cc_library")

filegroup(
    name = "src",
    srcs = glob(["**"]),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "ktx_headers",
    hdrs = glob([
        "include/*.h",
        "include/KHR/*.h",
    ]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
