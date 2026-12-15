load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "uni-algo",
    srcs = ["src/data.cpp"],
    hdrs = glob([
        "include/uni_algo/*.h",
        "include/uni_algo/**/*.h",
    ]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
