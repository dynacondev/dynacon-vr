load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "spirv_reflect",
    srcs = ["spirv_reflect.c"],
    hdrs = [
        "include/spirv/unified1/spirv.h",
        "spirv_reflect.h",
    ],
    includes = [
        ".",
        "include",
    ],
    visibility = ["//visibility:public"],
)
