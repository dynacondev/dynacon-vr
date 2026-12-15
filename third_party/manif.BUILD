load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "manif",
    hdrs = glob([
        "external/tl/tl/*.hpp",
        "include/manif/*.h",
        "include/manif/**/*.h",
    ]),
    includes = [
        "external/tl",
        "include",
    ],
    visibility = ["//visibility:public"],
    deps = ["@eigen"],
)
