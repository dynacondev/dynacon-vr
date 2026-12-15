load("@rules_cc//cc:defs.bzl", "cc_library")

filegroup(
    name = "src",
    srcs = glob(["**"]),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "xrt_headers",
    hdrs = glob(
        [
            "src/xrt/**/*.h",
            "src/xrt/**/*.hpp",
        ],
    ),
    includes = [
        "src/xrt/auxiliary",
        "src/xrt/compositor",
        "src/xrt/drivers/solarxr",
        "src/xrt/drivers/steamvr_lh",
        "src/xrt/include",
    ],
    visibility = ["//visibility:public"],
)
