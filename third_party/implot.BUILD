load("@rules_cc//cc:defs.bzl", "cc_library")

# Default ABI (16-bit ImWchar). The shipped client static lib //client:imgui recompiles these sources with IMGUI_USE_WCHAR32 (32-bit) via :implot_hdrs + :srcs/:hdrs below — do not mix :implot and //client:imgui in one binary.
cc_library(
    name = "implot",
    srcs = [":srcs"],
    hdrs = [":hdrs"],
    includes = ["."],
    visibility = ["//visibility:public"],
    deps = ["@imgui"],
)

# Header-only shim for //client:imgui, which recompiles implot sources with IMGUI_USE_WCHAR32 (ImWchar width must match imgui core). Depending on :implot_hdrs provides the -I external/implot root with no symbols (avoids duplicate symbols when //client recompiles). Carries the imgui headers include path since implot.h includes imgui.h.
cc_library(
    name = "implot_hdrs",
    hdrs = [":hdrs"],
    includes = ["."],
    visibility = ["//visibility:public"],
    deps = ["@imgui//:imgui_hdrs"],
)

filegroup(
    name = "srcs",
    srcs = [
        "implot.cpp",
        "implot_items.cpp",
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "hdrs",
    srcs = [
        "implot.h",
        "implot_internal.h",
    ],
    visibility = ["//visibility:public"],
)
