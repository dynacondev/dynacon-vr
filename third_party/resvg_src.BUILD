package(default_visibility = ["//visibility:public"])

# Source map for the upstream resvg v0.51.0 tree (fetched + pinned in
# MODULE.bazel). The tarball ships no BUILD files, so every path below stays
# in this root package and is addressable as "@resvg_src//:<path>". The
# workspace-member crates are compiled by //third_party/resvg from these
# filegroups; crate_universe (@resvg_crates) provides their registry deps.

exports_files(glob(["**"]))

# svgtypes: no [[bin]], everything is the library.
filegroup(
    name = "svgtypes_srcs",
    srcs = glob(["crates/svgtypes/src/**/*.rs"]),
)

# usvg: src/main.rs is the usvg CLI, which this repo does not build; the
# library is the part resvg consumes.
filegroup(
    name = "usvg_srcs",
    srcs = glob(
        ["crates/usvg/src/**/*.rs"],
        exclude = ["crates/usvg/src/main.rs"],
    ),
)

# resvg: src/main.rs is the resvg CLI, built separately as
# //third_party/resvg:resvg (crate_root below), so keep it out of the library.
filegroup(
    name = "resvg_lib_srcs",
    srcs = glob(
        ["crates/resvg/src/**/*.rs"],
        exclude = ["crates/resvg/src/main.rs"],
    ),
)

filegroup(
    name = "resvg_cli_srcs",
    srcs = ["crates/resvg/src/main.rs"],
)

# c-api: a single lib.rs; the C ABI header ships next to it.
filegroup(
    name = "c_api_srcs",
    srcs = ["crates/c-api/lib.rs"],
)

filegroup(
    name = "c_api_header",
    srcs = ["crates/c-api/resvg.h"],
)
