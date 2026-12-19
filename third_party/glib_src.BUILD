package(default_visibility = ["//visibility:public"])

# Source map for the pinned glib tarball (MODULE.bazel): only the
# gdbus-codegen tool is consumed (//third_party/gdbus_codegen stages it into
# the layout the script expects). The tarball ships no BUILD files, so
# everything stays in this root package.
exports_files(glob(["gio/gdbus-2.0/codegen/**"]))

filegroup(
    name = "gdbus_codegen_srcs",
    srcs = glob(["gio/gdbus-2.0/codegen/*"]),
)
