"""Thin Bazel wrappers for mise/conda-provisioned native link libraries.

The mise postinstall hook materialises third_party/conda/<pkg>/include as a
gitignored file-symlink tree from the pinned conda prefix, plus a single
third_party/conda/runtime/sonames closure tree for the shared libraries.
This macro turns a package's headers plus its direct shared libraries into a
cc_library. The direct .so files land in this target's solib dir; transitive
conda dependencies are resolved at link/run time through the classic
DT_RPATH entry on the final binary (see //server:dynacon-vr-server and
//common:dynacon-vr-common-server). Linux-only: the matching mise tools are
pinned with `os = ["linux"]` and the server targets are Linux-only too.
"""

load("@rules_cc//cc:defs.bzl", "cc_library")

def conda_library(name, hdrs = [], includes = [], srcs = [], deps = []):
    """Wraps one conda package's headers and direct shared libraries.

    Args:
      name: target name.
      hdrs: header labels/globs (the caller supplies glob results).
      includes: package-relative include roots.
      srcs: direct shared-library SONAME files for this package.
      deps: dependencies on other conda wrapper targets.
    """
    cc_library(
        name = name,
        srcs = srcs,
        hdrs = hdrs,
        includes = includes,
        deps = deps,
        target_compatible_with = ["@platforms//os:linux"],
        visibility = ["//visibility:public"],
    )
