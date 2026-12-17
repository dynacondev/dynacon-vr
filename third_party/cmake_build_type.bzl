"""Select CMake build type from Bazel compilation mode.

CMake's Release configuration appends -O3 -DNDEBUG even when the Bazel
toolchain is fastbuild; keep Release only in opt/release builds, and use Debug
for fastbuild so debug APKs remain unoptimized end-to-end.
"""

def with_cmake_build_type(entries):
    return select({
        "//platforms:opt": entries | {"CMAKE_BUILD_TYPE": "Release"},
        "//conditions:default": entries | {"CMAKE_BUILD_TYPE": "Debug"},
    })
