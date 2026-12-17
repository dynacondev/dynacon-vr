"""Shared C++ compile posture (mirrors old-build/CMakeLists.txt global flags)."""

DYNACON_VR_COPTS = [
    # Global C++23 posture (old CMake sets CMAKE_CXX_STANDARD 23; the server's
    # target_compile_features(cxx_std_20) only raises a floor, it does not
    # downgrade). Explicit: the hermetic LLVM toolchain already defaults to
    # C++23, but the NDK toolchain defaults to C++17 — user copts come after
    # toolchain flags.
    "-std=c++23",
    # NOTE: -DNDEBUG is release/opt-only — see DYNACON_VR_RELEASE_COPTS below.
    # Debug variants keep assertions and the client's #ifndef NDEBUG debug-report
    # / Android validation-layer code.
    # Old CMake + Gradle build everything with IPO
    # (CMAKE_INTERPROCEDURAL_OPTIMIZATION=ON); thin LTO is what CMake uses
    # for Clang. Applies to static archives too (bitcode in .a, optimized
    # at the final link) — same as the old global default.
    "-flto=thin",
    "-fdiagnostics-color",
    "-Wall",
    "-Wextra",
    "-pedantic",
    "-ffast-math",
    "-Wundef",
    "-Wno-missing-field-initializers",
    "-Wno-unused-parameter",
    "-Wno-comment",
    "-Wno-unused-variable",
    "-Wno-sign-compare",
    # Clang-only world (hermetic LLVM host toolchain + NDK clang): the old
    # GNU-only -Wno-volatile/-Wno-array-bounds entries are dead.
    "-Wno-deprecated-volatile",
    "-Wno-unneeded-internal-declaration",
    "-Wno-c99-extensions",
    "-Wno-unused-private-field",
    # Vendored VMA decorates its API with Clang's _Nonnull/_Nullable, which
    # newer Clangs diagnose as an extension in C++, and its own annotations
    # are incomplete/brittle under the newer nullability and thread-safety
    # analyses. None of our own code uses nullability or thread-safety
    # annotations, so these lose nothing.
    "-Wno-nullability-extension",
    "-Wno-nullability-completeness",
    "-Wno-thread-safety-analysis",
    # BCR boost.pfr 1.92 uses C++26 structured-binding packs/pack indexing
    # even in C++23 mode (same family as the -Wno-c99-extensions entry).
    "-Wno-c++26-extensions",
    # Newer fmt (via BCR spdlog 1.17) touches infinity() in headers, which
    # -ffast-math (finite-math-only, kept for old behavior parity) flags.
    # Our own code avoids inf/nan construction for the same reason
    # (bit_cast, 1e100 sentinels), so this masks nothing real.
    "-Wno-nan-infinity-disabled",
    # The NDK Bazel toolchain explicitly enables -Wc++2a-extensions (the
    # CMake NDK toolchain did not); our JNI helpers legitimately use C++20
    # paren-init of aggregates while targeting C++23.
    "-Wno-c++20-extensions",
    # Newer Clang treats __COUNTER__ in glib/pipewire's headers as a C2y
    # extension under -pedantic in NDEBUG/opt builds (e.g. G_UNLIKELY in
    # gstring.h); old CMake built against older headers/toolchains without it.
    "-Wno-c2y-extensions",
    # Old presets + Gradle build with WIVRN_WERROR=ON.
    "-Werror",
]

# Release parity (old Gradle release builds compiled Release): -DNDEBUG
# disables assert() and third-party NDEBUG-gated checks. Opt-only so debug
# variants (fastbuild/dbg) retain assertions, backtrace abort handling and the
# VVL activation path. Non-opt builds instead suppress -Wunused-result: Bionic's
# ternary-shaped assert macro trips Clang's nodiscard warning in glm headers
# (e.g. assert(index >= 0 && index < m[0].length()) in matrix_access.inl) once
# asserts are live; release keeps the diagnostic active.
DYNACON_VR_RELEASE_COPTS = select({
    "//platforms:opt": ["-DNDEBUG"],
    "//conditions:default": ["-Wno-unused-result"],
})

# Set via --define=android_asan=1 (mirrors WIVRN_ADDRESS_SANITIZER).
DYNACON_VR_ASAN_COPTS = select({
    "//platforms:asan": [
        "-fsanitize=address",
        "-fno-omit-frame-pointer",
    ],
    "//conditions:default": [],
})

# Link half of the ASan story (compile half is DYNACON_VR_ASAN_COPTS). The
# shared ASan runtime .so + wrap.sh are packaged by //client/apk for debuggable
# variants (static libc++ retained; no c++_shared switch).
DYNACON_VR_ASAN_LINKOPTS = select({
    "//platforms:asan": ["-fsanitize=address"],
    "//conditions:default": [],
})
