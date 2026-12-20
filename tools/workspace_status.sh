#!/bin/bash
# Bazel workspace status command (wired in .bazelrc): emits
# GIT_TAG/GIT_DESC/GIT_COMMIT, mirroring old-build/cmake/GitVersion.cmake.
# Environment overrides win (for pinned CI builds); git fallbacks keep it
# from ever failing so stamping can't break the build.
set -euo pipefail

cd "${BUILD_WORKSPACE_DIRECTORY:-.}"

# Commit date for stamped artifacts (Debian changelog). Environment override
# wins so pinned CI builds can force a reproducible date.
deb_date="$(git log -1 --format=%cD 2>/dev/null || echo unknown)"
if [ -n "${GIT_DATE:-}" ]; then
    deb_date="${GIT_DATE}"
fi

if [ -n "${GIT_TAG:-}" ] && { [ -n "${GIT_DESC:-}" ] || [ -n "${GIT_COMMIT:-}" ]; }; then
    echo "error: cannot use GIT_DESC or GIT_COMMIT when using GIT_TAG (mirrors old-build/cmake/GitVersion.cmake)" >&2
    exit 1
fi

if [ -n "${GIT_TAG:-}" ]; then
    echo "STABLE_GIT_TAG true"
    echo "STABLE_GIT_DESC ${GIT_TAG}"
    echo "STABLE_GIT_COMMIT ${GIT_TAG}"
    echo "STABLE_GIT_DATE ${deb_date}"
    exit 0
fi

if [ -n "${GIT_DESC:-}" ] && [ -n "${GIT_COMMIT:-}" ]; then
    echo "STABLE_GIT_TAG false"
    echo "STABLE_GIT_DESC ${GIT_DESC}"
    echo "STABLE_GIT_COMMIT ${GIT_COMMIT}"
    echo "STABLE_GIT_DATE ${deb_date}"
    exit 0
fi

if tag="$(git describe --exact-match --tags 2>/dev/null)"; then
    echo "STABLE_GIT_TAG true"
    echo "STABLE_GIT_DESC ${tag}"
    echo "STABLE_GIT_COMMIT ${tag}"
    echo "STABLE_GIT_DATE ${deb_date}"
else
    desc="$(git describe --tags --always 2>/dev/null || echo unknown)"
    commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    if [ "$desc" = unknown ] || [ "$commit" = unknown ]; then
        echo "warning: git describe/rev-parse failed, stamping version as unknown (old CMake FATAL_ERRORed here)" >&2
    fi
    echo "STABLE_GIT_TAG false"
    echo "STABLE_GIT_DESC ${desc}"
    echo "STABLE_GIT_COMMIT ${commit}"
    echo "STABLE_GIT_DATE ${deb_date}"
fi
