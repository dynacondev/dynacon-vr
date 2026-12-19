#!/bin/bash
# Wrapper so `bazel run //third_party/spirv_tools:spirv_opt` works on the
# host. Locates the foreign_cc-built binary under the runfiles tree.
set -euo pipefail

BIN="$(find "$0.runfiles" \( -type f -o -type l \) -path "*spirv_opt_build/bin/spirv-opt" 2>/dev/null | head -n 1)"
if [[ -z "${BIN:-}" ]]; then
  echo "spirv-opt not found under $0.runfiles" >&2
  exit 1
fi
exec "$BIN" "$@"
