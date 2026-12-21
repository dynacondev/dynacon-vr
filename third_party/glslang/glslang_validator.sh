#!/bin/bash
# Wrapper so `bazel run //third_party/glslang:glslang_validator` works on the
# host. Locates the foreign_cc-built binary under the runfiles tree.
set -euo pipefail

BIN="$(find "$0.runfiles" \( -type f -o -type l \) -path "*glslang_build/bin/glslangValidator" 2>/dev/null | head -n 1)"
if [[ -z "${BIN:-}" ]]; then
  echo "glslangValidator not found under $0.runfiles" >&2
  exit 1
fi
exec "$BIN" "$@"
