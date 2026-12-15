#!/bin/bash
# Wrapper so `bazel run //third_party/glslang:glslang` works on the host.
set -euo pipefail

BIN="$(find "$0.runfiles" \( -type f -o -type l \) -path "*glslang_build/bin/glslang" 2>/dev/null | grep -v glslangValidator | head -n 1)"
if [[ -z "${BIN:-}" ]]; then
  echo "glslang not found under $0.runfiles" >&2
  exit 1
fi
exec "$BIN" "$@"
