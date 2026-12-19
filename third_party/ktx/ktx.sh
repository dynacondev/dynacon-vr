#!/bin/bash
# Wrapper so `bazel run //third_party/ktx:ktx_cli` works on the
# host. Locates the foreign_cc-built binary under the runfiles tree.
set -euo pipefail

BIN="$(find "$0.runfiles" \( -type f -o -type l \) -path "*ktx_tool_build/bin/ktx" 2>/dev/null | head -n 1)"
if [[ -z "${BIN:-}" ]]; then
  echo "ktx not found under $0.runfiles" >&2
  exit 1
fi
exec "$BIN" "$@"
