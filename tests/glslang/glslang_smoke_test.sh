#!/bin/bash
# Smoke test for the hermetic glslangValidator (16.7.0, foreign_cc from source).
# Checks --version and compiles a minimal vertex shader the same way
# old-build/cmake/CompileGLSL.cmake does (-V --target-env vulkan1.0 -S vert).
set -euo pipefail

RUNFILES="${RUNFILES_DIR:-$0.runfiles}"
BIN="$(find "$RUNFILES" \( -type f -o -type l \) -path "*glslang_build/bin/glslangValidator" 2>/dev/null | head -n 1 || true)"
[ -n "${BIN:-}" ] || { echo "glslangValidator not found in runfiles" >&2; exit 1; }

# No `producer | grep -q` pipe (SIGPIPE race under `pipefail`: grep exits on
# first match while the producer is still writing). Capture, then match.
version=$("$BIN" --version)
case "$version" in
  *"16.7.0"*) ;;
  *) echo "unexpected version: $version" >&2; exit 1 ;;
esac

WORK="${TEST_TMPDIR:-/tmp}/glslang_smoke"
mkdir -p "$WORK"
cat > "$WORK/t.vert" <<'EOF'
#version 450
layout(location=0) in vec3 p;
void main(){gl_Position=vec4(p,1);}
EOF
"$BIN" -V --target-env vulkan1.0 -S vert -DVERTEX_SHADER "$WORK/t.vert" -o "$WORK/t.spv"
[ -s "$WORK/t.spv" ] || { echo "empty .spv output" >&2; exit 1; }
echo "glslang smoke OK: $(ls -l "$WORK/t.spv" | awk '{print $5}') bytes"
