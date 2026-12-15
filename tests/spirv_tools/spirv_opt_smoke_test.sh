#!/bin/bash
# Smoke test for hermetic spirv-opt (SPIRV-Tools @ glslang 16.7.0's
# known_good.json commit, foreign_cc from source). End-to-end of the shader
# pipeline's first two stages (old-build/cmake/CompileGLSL.cmake): hermetic
# glslangValidator compiles a minimal shader to -nopt.spv, hermetic spirv-opt
# optimizes it. Proves the validator<->optimizer interop the pipeline relies on.
set -euo pipefail

RUNFILES="${RUNFILES_DIR:-$0.runfiles}"
VALIDATOR="$(find "$RUNFILES" \( -type f -o -type l \) -path "*glslang_build/bin/glslangValidator" 2>/dev/null | head -n 1 || true)"
[ -n "${VALIDATOR:-}" ] || { echo "glslangValidator not found in runfiles" >&2; exit 1; }
OPT="$(find "$RUNFILES" \( -type f -o -type l \) -path "*spirv_opt_build/bin/spirv-opt" 2>/dev/null | head -n 1 || true)"
[ -n "${OPT:-}" ] || { echo "spirv-opt not found in runfiles" >&2; exit 1; }

# No `producer | grep -q` pipe (SIGPIPE race under `pipefail`: grep exits on
# first match while the producer is still writing). Capture, then match.
version=$("$OPT" --version 2>&1)
case "$version" in
  *"SPIRV-Tools"*) ;;
  *) echo "unexpected version: $version" >&2; exit 1 ;;
esac

WORK="${TEST_TMPDIR:-/tmp}/spirv_opt_smoke"
mkdir -p "$WORK"
cat > "$WORK/t.vert" <<'EOF'
#version 450
layout(location=0) in vec3 p;
void main(){gl_Position=vec4(p,1);}
EOF
"$VALIDATOR" -V --target-env vulkan1.0 -S vert -DVERTEX_SHADER "$WORK/t.vert" -o "$WORK/t.spv"
[ -s "$WORK/t.spv" ] || { echo "empty .spv output" >&2; exit 1; }
"$OPT" -O "$WORK/t.spv" -o "$WORK/t.opt.spv"
[ -s "$WORK/t.opt.spv" ] || { echo "empty optimized output" >&2; exit 1; }
echo "spirv-opt smoke OK: $(ls -l "$WORK/t.spv" | awk '{print $5}') -> $(ls -l "$WORK/t.opt.spv" | awk '{print $5}') bytes"
