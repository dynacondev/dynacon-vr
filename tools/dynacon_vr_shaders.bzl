"""Vulkan shader pipeline (mirrors old-build/cmake/CompileGLSL.cmake).

Per (shader, stage): glslangValidator -V --target-env <env> -S <stage>
-D<STAGE>_SHADER -> -nopt.spv -> [spirv-opt -O] -> hexdump -> <name>.spv,
assembled into <name>_shaders.cpp (map<string,vector<uint32_t>>) plus a
<name>_shaders.h with the extern declaration.

Naming matches the old CMake function:
  * `lit.vert.glsl` -> map key "lit.vert" (single stage).
  * `reprojection.glsl` (stage-less) -> compiled twice as "reprojection.vert"
    and "reprojection.frag".
  * `layer.comp` / `warp_vert.vert` (server-style, no .glsl suffix) -> map
    key is the stem, e.g. "layer" / "warp_vert".
`.glsl.inc` files are include-only: they ride along as inputs of every compile
(glslang resolves relative includes from the including file) but are never
compiled.
"""

_STAGES = ["vert", "frag", "tesc", "tese", "geom", "comp"]

def _shader_stages(src):
    """Returns (intermediate_name, [(stage, map_key)]) for a shader label/path.

    intermediate_name is used for the .spv/build-script filenames; map_key is
    the key emitted into the generated shaders map (and looked up at runtime).
    """
    base = src.rpartition("/")[2]
    for stage in _STAGES:
        if base.endswith("." + stage + ".glsl"):
            # Client convention: lit.vert.glsl -> files lit.vert.spv, key lit.vert.
            return base[:-(len(stage) + len(".glsl") + 1)], [(stage, base[:-len(".glsl")])]
        if base.endswith("." + stage):
            # Server convention: layer.comp -> files layer.comp.spv, key layer.
            stem = base[:-len("." + stage)]
            return stem, [(stage, stem)]
    if base.endswith(".glsl"):
        # Stage-less file: compile twice, keyed with the synthesized stage.
        stem = base[:-len(".glsl")]
        return stem, [("vert", stem + ".vert"), ("frag", stem + ".frag")]
    fail("dynacon_vr_shaders: cannot determine shader stage from %s" % src)

def dynacon_vr_shaders(name, srcs, incs, target_env = "vulkan1.0", optimize = True, out_name = None, target_compatible_with = []):
    """Builds <out_name>_shaders.cpp/.h (default out_name = name).

    The rule targets are <name>_cpp / <name>_h. Matches the old defaults
    (OPTIMIZE on, DEBUG off). WIVRN_DEBUG_SHADERS (-gVS) and an OPTIMIZE
    off-switch are not wired yet; select() wiring belongs with the feature
    flag pass (noted in //server/BUILD.bazel).

    Args:
      name: rule name; also default output prefix.
      srcs: shader source labels (single-stage or stage-less).
      incs: include-only inputs riding along into every compile.
      target_env: glslang/spirv-opt Vulkan target env.
      optimize: run spirv-opt -O (old OPTIMIZE_SHADERS default ON).
      out_name: optional output prefix override (defaults to name).
      target_compatible_with: optional compatibility constraints forwarded to
        every generated genrule (e.g. Linux-only for //server).
    """
    if out_name == None:
        out_name = name
    spv_hexes = []
    for src in srcs:
        shader_name, stages = _shader_stages(src)
        for stage, key in stages:
            nopt = shader_name + "." + stage + ".spv-nopt"
            native.genrule(
                name = shader_name + "_" + stage + "_nopt",
                srcs = srcs + incs,
                outs = [nopt],
                tools = ["//third_party/glslang:validator_bin"],
                cmd = """
                  $(execpath //third_party/glslang:validator_bin) -V --target-env {env} -S {stage} -D{STAGE}_SHADER $(execpath {src}) -o $@
                """.format(env = target_env, stage = stage, STAGE = stage.upper(), src = src),
                target_compatible_with = target_compatible_with,
            )
            if optimize:
                opt = shader_name + "." + stage + ".spv-opt"
                native.genrule(
                    name = shader_name + "_" + stage + "_opt",
                    srcs = [":" + shader_name + "_" + stage + "_nopt"],
                    outs = [opt],
                    tools = ["//third_party/spirv_tools:opt_bin"],
                    cmd = """
                      $(execpath //third_party/spirv_tools:opt_bin) --target-env={env} -O $(execpath :{nopt_target}) -o $@
                    """.format(env = target_env, nopt_target = shader_name + "_" + stage + "_nopt"),
                    target_compatible_with = target_compatible_with,
                )
                spv_in_label = ":" + shader_name + "_" + stage + "_opt"
            else:
                spv_in_label = ":" + shader_name + "_" + stage + "_nopt"
            spv = shader_name + "." + stage + ".spv"
            native.genrule(
                name = shader_name + "_" + stage + "_hex",
                srcs = [spv_in_label],
                outs = [spv],
                cmd = """/usr/bin/hexdump -ve '/4 "0x%02X, "' $(SRCS) > $@""",
                target_compatible_with = target_compatible_with,
            )
            spv_hexes.append((key, ":" + shader_name + "_" + stage + "_hex"))

    # Assemble <out_name>_shaders.cpp: one map entry per (shader, stage), with
    # the hexdump text inlined (old format used #include "<name>.spv"; cat is
    # equivalent without include-path plumbing).
    cpp_cmd = """
      echo '#include <cstdint>' > $@
      echo '#include <map>' >> $@
      echo '#include <vector>' >> $@
      echo '#include <string>' >> $@
      echo 'extern const std::map<std::string, std::vector<uint32_t>> shaders = {' >> $@
    """
    for entry, dep in spv_hexes:
        cpp_cmd += """
      echo '{{ "{entry}", {{' >> $@
      cat $(execpath {dep}) >> $@
      echo '}}}},' >> $@
    """.format(entry = entry, dep = dep)
    cpp_cmd += """echo '};' >> $@
    """
    native.genrule(
        name = name + "_cpp",
        srcs = [dep for (_, dep) in spv_hexes],
        outs = [out_name + "_shaders.cpp"],
        cmd = cpp_cmd,
        target_compatible_with = target_compatible_with,
    )

    native.genrule(
        name = name + "_h",
        outs = [out_name + "_shaders.h"],
        cmd = """
          echo '#include <cstdint>' > $@
          echo '#include <map>' >> $@
          echo '#include <vector>' >> $@
          echo '#include <string>' >> $@
          echo 'extern const std::map<std::string, std::vector<uint32_t>> shaders;' >> $@
        """,
        target_compatible_with = target_compatible_with,
    )
