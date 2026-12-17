"""Vulkan shader pipeline (mirrors old-build/cmake/CompileGLSL.cmake).

Per (shader, stage): glslangValidator -V --target-env <env> -S <stage>
-D<STAGE>_SHADER -> -nopt.spv -> [spirv-opt -O] -> hexdump -> <name>.spv,
assembled into <name>_shaders.cpp (map<string,vector<uint32_t>>) plus a
<name>_shaders.h with the extern declaration.

Single-stage files (`lit.vert.glsl`) compile once; stage-less files
(`reprojection.glsl`) compile twice, as vert and frag — same rule as the old
`if (... MATCHES "\\.(vert|frag|...)") ... else` branch. `.glsl.inc` files
are include-only: they ride along as inputs of every compile (glslang
resolves relative includes from the including file) but are never compiled.
"""

_STAGES = ["vert", "frag", "tesc", "tese", "geom", "comp"]

def _shader_stages(src):
    """Returns (shader_name, [stages]) for a shaders/*.glsl label path."""
    base = src.rpartition("/")[2]
    for stage in _STAGES:
        if base.endswith("." + stage + ".glsl"):
            return base[:-(len(stage) + len(".glsl") + 1)], [stage]
    return base[:-len(".glsl")], ["vert", "frag"]

def dynacon_vr_shaders(name, srcs, incs, target_env = "vulkan1.0", optimize = True):
    """Builds <name>_cpp (<name>_shaders.cpp) and <name>_h (<name>_shaders.h).

    Matches the old defaults (OPTIMIZE on, DEBUG off). WIVRN_DEBUG_SHADERS
    (-gVS) and an OPTIMIZE off-switch are not wired yet; they belong to a
    future debug-variant select, not the basic client build.
    """
    spv_hexes = []
    for src in srcs:
        shader_name, stages = _shader_stages(src)
        for stage in stages:
            nopt = shader_name + "." + stage + ".spv-nopt"
            native.genrule(
                name = shader_name + "_" + stage + "_nopt",
                srcs = srcs + incs,
                outs = [nopt],
                tools = ["//third_party/glslang:validator_bin"],
                cmd = """
                  $(location //third_party/glslang:validator_bin) -V --target-env {env} -S {stage} -D{STAGE}_SHADER $(location {src}) -o $@
                """.format(env = target_env, stage = stage, STAGE = stage.upper(), src = src),
            )
            if optimize:
                opt = shader_name + "." + stage + ".spv-opt"
                native.genrule(
                    name = shader_name + "_" + stage + "_opt",
                    srcs = [":" + shader_name + "_" + stage + "_nopt"],
                    outs = [opt],
                    tools = ["//third_party/spirv_tools:opt_bin"],
                    cmd = """
                      $(location //third_party/spirv_tools:opt_bin) --target-env={env} -O $(location :{nopt_target}) -o $@
                    """.format(env = target_env, nopt_target = shader_name + "_" + stage + "_nopt"),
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
            )
            spv_hexes.append((shader_name + "." + stage, ":" + shader_name + "_" + stage + "_hex"))

    # Assemble <name>_shaders.cpp: one map entry per (shader, stage), with the
    # hexdump text inlined (old format used #include "<name>.spv"; cat is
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
      cat $(location {dep}) >> $@
      echo '}}}},' >> $@
    """.format(entry = entry, dep = dep)
    cpp_cmd += """echo '};' >> $@
    """
    native.genrule(
        name = name + "_cpp",
        srcs = [dep for (_, dep) in spv_hexes],
        outs = [name + "_shaders.cpp"],
        cmd = cpp_cmd,
    )

    native.genrule(
        name = name + "_h",
        outs = [name + "_shaders.h"],
        cmd = """
          echo '#include <cstdint>' > $@
          echo '#include <map>' >> $@
          echo '#include <vector>' >> $@
          echo '#include <string>' >> $@
          echo 'extern const std::map<std::string, std::vector<uint32_t>> shaders;' >> $@
        """,
    )
