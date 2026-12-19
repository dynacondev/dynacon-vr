"""Stamped version.cpp generation (mirrors old-build/cmake/GitVersion.cmake).

Reads STABLE_GIT_TAG/DESC/COMMIT from the workspace status files
(//tools:workspace_status.sh, wired in .bazelrc) via ctx.info_file and
substitutes them into version.cpp.in. When stamping is disabled the
deterministic fallbacks (unknown/false) are used so the build never breaks.
"""

def _git_version_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".cpp")
    info_file = ctx.info_file
    if info_file == None:
        ctx.actions.run_shell(
            inputs = [ctx.file.src],
            outputs = [out],
            command = """
              sed -e "s/@GIT_DESC@/unknown/" \\
                -e "s/@GIT_COMMIT@/unknown/" \\
                -e "s/@GIT_TAG@/false/" \\
                {src} > {out}
            """.format(
                src = ctx.file.src.path,
                out = out.path,
            ),
        )
    else:
        ctx.actions.run_shell(
            inputs = [ctx.file.src, info_file],
            outputs = [out],
            command = """
              DESC=$(grep '^STABLE_GIT_DESC ' {info} | cut -d ' ' -f 2-); \\
              COMMIT=$(grep '^STABLE_GIT_COMMIT ' {info} | cut -d ' ' -f 2-); \\
              TAG=$(grep '^STABLE_GIT_TAG ' {info} | cut -d ' ' -f 2-); \\
              if [ -z "$DESC" ]; then DESC=unknown; fi; \\
              if [ -z "$COMMIT" ]; then COMMIT=unknown; fi; \\
              if [ -z "$TAG" ]; then TAG=false; fi; \\
              DESCE=$(printf '%s' "$DESC" | sed -e 's/[\\\\&|]/\\\\&/g'); \\
              COMMITE=$(printf '%s' "$COMMIT" | sed -e 's/[\\\\&|]/\\\\&/g'); \\
              sed -e "s|@GIT_DESC@|$DESCE|" \\
                -e "s|@GIT_COMMIT@|$COMMITE|" \\
                -e "s|@GIT_TAG@|$TAG|" \\
                {src} > {out}
            """.format(
                info = info_file.path,
                src = ctx.file.src.path,
                out = out.path,
            ),
        )
    return [DefaultInfo(files = depset([out]))]

git_version = rule(
    implementation = _git_version_impl,
    attrs = {
        "src": attr.label(
            allow_single_file = True,
            mandatory = True,
            doc = "version.cpp.in template with @GIT_DESC@/@GIT_COMMIT@/@GIT_TAG@ placeholders.",
        ),
    },
)
