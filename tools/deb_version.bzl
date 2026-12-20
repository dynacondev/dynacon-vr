"""Debian package version/date generation from the workspace status.

Reads STABLE_GIT_TAG/STABLE_GIT_DESC/STABLE_GIT_DATE (emitted by
//tools:workspace_status.sh, wired in .bazelrc) and writes a two-line file:
the Debian package version and the changelog date. With stamping disabled the
deterministic fallbacks keep the build green.

Version policy (mirrors tools/gen_debian_changelog.py --nightly):
  * an exact tag  -> the tag with any leading `v` stripped
  * anything else -> `0-<git describe>` so nightlies sort below releases
"""

def _deb_version_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    info_file = ctx.info_file
    if info_file == None:
        ctx.actions.write(
            out,
            "0.1.0\nThu, 01 Jan 1970 00:00:00 +0000\n",
        )
    else:
        ctx.actions.run_shell(
            inputs = [info_file],
            outputs = [out],
            command = """
              TAG=$(grep '^STABLE_GIT_TAG ' {info} | cut -d ' ' -f 2-)
              DESC=$(grep '^STABLE_GIT_DESC ' {info} | cut -d ' ' -f 2-)
              DATE=$(grep '^STABLE_GIT_DATE ' {info} | cut -d ' ' -f 2-)
              if [ -z "$DESC" ]; then DESC=unknown; fi
              if [ -z "$DATE" ]; then DATE='Thu, 01 Jan 1970 00:00:00 +0000'; fi
              if [ "$TAG" = true ]; then
                VERSION=${{DESC#v}}
              else
                case "$DESC" in
                  v*) VERSION=${{DESC#v}} ;;
                  *)  VERSION="0-$DESC" ;;
                esac
              fi
              printf '%s\\n%s\\n' "$VERSION" "$DATE" > {out}
            """.format(
                info = info_file.path,
                out = out.path,
            ),
        )
    return [DefaultInfo(files = depset([out]))]

deb_version = rule(
    implementation = _deb_version_impl,
)
