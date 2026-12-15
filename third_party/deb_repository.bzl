"""Fetch Ubuntu .debs (pinned URL + SHA256) and extract them into one repo.

For the rare link dep with no conda-forge package and no BCR module
Fully deterministic: every byte hashed, extraction is plain `ar` + `tar` with no network besides the pinned downloads

Usage:
    deb_repository(
        name = "libnotify",
        urls = [...],
        sha256 = [...],  # parallel to urls; every entry verified
        build_file = "//third_party:libnotify.BUILD",
    )
"""

def _deb_repository_impl(ctx):
    if len(ctx.attr.urls) != len(ctx.attr.sha256):
        fail("deb_repository: urls and sha256 must pair up, got %d vs %d" %
             (len(ctx.attr.urls), len(ctx.attr.sha256)))
    ar = ctx.which("ar")
    if ar == None:
        fail("deb_repository: need `ar` on PATH to extract .debs")
    tar = ctx.which("tar")
    if tar == None:
        fail("deb_repository: need `tar` on PATH to extract .debs")
    root = str(ctx.path("."))
    for i, (url, sha) in enumerate(zip(ctx.attr.urls, ctx.attr.sha256)):
        # Download to a fixed name and reference everything by plain strings: repository_ctx.execute only accepts string arguments.
        filename = "package-%d.deb" % i
        ctx.download(url = url, output = filename, sha256 = sha)

        # `ar x` unpacks debian-binary/control.tar.*/data.tar.* into the repo root; the data tarball carries the ./usr/... tree shared by all debs.
        result = ctx.execute([ar, "x", filename], working_directory = root)
        if result.return_code != 0:
            fail("deb_repository: `ar x %s` failed: %s" % (url, result.stderr))
        result = ctx.execute(
            ["sh", "-c", "tar -xf data.tar.* && rm -f debian-binary control.tar.* data.tar.*"],
            working_directory = root,
        )
        if result.return_code != 0:
            fail("deb_repository: data.tar extract failed for %s: %s" % (url, result.stderr))
    ctx.symlink(ctx.attr.build_file, "BUILD.bazel")

deb_repository = repository_rule(
    implementation = _deb_repository_impl,
    attrs = {
        "urls": attr.string_list(
            doc = "`.deb` download URLs, extracted in order over one tree.",
            mandatory = True,
        ),
        "sha256": attr.string_list(
            doc = "SHA-256 per URL, in the same order. Every byte verified.",
            mandatory = True,
        ),
        "build_file": attr.label(
            doc = "Overlay BUILD installed as the repo root (same role as http_archive's build_file).",
            mandatory = True,
        ),
    },
)
