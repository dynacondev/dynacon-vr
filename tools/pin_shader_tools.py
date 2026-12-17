#!/usr/bin/env python3
"""Re-derive the shader-tool pins in MODULE.bazel from glslang's known_good.json.

Usage:
    tools/pin_shader_tools.py [GLSLANG_VERSION] [--dry-run]

With no version argument the script reads the currently pinned glslang version
from MODULE.bazel and regenerates the same pins (useful as a drift check:
a clean `git diff` afterwards means the tree matches upstream's tested set).
With a version (e.g. 16.8.0) it bumps all three coupled pins at once:

    glslang release tarball + SPIRV-Tools + SPIRV-Headers @ known_good commits

Deterministic: the output is hard SHAs committed to MODULE.bazel (plus the
MODULE.bazel.lock refresh via `bazel mod tidy`), never a floating ref. Run it,
review the diff, commit.

Requires network access to github.com / raw.githubusercontent.com.
"""

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
MODULE_BAZEL = WORKSPACE / "MODULE.bazel"

GLSLANG_TARBALL = "https://github.com/KhronosGroup/glslang/archive/refs/tags/{ver}.tar.gz"
KNOWN_GOOD = "https://raw.githubusercontent.com/KhronosGroup/glslang/{ver}/known_good.json"
COMMIT_TARBALL = "https://github.com/KhronosGroup/{repo}/archive/{commit}.tar.gz"


def fetch_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def sha256_of_url(url: str) -> str:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response:
        for chunk in iter(lambda: response.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_glslang_version() -> str:
    text = MODULE_BAZEL.read_text()
    match = re.search(
        r'_glslang\(\s*name = "glslang_src",.*?strip_prefix = "glslang-([^"]+)"',
        text,
        re.DOTALL,
    )
    if not match:
        raise SystemExit("could not find glslang_src pin in MODULE.bazel")
    return match.group(1)


def replace_block_field(text: str, repo_name: str, field: str, value: str) -> str:
    """Replace `field = "..."` inside the `name = "<repo_name>"` stanza."""
    pattern = re.compile(
        r'(name = "%s",.*?(?:%s = )")([^"]*)(")' % (re.escape(repo_name), re.escape(field)),
        re.DOTALL,
    )
    new_text, count = pattern.subn(lambda m: m.group(1) + value + m.group(3), text, count=1)
    if count != 1:
        raise SystemExit(f"expected 1 {field} in {repo_name}, found {count}")
    return new_text


def replace_block_url(text: str, repo_name: str, url: str) -> str:
    pattern = re.compile(
        r'(name = "%s",.*?urls = \[")([^"]*)("\])' % re.escape(repo_name),
        re.DOTALL,
    )
    new_text, count = pattern.subn(lambda m: m.group(1) + url + m.group(3), text, count=1)
    if count != 1:
        raise SystemExit(f"expected 1 urls in {repo_name}, found {count}")
    return new_text


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    dry_run = "--dry-run" in sys.argv[1:]
    version = args[0] if args else current_glslang_version()
    print(f"glslang version: {version}")

    known_good = json.loads(fetch_bytes(KNOWN_GOOD.format(ver=version)))
    commits = {entry["name"]: entry["commit"] for entry in known_good["commits"]}
    tools_commit = commits["spirv-tools"]
    headers_commit = commits["spirv-tools/external/spirv-headers"]
    print(f"SPIRV-Tools commit: {tools_commit}")
    print(f"SPIRV-Headers commit: {headers_commit}")

    print("downloading tarballs for SHA256 (this takes a moment)...")
    glslang_url = GLSLANG_TARBALL.format(ver=version)
    tools_url = COMMIT_TARBALL.format(repo="SPIRV-Tools", commit=tools_commit)
    headers_url = COMMIT_TARBALL.format(repo="SPIRV-Headers", commit=headers_commit)
    pins = {
        "glslang_src": (f"glslang-{version}", glslang_url, sha256_of_url(glslang_url)),
        "spirv_tools_src": (
            f"SPIRV-Tools-{tools_commit}",
            tools_url,
            sha256_of_url(tools_url),
        ),
        "spirv_headers_src": (
            f"SPIRV-Headers-{headers_commit}",
            headers_url,
            sha256_of_url(headers_url),
        ),
    }

    text = MODULE_BAZEL.read_text()
    for repo_name, (strip_prefix, url, sha256) in pins.items():
        text = replace_block_field(text, repo_name, "strip_prefix", strip_prefix)
        text = replace_block_field(text, repo_name, "sha256", sha256)
        text = replace_block_url(text, repo_name, url)
        print(f"  {repo_name}: sha256={sha256[:12]}...")

    if dry_run:
        print("dry-run: MODULE.bazel unchanged")
        return
    MODULE_BAZEL.write_text(text)
    print("MODULE.bazel updated — run `bazel mod tidy` to refresh the lockfile.")


if __name__ == "__main__":
    main()
