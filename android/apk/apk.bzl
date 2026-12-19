"""Android APK packaging helpers (rules_android wrappers).

The manifest and resource values that used to come from Gradle properties are
generated here: `android_manifest` fills the manifest template placeholders,
`android_strings` emits res/values/strings.xml from the app_name build setting,
and `apk_output` selects the signed or unsigned APK produced by rules_android.
"""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@rules_android//providers:providers.bzl", "ApkInfo")

def _xml_escape_attr(value):
    """Escapes a value for an XML attribute quoted with double quotes."""
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;").replace("'", "&apos;")

def _android_manifest_impl(ctx):
    suffix = ctx.attr._suffix[BuildSettingInfo].value
    application_id = ctx.attr.application_id_base + suffix
    out = ctx.actions.declare_file(ctx.label.name + "/AndroidManifest.xml")
    ctx.actions.expand_template(
        template = ctx.file.template,
        output = out,
        substitutions = {
            "${ApplicationId}": _xml_escape_attr(application_id),
            "${VersionCode}": _xml_escape_attr(ctx.attr.version_code),
            "${VersionName}": _xml_escape_attr(ctx.attr.version_name),
            "${Debuggable}": "true" if ctx.attr.debuggable else "false",
            "${ComOculusSupportedDevices}": _xml_escape_attr(ctx.attr.oculus_supported_devices),
        },
    )
    return [DefaultInfo(files = depset([out]))]

android_manifest = rule(
    implementation = _android_manifest_impl,
    attrs = {
        "template": attr.label(
            allow_single_file = [".xml"],
            mandatory = True,
            doc = "android/AndroidManifest.xml template with ${...} placeholders.",
        ),
        "application_id_base": attr.string(
            default = "tech.dynacon.vr",
            doc = "Base application id; the suffix build setting is appended.",
        ),
        "version_name": attr.string(
            default = "1.0",
            doc = "Placeholder versionName (version derivation is deferred).",
        ),
        "version_code": attr.string(
            default = "1",
            doc = "Placeholder versionCode (version derivation is deferred).",
        ),
        "debuggable": attr.bool(
            default = False,
            doc = "Sets android:debuggable in the generated manifest.",
        ),
        "oculus_supported_devices": attr.string(
            default = "all",
            doc = "Fills the com.oculus.supportedDevices placeholder.",
        ),
        "_suffix": attr.label(
            default = "//android/apk:suffix",
            providers = [BuildSettingInfo],
        ),
    },
)

def _android_string_escape(value):
    """Escapes text for an Android <string> resource.

    XML-escape &/</> (text content; quotes are not XML-special here), then
    apply Android's aapt2 string syntax: backslash and quote characters are
    escaped with a backslash (an unescaped apostrophe is rejected by aapt2).
    """
    escaped = value.replace("\\", "\\\\")
    escaped = escaped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    escaped = escaped.replace("'", "\\'").replace("\"", "\\\"")
    return escaped

def _android_strings_impl(ctx):
    app_name = ctx.attr._app_name[BuildSettingInfo].value
    out = ctx.actions.declare_file("res/values/strings.xml")
    ctx.actions.write(
        output = out,
        content = """<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name">{}</string>
</resources>
""".format(_android_string_escape(app_name)),
    )
    return [DefaultInfo(files = depset([out]))]

android_strings = rule(
    implementation = _android_strings_impl,
    attrs = {
        "_app_name": attr.label(
            default = "//android/apk:app_name",
            providers = [BuildSettingInfo],
        ),
    },
)

def _apk_output_impl(ctx):
    if ctx.attr.require_opt and ctx.var["COMPILATION_MODE"] != "opt":
        fail("target %s requires opt compilation mode; build with --config=android_release (sets --compilation_mode=opt and the Android platform)" % ctx.label)
    if ctx.attr.forbid_asan:
        fail("target %s cannot be combined with --define=android_asan=1: Android only runs wrap.sh/LD_PRELOAD for debuggable APKs; use a debug variant (e.g. //android/apk:dynaconvr-debug)" % ctx.label)
    info = ctx.attr.binary[ApkInfo]
    src = info.signed_apk if ctx.attr._sign[BuildSettingInfo].value else info.unsigned_apk
    out = ctx.actions.declare_file(ctx.attr.out_name)
    ctx.actions.run_shell(
        inputs = [src],
        outputs = [out],
        command = 'cp "$1" "$2"',
        arguments = [src.path, out.path],
    )
    return [DefaultInfo(files = depset([out]))]

apk_output = rule(
    implementation = _apk_output_impl,
    attrs = {
        "binary": attr.label(
            mandatory = True,
            providers = [ApkInfo],
            doc = "android_binary whose signed/unsigned output is exposed.",
        ),
        "out_name": attr.string(
            mandatory = True,
            doc = "Final APK filename (e.g. dynaconvr-release.apk).",
        ),
        "require_opt": attr.bool(
            default = False,
            doc = "Fail unless COMPILATION_MODE is opt (release APKs must not be debuggable).",
        ),
        "forbid_asan": attr.bool(
            default = False,
            doc = "Fail when combined with --define=android_asan=1 (non-debuggable APKs cannot run wrap.sh).",
        ),
        "_sign": attr.label(
            default = "//android/apk:sign",
            providers = [BuildSettingInfo],
        ),
    },
)

def _stage_apk_assets_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    pairs = []

    generated_prefix = ctx.bin_dir.path + "/android/assets/"
    static_prefix = "assets/"
    for f in ctx.files.assets:
        if f.path.startswith(generated_prefix):
            rel = f.path[len(generated_prefix):]
        elif f.path.startswith(static_prefix):
            rel = f.path[len(static_prefix):]
        else:
            fail("unexpected asset path %s" % f.path)
        pairs.append(f.path)
        pairs.append(rel)

    ctx.actions.run_shell(
        inputs = ctx.files.assets,
        outputs = [out],
        arguments = [out.path] + pairs,
        command = """
set -euo pipefail
out="$1"
shift
mkdir -p "$out"
while [ "$#" -gt 0 ]; do
  src="$1"
  rel="$2"
  shift 2
  mkdir -p "$out/$(dirname "$rel")"
  cp -fL "$src" "$out/$rel"
done
""",
    )
    return [DefaultInfo(files = depset([out]))]

stage_apk_assets = rule(
    implementation = _stage_apk_assets_impl,
    attrs = {
        "assets": attr.label_list(
            mandatory = True,
            allow_files = True,
            doc = "Merged asset filegroup (//android/assets:assets); packaged relative to client/assets (generated) or assets (static).",
        ),
    },
)

