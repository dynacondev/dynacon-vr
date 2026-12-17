package(default_visibility = ["//visibility:public"])

# WebXR controller profiles (2 used by the client; see //client/assets).
# profile.json files drive the filegroup below; per-profile .glb model files
# ride in the same filegroup because Bazel only lets cross-repo references
# address declared files (the 2-file test counts profile.json entries).
filegroup(
    name = "profiles",
    srcs = [
        "dist/profiles/generic-trigger-squeeze/profile.json",
        "dist/profiles/meta-quest-touch-plus/profile.json",
        "dist/profiles/generic-trigger-squeeze/left.glb",
        "dist/profiles/generic-trigger-squeeze/none.glb",
        "dist/profiles/generic-trigger-squeeze/right.glb",
        "dist/profiles/meta-quest-touch-plus/left.glb",
        "dist/profiles/meta-quest-touch-plus/right.glb",
    ],
    visibility = ["//visibility:public"],
)
