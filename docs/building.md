# Building

## Server (PC)

### Compile

From your checkout directory

```bash
cmake -B build-server . -GNinja -DDCVR_BUILD_CLIENT=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-server
```

> **Note (xrizer / .deb packaging):** xrizer is **not** built by Bazel at the
> moment. The `.deb` packaging (`bazel build //packaging:dcvr_deb`) keeps a
> slot for a prebuilt xrizer runtime tarball (`libxrizer.so` + `resources/`),
> which will be produced separately and bundled into `/opt/xrizer` when
> available. See the `--xrizer-tarball` hook in `tools/build_deb.py`.

### Debian package (.deb)

The server, dashboard and dcvrctl are bundled into `dynaconvr.deb` together
with the OpenXR runtime manifest, systemd user unit, firewalld profile and
the desktop entry/icon. Runtime dependencies are auto-generated with
`dpkg-shlibdeps`, which Bazel sources from pinned Ubuntu `.debs`
(`@dpkg_tools`); the perl it needs is mise-pinned
(`aqua:skaji/relocatable-perl`, see `.config/mise.toml`), so no host perl
is required beyond mise itself.

```bash
bazel build //packaging:dcvr_deb
```

The package lands in `bazel-bin/packaging/dynaconvr.deb`.

By default, all encoders are enabled. It is possible to disable them at build time with the following options:

```text
-DDCVR_USE_NVENC=OFF
-DDCVR_USE_VAAPI=OFF
-DDCVR_USE_VULKAN_ENCODE=OFF
-DDCVR_USE_X264=OFF
```

dcvrctl is an optional tool enabled by default and the only part that requires libsystemd/libelogind.
It can be disabled with

```text
-DDCVR_USE_DCVRCTL=OFF
```

For a few dependencies it is possible to select system or embedded versions, check `DCVR_USE_SYSTEM_xxx` in case you are missing dependencies.

## Dashboard

The DCVR dashboard requires Qt6, Kirigami, and the DCVR server.

### Compile Dashboard

From your checkout directory, compile both the server and the dashboard:

```bash
cmake -B build-dashboard . -GNinja -DDCVR_BUILD_CLIENT=OFF -DDCVR_BUILD_SERVER=ON -DDCVR_BUILD_DASHBOARD=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-dashboard
```

See [Server](#server-pc) for the server compile options.

## Client (Headset)

### Build Dependencies

As Arch package names: git pkgconf cmake jdk17-openjdk cli11 ktx-software-bin ([AUR](https://aur.archlinux.org/packages/ktx-software-bin)) — glslang/spirv-opt and the resvg SVG rasterizer are NOT installed from the host: all are hermetic Bazel builds (`bazel run //third_party/glslang:glslang_validator`, `bazel run //third_party/spirv_tools:spirv_opt`; resvg builds as `//third_party/resvg:resvg`)

OpenSSL build dependencies are also needed, as described in the [OpenSSL build prerequisites](https://github.com/openssl/openssl/blob/master/INSTALL.md#prerequisites), in particular perl 5.

#### Android Environment

Download [sdkmanager](https://developer.android.com/tools/sdkmanager) commandline tool and extract it to any directory.
Create your `ANDROID_HOME` directory, for instance `~/Android`.

Review and accept the licenses with

```bash
sdkmanager --sdk_root="${HOME}/Android" --licenses
```

Install the correct cmake version with

```bash
sdkmanager --install "cmake;3.31.5"
```

##### Apk Signing

Your device may refuse to install an unsigned apk, so you must create signing keys before building the client

```text
# Create key, then enter the password and other information that the tool asks for
keytool -genkey -v -keystore ks.keystore -alias default_key -keyalg RSA -keysize 2048 -validity 10000

# Substitute your password that you entered in the command above instead of YOUR_PASSWORD
echo signingKeyPassword="YOUR_PASSWORD" > gradle.properties
```

Once you have generated the keys, the apk will be automatically signed at build time

##### Client Build

From the main directory.

```bash
export ANDROID_HOME=~/Android
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk/

./gradlew assembleRelease
```

Outputs will be in `build/outputs/apk/release/DCVR-release.apk`

##### Install Apk with Adb

Before using adb you must enable usb debugging on your device:

* Quest - <https://developer.oculus.com/documentation/unity/unity-env-device-setup/#headset-setup> (see "Set Up Meta Headset" and "Test an App on Headset" until step 4)

Also add your device in udev rules: <https://wiki.archlinux.org/title/Android_Debug_Bridge#Adding_udev_rules>

Then connect the device via usb to your computer and execute the following commands

```text
# Start adb server
adb start-server

# Check if the device is connected
adb devices

# Install apk
adb install build/outputs/apk/release/DCVR-release.apk

# When you're done, you can stop the adb server
adb kill-server
```
