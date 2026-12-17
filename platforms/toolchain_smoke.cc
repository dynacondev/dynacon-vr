// Minimal NDK toolchain smoke: exercises the android-29 sysroot include path
// and the android/log system libs with the linkshared shape //client:dynacon_vr
// will use. No project sources, no third-party deps.
#include <android/log.h>
#include <android/native_activity.h>

extern "C" void ANativeActivity_onCreate(
    ANativeActivity* activity, void* saved_state, size_t saved_state_size) {
  (void)activity;
  (void)saved_state;
  (void)saved_state_size;
  __android_log_write(ANDROID_LOG_INFO, "toolchain_smoke", "smoke");
}
