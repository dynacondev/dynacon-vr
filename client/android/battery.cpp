#include "battery.h"

#include <spdlog/spdlog.h>

#include <mutex>

#include "android/jnipp.h"

namespace {
std::mutex last_status_lock;
battery_status last_status;
}  // namespace

battery_status get_battery_status() {
  std::unique_lock _{last_status_lock};
  return last_status;
}

extern "C" void Java_tech_dynacon_vr_BroadcastReceiver_onReceive(JNIEnv* env, jobject instance, jobject ctxt_obj, jobject intent_obj) {
  jni::jni_thread::setup_thread(env);
  jni::object<"android/content/Intent"> intent{intent_obj};

  jni::string level_jstr{"level"};
  jni::string scale_jstr{"scale"};
  jni::string plugged_jstr{"plugged"};
  jni::Int default_jint{-1};

  jmethodID get_int_extra = jni::klass("android/content/Intent").method<jni::Int>("getIntExtra", level_jstr, default_jint);

  auto level_jint = intent.call<jni::Int>(get_int_extra, level_jstr, default_jint);
  auto scale_jint = intent.call<jni::Int>(get_int_extra, scale_jstr, default_jint);
  auto plugged_jint = intent.call<jni::Int>(get_int_extra, plugged_jstr, default_jint);

  {
    std::unique_lock _{last_status_lock};
    if (level_jint && level_jint.value >= 0 && scale_jint && scale_jint.value >= 0)
      last_status.charge = (float)(level_jint.value) / (float)(scale_jint.value);
    else
      last_status.charge = std::nullopt;

    last_status.charging = plugged_jint && plugged_jint.value > 0;
  }

  if (level_jint and scale_jint and plugged_jint)
    spdlog::debug("Received ACTION_BATTERY_CHANGED: level {}%, plugged {}", *last_status.charge * 100, last_status.charging);
}
