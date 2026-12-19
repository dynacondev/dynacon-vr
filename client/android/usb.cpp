#include <spdlog/spdlog.h>

#include <atomic>

#include "application.h"
#include "jni.h"

std::atomic_bool link_properties_changed = false;

extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onAvailable(JNIEnv* env, jobject instance, jobject network) {
  spdlog::info("NetworkInfoCallback_onAvailable");
}
extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onBlockedStatusChanged(JNIEnv* env, jobject instance, jobject network, jboolean blocked) {
  spdlog::info("NetworkInfoCallback_onBlockedStatusChanged");
}
extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onCapabilitiesChanged(JNIEnv* env, jobject instance, jobject network, jobject caps) {
  spdlog::info("NetworkInfoCallback_onCapabitilitiesChanged");
}
extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onLinkPropertiesChanged(JNIEnv* env, jobject instance, jobject network, jobject jprops) {
  link_properties_changed = true;
}
extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onLosing(JNIEnv* env, jobject instance, jobject network, jint ms) {
  spdlog::info("NetworkInfoCallback_onLosing");
}
extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onLost(JNIEnv* env, jobject instance, jobject network) {
  spdlog::info("NetworkInfoCallback_onLost");
  link_properties_changed = true;
}
extern "C" void Java_tech_dynacon_vr_NetworkInfoCallback_onUnavailable(JNIEnv* env, jobject instance) {
  spdlog::info("NetworkInfoCallback_onUnavailable");
  application::get_config().usb_network = false;
}

bool usb_link_properties_changed() {
  return link_properties_changed.exchange(false);
}
