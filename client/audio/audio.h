#pragma once

#include "dcvr_config.h"

#ifdef __ANDROID__
#include "android/audio.h"
namespace dcvr {
using audio = ::dcvr::android::audio;
}
#elif DCVR_USE_PIPEWIRE
#include "linux/audio.h"
namespace dcvr {
using audio = ::dcvr::linux_audio::audio;
}
#else

#include "client.h"
#include "packets.h"
#include "xr/instance.h"

namespace dcvr {
class audio {
 public:
  audio(const audio&) = delete;
  audio& operator=(const audio&) = delete;
  audio(const dcvr::to_headset::audio_stream_description&, dcvr_session&, xr::instance&) {}
  ~audio() = default;

  void operator()(dcvr::audio_data&&) {}
  void set_mic_state(bool running) {}

  static void get_audio_description(dcvr::from_headset::headset_info_packet& info) {}
};
}  // namespace dcvr

#endif
