#pragma once

#include <atomic>
#include <mutex>
#include <thread>

#include "packets.h"
#include "utils/ring_buffer.h"

struct AAudioStreamStruct;
struct AAudioStreamBuilderStruct;

class dcvr_session;

namespace xr {
class instance;
}

namespace dcvr::android {
class audio {
  static int32_t speaker_data_cb(AAudioStreamStruct*, void*, void*, int32_t);
  static int32_t microphone_data_cb(AAudioStreamStruct*, void*, void*, int32_t);

  static void microphone_error_cb(AAudioStreamStruct*, void*, int32_t);
  static void speaker_error_cb(AAudioStreamStruct*, void*, int32_t);

  void recreate_stream(AAudioStreamStruct*);

  // must own the mutex to call the method
  void build_microphone(AAudioStreamBuilderStruct*, int32_t, int32_t);
  void build_speaker(AAudioStreamBuilderStruct*, int32_t, int32_t);

  utils::ring_buffer<dcvr::audio_data, 100> output_buffer;
  std::atomic<size_t> buffer_size_bytes;

  dcvr::audio_data speaker_tmp;
  AAudioStreamStruct* speaker = nullptr;
  std::atomic<bool> speaker_stop_ack = false;
  AAudioStreamStruct* microphone = nullptr;
  std::atomic<bool> microphone_stop_ack = false;
  std::atomic<bool> mic_running = false;

  dcvr_session& session;
  xr::instance& instance;

  std::mutex mutex;
  std::atomic<bool> exiting = false;
  std::thread recreate_thread;

  void exit();

 public:
  audio(const audio&) = delete;
  audio& operator=(const audio&) = delete;
  audio(const dcvr::to_headset::audio_stream_description&, dcvr_session&, xr::instance&);
  ~audio();

  void operator()(dcvr::audio_data&&);

  void set_mic_state(bool running);

  static void get_audio_description(dcvr::from_headset::headset_info_packet& info);
};
}  // namespace dcvr::android
