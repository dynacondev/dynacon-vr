#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <thread>

#include "packets.h"
#include "utils/ring_buffer.h"

struct pw_main_loop;
struct pw_stream;
struct pw_stream_events;
struct pw_thread_loop;

class dcvr_session;

namespace xr {
class instance;
}

namespace dcvr::linux_audio {
struct pipewire_deleter {
  void operator()(pw_main_loop* loop) const noexcept;
  void operator()(pw_thread_loop* loop) const noexcept;
  void operator()(pw_stream* stream) const noexcept;
};

template <typename T>
using pipewire_ptr = std::unique_ptr<T, pipewire_deleter>;

class audio {
  static void speaker_process(void* userdata);
  static void microphone_process(void* userdata);

  static const pw_stream_events speaker_events;
  static const pw_stream_events microphone_events;

  void build_speaker(const to_headset::audio_stream_description::device& device);
  void build_microphone(const to_headset::audio_stream_description::device& device);
  void microphone_sender();
  void shutdown_pipewire();

  to_headset::audio_stream_description desc;
  dcvr_session& session;
  xr::instance& instance;

  pipewire_ptr<pw_thread_loop> loop;
  pipewire_ptr<pw_stream> speaker;
  pipewire_ptr<pw_stream> microphone;

  utils::ring_buffer<dcvr::audio_data, 100> speaker_samples;
  std::atomic<size_t> speaker_buffer_size_bytes = 0;
  dcvr::audio_data speaker_current;

  utils::ring_buffer<dcvr::audio_data, 100> microphone_samples;
  std::atomic<size_t> microphone_buffer_size_bytes = 0;
  std::mutex microphone_mutex;
  std::condition_variable microphone_cv;
  std::atomic<bool> exiting = false;
  std::atomic<bool> mic_running = false;
  std::thread microphone_thread;

 public:
  audio(const audio&) = delete;
  audio& operator=(const audio&) = delete;
  audio(const dcvr::to_headset::audio_stream_description&, dcvr_session&, xr::instance&);
  ~audio();

  void operator()(dcvr::audio_data&&);
  void set_mic_state(bool running);

  static void get_audio_description(dcvr::from_headset::headset_info_packet& info);
};
}  // namespace dcvr::linux_audio
