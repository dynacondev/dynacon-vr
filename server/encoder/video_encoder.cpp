/*
 * WiVRn VR streaming
 * Copyright (C) 2022  Guillaume Meunier <guillaume.meunier@centraliens.net>
 * Copyright (C) 2022  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

// Include first because of incompatibility between Eigen and X includes
#include "video_encoder.h"

#include <string>

#include "driver/wivrn_session.h"
#include "encoder_settings.h"
#include "os/os_time.h"
#include "util/u_logging.h"
#include "utils/wivrn_trace.h"
#include "wivrn_config.h"

#if WIVRN_USE_NVENC
#include "video_encoder_nvenc.h"
#endif
#if WIVRN_USE_VAAPI
#include "ffmpeg/video_encoder_va.h"
#endif
#if WIVRN_USE_X264
#include "video_encoder_x264.h"
#endif
#if WIVRN_USE_VULKAN_ENCODE
#include "video_encoder_vulkan_h264.h"
#include "video_encoder_vulkan_h265.h"
#endif
#include "video_encoder_raw.h"

namespace wivrn {

video_encoder::sender::sender() : thread([this](std::stop_token t) {
                                    while (not t.stop_requested()) {
                                      data* d = nullptr;
                                      {
                                        std::unique_lock lock(mutex);
                                        if (pending.empty())
                                          cv.wait_for(lock, std::chrono::milliseconds(100));
                                        else
                                          d = &pending.front();
                                      }
                                      if (d and not d->span.empty()) {
                                        d->encoder->SendData(d->span, true, d->prefer_control);
                                        std::unique_lock lock(mutex);
                                        pending.pop_front();
                                        cv.notify_all();
                                      }
                                    }
                                    std::unique_lock lock(mutex);
                                    pending.clear();
                                    cv.notify_all();
                                  }) {
}

void video_encoder::sender::push(data&& d) {
  std::unique_lock lock(mutex);
  if (d.span.empty())
    sender_empty_spans.fetch_add(1, std::memory_order_relaxed);
  pending.push_back(std::move(d));
  uint64_t depth = pending.size();
  uint64_t prev = sender_max_depth.load(std::memory_order_relaxed);
  while (depth > prev and not sender_max_depth.compare_exchange_weak(prev, depth, std::memory_order_relaxed)) {
  }
  cv.notify_all();
}

void video_encoder::sender::wait_idle(video_encoder* encoder) {
  std::unique_lock lock(mutex);
  while (std::ranges::any_of(pending, [=](auto& data) { return data.encoder == encoder; }))
    cv.wait_for(lock, std::chrono::milliseconds(100));
}

std::shared_ptr<video_encoder::sender> video_encoder::sender::get() {
  static std::weak_ptr<video_encoder::sender> instance;
  static std::mutex m;
  std::unique_lock lock(m);
  auto s = instance.lock();
  if (s)
    return s;
  s.reset(new video_encoder::sender());
  instance = s;
  return s;
}

std::unique_ptr<video_encoder> video_encoder::create(
    wivrn::vk_bundle& wivrn_vk,
    const encoder_settings& settings,
    uint8_t stream_idx) {
  using namespace std::string_literals;
  std::unique_ptr<video_encoder> res;
  if (settings.encoder_name == encoder_vulkan) {
#if WIVRN_USE_VULKAN_ENCODE
    switch (settings.codec) {
      case video_codec::h264:
        res = video_encoder_vulkan_h264::create(wivrn_vk, settings, stream_idx);
        break;
      case video_codec::h265:
        res = video_encoder_vulkan_h265::create(wivrn_vk, settings, stream_idx);
        break;
      case video_codec::av1:
        throw std::runtime_error("av1 not supported for vulkan video encode");
      case video_codec::raw:
        throw std::runtime_error("raw codec only supported on raw encoder");
    }
#else
    throw std::runtime_error("Vulkan video encode not enabled");
#endif
  }
  if (settings.encoder_name == encoder_x264) {
#if WIVRN_USE_X264
    res = std::make_unique<video_encoder_x264>(wivrn_vk, settings, stream_idx);
#else
    throw std::runtime_error("x264 encoder not enabled");
#endif
  }
  if (settings.encoder_name == encoder_nvenc) {
#if WIVRN_USE_NVENC
    res = std::make_unique<video_encoder_nvenc>(wivrn_vk, settings, stream_idx);
#else
    throw std::runtime_error("nvenc support not enabled");
#endif
  }
  if (settings.encoder_name == encoder_vaapi) {
#if WIVRN_USE_VAAPI
    res = std::make_unique<video_encoder_va>(wivrn_vk, settings, stream_idx);
#else
    throw std::runtime_error("vaapi support not enabled");
#endif
  }

  if (settings.encoder_name == encoder_raw) {
    res = std::make_unique<video_encoder_raw>(wivrn_vk, settings, stream_idx);
  }

  if (not res)
    throw std::runtime_error("Failed to create encoder " + settings.encoder_name);

  auto wivrn_dump_video = std::getenv("WIVRN_DUMP_VIDEO");
  if (wivrn_dump_video) {
    std::string file(wivrn_dump_video);
    file += "-" + std::to_string(stream_idx);
    switch (settings.codec) {
      case h264:
        file += ".h264";
        break;
      case h265:
        file += ".h265";
        break;
      case av1:
        file += ".av1";
        break;
      case raw:
        file += ".yuv";
        break;
    }
    res->video_dump.open(file);
  }
  return res;
}

video_encoder::video_encoder(vk_bundle& vk,
                             uint8_t stream_idx,
                             uint32_t target_queue,
                             const encoder_settings& settings,
                             std::unique_ptr<idr_handler> idr,
                             bool async_send) : stream_idx(stream_idx),
                                                target_queue(target_queue),
                                                need_transfer(not vk.optimal_transfer(vk.queue.family_index, target_queue)),
                                                bitrate_multiplier(settings.bitrate_multiplier),
                                                shared_sender(async_send ? sender::get() : nullptr),
                                                idr(std::move(idr)),
                                                extent{
                                                    .width = settings.width,
                                                    .height = settings.height,
                                                } {
  assert(this->idr);
}

video_encoder::~video_encoder() {
  if (shared_sender)
    shared_sender->wait_idle(this);
}

void video_encoder::on_feedback(const from_headset::feedback& feedback) {
  assert(feedback.stream_index == stream_idx);
  idr->on_feedback(feedback);
}

void video_encoder::reset() {
  idr->reset();
}

void video_encoder::set_bitrate(uint32_t bitrate_bps) {
  pending_bitrate = bitrate_bps * bitrate_multiplier;
}

void video_encoder::set_framerate(float framerate) {
  pending_framerate = framerate;
}

video_encoder::present_outcome video_encoder::present_image(vk::Image y_cbcr, vk::SemaphoreSubmitInfo info, uint64_t frame_index) {
  wivrn::trace::scope trace_present(wivrn::trace::cpu_track::encoder, stream_idx, frame_index, "present_image");
  present_slot = (present_slot + 1) % num_slots;
  // Non-blocking: if the worker hasn't consumed this slot, skip the
  // frame (routine backpressure under load, never a park). The poll
  // precedes should_skip: that call mutates IDR state, and a skip
  // decided after it would poison the state machine.
  if (state[present_slot].load(std::memory_order_acquire) != idle) {
    state[present_slot].store(skip, std::memory_order_release);
    return present_outcome::skipped_busy;
  }
  if (idr->should_skip(frame_index, stream_idx)) {
    state[present_slot] = skip;
    return present_outcome::skipped_idr;
  }
  state[present_slot] = busy;
  if (not try_present_image(y_cbcr, info, present_slot, frame_index)) {
    state[present_slot] = skip;
    return present_outcome::skipped_busy;
  }
  return present_outcome::presented;
}

void video_encoder::encode(wivrn_session& cnx,
                           const to_headset::video_stream_data_shard::view_info_t& view_info,
                           uint64_t frame_index) {
  encode_slot = (encode_slot + 1) % num_slots;

  struct idle_setter {
    std::atomic_unsigned_lock_free& state;
    ~idle_setter() {
      state = idle;
      state.notify_all();
    }
  };
  idle_setter i{state[encode_slot]};

  if (state[encode_slot] == skip) {
    // Commit-time skip consumed (IDR or backpressure — already
    // counted at present). Counted here as empty: no bytes follow.
    encode_empty_frames.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  if (shared_sender)
    shared_sender->wait_idle(this);
  this->cnx = &cnx;
  clock = cnx.get_offset();

  wivrn::trace::scope trace_encode(wivrn::trace::cpu_track::encoder, stream_idx, frame_index, "encode");
  auto encode_begin = os_monotonic_get_ns();
  timing_info = {
      .encode_begin = clock.to_headset(encode_begin),
  };

  // Prepare the video shard template
  shard.stream_item_idx = stream_idx;
  shard.frame_idx = frame_index;
  shard.shard_idx = 0;
  shard.view_info = view_info;
  shard.timing_info.reset();

  auto data = encode(encode_slot, frame_index);
  if (data) {
    encode_data_frames.fetch_add(1, std::memory_order_relaxed);
    timing_info.encode_end = clock.to_headset(os_monotonic_get_ns());
    assert(shared_sender);
    shared_sender->push(std::move(*data));
  } else
    encode_empty_frames.fetch_add(1, std::memory_order_relaxed);
}

void video_encoder::note_frame_kind(uint64_t frame_index, bool warped) {
  std::lock_guard lock(mutex);
  size_kind_by_frame[frame_index] = warped;
  // In-flight frames are bounded by the compositor image pool; drop
  // anything ancient so a lost frame can't grow the map.
  while (not size_kind_by_frame.empty() and size_kind_by_frame.begin()->first + 16 < frame_index)
    size_kind_by_frame.erase(size_kind_by_frame.begin());
  maybe_report_size_locked();
}

void video_encoder::accumulate_size_locked(uint64_t frame_index, size_t bytes, bool end_of_frame) {
  bool warped = false;
  if (auto it = size_kind_by_frame.find(frame_index); it != size_kind_by_frame.end())
    warped = it->second;
  if (warped)
    size_w_bytes += bytes;
  else
    size_s_bytes += bytes;
  if (end_of_frame) {
    if (warped)
      size_w_frames += 1;
    else
      size_s_frames += 1;
    size_kind_by_frame.erase(frame_index);
  }
  maybe_report_size_locked();
}

void video_encoder::maybe_report_size_locked() {
  uint64_t now_ns = uint64_t(os_monotonic_get_ns());
  if (size_win_start_ns == 0) {
    size_win_start_ns = now_ns;
    return;
  }
  if (now_ns - size_win_start_ns < 5'000'000'000ull)
    return;
  U_LOG_I("encode size triage (5 s): stream %u warped %llu frames %llu bytes (avg %llu) straight %llu frames %llu bytes (avg %llu)",
          stream_idx,
          (unsigned long long)size_w_frames,
          (unsigned long long)size_w_bytes,
          (unsigned long long)(size_w_frames ? size_w_bytes / size_w_frames : 0),
          (unsigned long long)size_s_frames,
          (unsigned long long)size_s_bytes,
          (unsigned long long)(size_s_frames ? size_s_bytes / size_s_frames : 0));
  size_win_start_ns = now_ns;
  size_w_frames = 0;
  size_w_bytes = 0;
  size_s_frames = 0;
  size_s_bytes = 0;
}

void video_encoder::SendData(std::span<uint8_t> data, bool end_of_frame, bool control) {
  std::lock_guard lock(mutex);
  if (not control)
    accumulate_size_locked(shard.frame_idx, data.size(), end_of_frame);
  if (shard.shard_idx == 0) {
    // One SendData call per NAL; span the whole frame, not each call.
    wivrn::trace::cpu_begin(wivrn::trace::cpu_track::network, stream_idx, shard.frame_idx, "SendData");
    timing_info.send_begin = clock.to_headset(os_monotonic_get_ns());
  }
  if (end_of_frame) {
    timing_info.send_end = clock.to_headset(os_monotonic_get_ns());
    if (not timing_info.encode_end)
      timing_info.encode_end = timing_info.send_end;
  }
  if (video_dump)
    video_dump.write((char*)data.data(), data.size());

  ssize_t max_payload_size = (cnx->has_stream() and not control) ? to_headset::video_stream_data_shard::max_payload_size : std::numeric_limits<uint32_t>::max();

  auto begin = data.begin();
  auto end = data.end();
  while (begin != end) {
    const size_t payload_size = std::max(0z, max_payload_size - ssize_t(serialized_size(shard.view_info)));
    auto next = std::min(end, begin + payload_size);
    if (next == end) {
      if (end_of_frame) {
        if (serialized_size(timing_info) + std::distance(begin, next) <= max_payload_size)
          shard.timing_info = timing_info;
        else
          --next;
      }
    }
    shard.payload = {begin, next};
    try {
      if (control)
        cnx->send_control(to_headset::video_stream_data_shard{shard});
      else
        cnx->send_stream(to_headset::video_stream_data_shard{shard});
    } catch (...) {
      // Ignore network errors
    }
    ++shard.shard_idx;
    shard.view_info.reset();
    begin = next;
  }
  if (end_of_frame)
    wivrn::trace::cpu_end(wivrn::trace::cpu_track::network, stream_idx, shard.frame_idx, "SendData");
}

}  // namespace wivrn
