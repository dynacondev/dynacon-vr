#pragma once

#include "encoder/video_encoder.h"
#include "ffmpeg_helper.h"
#include "utils/vk_bundle.h"

namespace dcvr {

class video_encoder_ffmpeg : public dcvr::video_encoder {
 public:
  std::optional<data> encode(uint8_t slot, uint64_t frame_index) override;

  struct mute_logs {
    mute_logs();
    ~mute_logs();
  };

 protected:
  video_encoder_ffmpeg(vk_bundle& vk, uint8_t stream_idx, const encoder_settings& settings) : dcvr::video_encoder(vk, stream_idx, vk.queue.family_index, settings, std::make_unique<default_idr_handler>(), true) {}

  virtual void push_frame(bool idr, uint8_t slot) = 0;

  av_codec_context_ptr encoder_ctx;

 private:
  static bool once;
};
}  // namespace dcvr
