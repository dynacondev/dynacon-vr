#include "video_encoder_ffmpeg.h"

#include "util/u_logging.h"
#include "utils/trace.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/log.h>
}

namespace {

bool set_log_level() {
  const char* level = getenv("FFMPEG_LOG_LEVEL");
  if (level) {
    if (strcasecmp(level, "TRACE") == 0)
      av_log_set_level(AV_LOG_TRACE);
    else if (strcasecmp(level, "DEBUG") == 0)
      av_log_set_level(AV_LOG_DEBUG);
    else if (strcasecmp(level, "VERBOSE") == 0)
      av_log_set_level(AV_LOG_VERBOSE);
    else if (strcasecmp(level, "INFO") == 0)
      av_log_set_level(AV_LOG_INFO);
    else if (strcasecmp(level, "WARNING") == 0)
      av_log_set_level(AV_LOG_WARNING);
    else if (strcasecmp(level, "ERROR") == 0)
      av_log_set_level(AV_LOG_ERROR);
    else if (strcasecmp(level, "FATAL") == 0)
      av_log_set_level(AV_LOG_FATAL);
    else if (strcasecmp(level, "PANIC") == 0)
      av_log_set_level(AV_LOG_PANIC);
    else if (strcasecmp(level, "QUIET") == 0)
      av_log_set_level(AV_LOG_QUIET);
    else
      U_LOG_W("log level %s not recognized for FFMPEG_LOG_LEVEL", level);
  }
  return true;
}

}  // namespace

namespace dcvr {

bool video_encoder_ffmpeg::once = set_log_level();

std::optional<dcvr::video_encoder::data> video_encoder_ffmpeg::encode(uint8_t slot, uint64_t frame_index) {
  auto& idr_handler = (default_idr_handler&)*idr;
  if (auto bitrate = pending_bitrate.exchange(0)) {
    idr_handler.reset();
    encoder_ctx->bit_rate = bitrate;
    encoder_ctx->rc_max_rate = bitrate;
  }
  if (auto framerate = pending_framerate.exchange(0)) {
    idr_handler.reset();
    encoder_ctx->framerate = AVRational{.num = int(framerate * 1000), .den = 1000};
  }

  bool is_idr = idr_handler.get_type(frame_index, stream_idx) == default_idr_handler::frame_type::i;

  std::shared_ptr<AVPacket> enc_pkt(av_packet_alloc(), [](AVPacket* d) { av_packet_free(&d); });
  int err;
  {
    dcvr::trace::scope trace_send_recv(dcvr::trace::cpu_track::encoder, stream_idx, frame_index, "avcodec_send+receive");
    push_frame(is_idr, slot);
    err = avcodec_receive_packet(encoder_ctx.get(), enc_pkt.get());
  }
  if (err == 0) {
    return data{
        .encoder = this,
        .span = std::span(enc_pkt->data, enc_pkt->size),
        .mem = std::move(enc_pkt),  // elements are evaluated in order
        .prefer_control = is_idr,
    };
  }
  if (err == AVERROR(EAGAIN)) {
    U_LOG_W("EAGAIN in encoder %d", stream_idx);
    return {};
  }
  throw std::runtime_error("frame encoding failed, code " + std::to_string(err));
}

video_encoder_ffmpeg::mute_logs::mute_logs() {
  if (not getenv("FFMPEG_LOG_LEVEL"))
    av_log_set_level(AV_LOG_QUIET);
}

video_encoder_ffmpeg::mute_logs::~mute_logs() {
  set_log_level();
}
}  // namespace dcvr
