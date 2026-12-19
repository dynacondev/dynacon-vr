#pragma once

#include <vulkan/vulkan_core.h>

#include <memory>
#include <system_error>

struct AVBufferRef;
struct AVFrame;
struct AVCodecContext;
struct AVPacket;

extern "C" {
#include <libavutil/avutil.h>
}

const std::error_category& av_error_category();

AVPixelFormat vk_format_to_av_format(VkFormat vk_fmt);

uint32_t vk_format_to_fourcc(VkFormat vk_fmt);

struct AvDeleter {
  void
  operator()(AVBufferRef*);
  void
  operator()(AVFrame*);
  void
  operator()(AVCodecContext*);
  void
  operator()(AVPacket*);
};

using av_buffer_ptr = std::unique_ptr<AVBufferRef, AvDeleter>;
using av_frame_ptr = std::unique_ptr<AVFrame, AvDeleter>;
using av_codec_context_ptr = std::unique_ptr<AVCodecContext, AvDeleter>;
using av_packet_ptr = std::unique_ptr<AVPacket, AvDeleter>;

av_frame_ptr
make_av_frame(AVFrame*);

av_frame_ptr
make_av_frame();
