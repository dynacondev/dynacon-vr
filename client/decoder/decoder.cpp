#include "decoder.h"

#ifdef __ANDROID__
#include "decoder/android/android_decoder.h"
#elif DCVR_USE_V4L2
#include "decoder/v4l2/v4l2_decoder.h"
#else
#include "decoder/ffmpeg/ffmpeg_decoder.h"
#endif
#include "decoder/raw_decoder.h"

dcvr::decoder::~decoder() = default;

std::shared_ptr<dcvr::decoder> dcvr::decoder::make(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& phys_dev,
    uint32_t vk_queue_family_index,
    const dcvr::to_headset::video_stream_description& description,
    uint8_t stream_index,
    std::weak_ptr<scenes::stream> scene,
    shard_accumulator* acc) {
  switch (description.codec[stream_index]) {
    case h264:
    case h265:
    case av1:
#ifdef __ANDROID__
      return std::make_shared<dcvr::android::decoder>(
          device,
          phys_dev,
          description,
          stream_index,
          scene,
          acc);
#elif DCVR_USE_V4L2
      return std::make_shared<dcvr::v4l2::decoder>(
          device, phys_dev, vk_queue_family_index, description, stream_index, scene, acc);
#else
      return std::make_shared<dcvr::ffmpeg::decoder>(
          device, phys_dev, description, stream_index, scene, acc);
#endif
    case raw:
      return std::make_shared<dcvr::raw_decoder>(
          device,
          phys_dev,
          vk_queue_family_index,
          description,
          stream_index,
          scene,
          acc);
  }
  __builtin_unreachable();
}

static std::vector<dcvr::video_codec_capability> supported_codecs_() {
  std::vector<dcvr::video_codec> codecs;
#ifdef __ANDROID__
  dcvr::android::decoder::supported_codecs(codecs);
#elif DCVR_USE_V4L2
  dcvr::v4l2::decoder::supported_codecs(codecs);
#else
  dcvr::ffmpeg::decoder::supported_codecs(codecs);
#endif
  codecs.push_back(dcvr::video_codec::raw);

  std::vector<dcvr::video_codec_capability> res;
  res.reserve(codecs.size());
  for (auto codec : codecs)
    res.push_back({.codec = codec, .supports_10bit = dcvr::decoder::supports_10bit(codec)});
  return res;
}

const std::vector<dcvr::video_codec_capability>& dcvr::decoder::supported_codecs() {
  static std::vector<dcvr::video_codec_capability> res = supported_codecs_();
  return res;
}

bool dcvr::decoder::supports_10bit(dcvr::video_codec codec) {
#ifdef __ANDROID__
  return codec == dcvr::video_codec::h265 or codec == dcvr::video_codec::av1;
#elif DCVR_USE_V4L2
  switch (codec) {
    case dcvr::video_codec::h265: {
      static const bool supported = dcvr::v4l2::decoder::supports_10bit(codec);
      return supported;
    }
    case dcvr::video_codec::av1: {
      static const bool supported = dcvr::v4l2::decoder::supports_10bit(codec);
      return supported;
    }
    case dcvr::video_codec::h264:
    case dcvr::video_codec::raw:
      return false;
  }
  __builtin_unreachable();
#else
  // ffmpeg
  return codec == dcvr::video_codec::h265 or codec == dcvr::video_codec::av1;
#endif
}
