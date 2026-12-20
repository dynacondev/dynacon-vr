#pragma once

#include <memory>
#include <mutex>
#include <span>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

#include "decoder/decoder.h"
#include "packets.h"
#include "vk/allocation.h"

namespace dcvr {
class shard_accumulator;
}

extern "C" {
struct AVBufferRef;
struct AVCodecContext;
struct SwsContext;
}

namespace scenes {
class stream;
}

namespace dcvr::ffmpeg {
class decoder : public dcvr::decoder {
 private:
  struct ffmpeg_blit_handle;
  static const int image_count = 12;
  struct image {
    image_allocation image;
    vk::SubresourceLayout layout;
    uint64_t frame_index;
    vk::raii::ImageView image_view = nullptr;
    vk::ImageLayout current_layout = vk::ImageLayout::eUndefined;
  };

  vk::raii::Device& device;
  vk::raii::Sampler rgb_sampler = nullptr;

  std::array<image, image_count> decoded_images;
  std::vector<int> free_images;

  std::unique_ptr<AVCodecContext, void (*)(AVCodecContext*)> codec;
  std::unique_ptr<SwsContext, void (*)(SwsContext*)> sws;
  std::vector<uint8_t> packet;
  uint64_t frame_index;
  std::weak_ptr<scenes::stream> weak_scene;
  shard_accumulator* accumulator;
  const vk::Extent2D extent;

  std::mutex mutex;

 public:
  decoder(vk::raii::Device& device,
          vk::raii::PhysicalDevice& physical_device,
          const dcvr::to_headset::video_stream_description& description,
          uint8_t stream_index,
          std::weak_ptr<scenes::stream> scene,
          shard_accumulator* accumulator);

  void push_data(std::span<std::span<const uint8_t>> data, uint64_t frame_index, bool partial) override;

  void frame_completed(
      const dcvr::from_headset::feedback& feedback,
      const dcvr::to_headset::video_stream_data_shard::view_info_t& view_info) override;

  static void supported_codecs(std::vector<dcvr::video_codec>&);
};
}  // namespace dcvr::ffmpeg
