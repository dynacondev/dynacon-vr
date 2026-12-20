#pragma once

#include <vulkan/vulkan.hpp>

#include "video_encoder_vulkan.h"
#include <deque>
#include <memory>
#include <vector>

namespace dcvr {

class video_encoder_vulkan_h265 : public video_encoder_vulkan {
  std::deque<int32_t> poc_history;
  bool sample_adaptive_offset_enabled = false;

  StdVideoH265SequenceParameterSetVui vui{};
  StdVideoH265DecPicBufMgr dpb{};

  StdVideoH265ProfileTierLevel ptl{};
  StdVideoH265VideoParameterSet vps{};

  StdVideoH265SequenceParameterSet sps{};

  StdVideoH265PictureParameterSet pps{};

  StdVideoH265ShortTermRefPicSet st_rps{};

  StdVideoEncodeH265SliceSegmentHeader slice_header{};
  vk::VideoEncodeH265NaluSliceSegmentInfoKHR nalu_slice_info{};

  StdVideoEncodeH265ReferenceListsInfo reference_lists_info{};
  StdVideoEncodeH265PictureInfo std_picture_info{};
  vk::VideoEncodeH265PictureInfoKHR picture_info{};

  std::vector<StdVideoEncodeH265ReferenceInfo> dpb_std_info;
  std::vector<vk::VideoEncodeH265DpbSlotInfoKHR> dpb_std_slots;

  vk::VideoEncodeH265GopRemainingFrameInfoKHR gop_info{};
  vk::VideoEncodeH265RateControlInfoKHR rc_h265{};
  vk::VideoEncodeH265RateControlLayerInfoKHR rc_layer_h265{};

  video_encoder_vulkan_h265(dcvr::vk_bundle& vk,
                            const vk::VideoCapabilitiesKHR& video_caps,
                            const vk::VideoEncodeCapabilitiesKHR& encode_caps,
                            uint8_t stream_idx,
                            const encoder_settings& settings);

 protected:
  std::vector<void*> setup_slot_info(size_t dpb_size) override;

  void* encode_info_next(uint32_t frame_num, size_t slot, std::optional<int32_t> ref_slot) override;
  virtual vk::ExtensionProperties std_header_version() override;

  void send_idr_data() override;

 public:
  static std::unique_ptr<video_encoder_vulkan_h265> create(dcvr::vk_bundle& vk,
                                                           const encoder_settings& settings,
                                                           uint8_t stream_idx);

  std::vector<uint8_t> get_vps_sps_pps();

  static const vk::StructureChain<vk::VideoProfileInfoKHR, vk::VideoEncodeH265ProfileInfoKHR, vk::VideoEncodeUsageInfoKHR> video_profile_info;
};
}  // namespace dcvr
