#pragma once

#include <memory>
#include <string>

#include "packets.h"

namespace dcvr {
class dcvr_session;

struct audio_device {
  // unpublishes the device
  virtual ~audio_device() = default;

  virtual void process_mic_data(dcvr::audio_data&&) = 0;

  virtual void pause() = 0;
  virtual void resume() = 0;

  static std::unique_ptr<audio_device> create(
      const std::string& source_name,
      const std::string& source_description,
      const std::string& sink_name,
      const std::string& sink_description,
      const dcvr::from_headset::headset_info_packet& info,
      dcvr::dcvr_session& session);
};
}  // namespace dcvr
