#pragma once

#include "audio_setup.h"

namespace dcvr {

std::unique_ptr<audio_device> create_pipewire_handle(
    const std::string& source_name,
    const std::string& source_description,
    const std::string& sink_name,
    const std::string& sink_description,
    const dcvr::from_headset::headset_info_packet& info,
    dcvr::dcvr_session& session);
}
