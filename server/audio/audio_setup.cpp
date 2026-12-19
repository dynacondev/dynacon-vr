#include "audio_setup.h"

#include "util/u_logging.h"
#include "dcvr_config.h"

#if DCVR_USE_PIPEWIRE
#include "audio_pipewire.h"
#endif

std::unique_ptr<dcvr::audio_device> dcvr::audio_device::create(
    const std::string& source_name,
    const std::string& source_description,
    const std::string& sink_name,
    const std::string& sink_description,
    const dcvr::from_headset::headset_info_packet& info,
    dcvr::dcvr_session& session) {
#if DCVR_USE_PIPEWIRE
  if (auto res = create_pipewire_handle(source_name, source_description, sink_name, sink_description, info, session))
    return res;
#endif
  U_LOG_W("No audio backend available");
  return nullptr;
}
