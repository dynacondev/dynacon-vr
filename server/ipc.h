#pragma once

#include <stdint.h>

#include <memory>
#include <optional>
#include <variant>

#include "packets.h"
#include "sockets.h"

namespace dcvr {
class dcvr_connection;
}

extern std::unique_ptr<dcvr::dcvr_connection> connection;

namespace from_monado {
struct headset_connected {};

struct headset_disconnected {};

struct server_error {
  std::string where;
  std::string message;
};

using packets = std::variant<
    dcvr::from_headset::headset_info_packet,
    dcvr::from_headset::settings_changed,
    dcvr::from_headset::start_app,
    dcvr::from_headset::stream_tab_changed,
    headset_connected,
    headset_disconnected,
    server_error>;
}  // namespace from_monado

namespace to_monado {
struct stop {};

struct disconnect {};

struct set_bitrate {
  uint32_t bitrate_bps;
};

using packets = std::variant<stop, disconnect, set_bitrate, dcvr::to_headset::stream_tab_change>;
}  // namespace to_monado

extern std::optional<dcvr::typed_socket<dcvr::UnixDatagram, to_monado::packets, from_monado::packets>> dcvr_ipc_socket_monado;

std::optional<to_monado::packets> receive_from_main();
template <typename T>
void send_to_main(T packet) {
  dcvr_ipc_socket_monado->send(std::move(packet));
}
