#include "ipc.h"

#include "driver/connection.h"

std::unique_ptr<dcvr::dcvr_connection> connection;

std::optional<to_monado::packets> receive_from_main() {
  return dcvr_ipc_socket_monado->receive();
}
