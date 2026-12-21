#pragma once

#include "server/ipc_server_interface.h"

namespace dcvr {
class ipc_server_cb : public ipc_server_callbacks {
  void init_failed(xrt_result);
  void mainloop_entering(ipc_server*, xrt_instance*);
  void mainloop_leaving(ipc_server*, xrt_instance*);
  void client_connected(ipc_server*, uint32_t);
  void client_disconnected(ipc_server*, uint32_t);

 public:
  using base_t = void;
  ipc_server_cb();
};
}  // namespace dcvr
