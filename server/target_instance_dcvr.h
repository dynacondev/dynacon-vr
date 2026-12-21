#pragma once

#include "server/ipc_server.h"
#include "xrt/xrt_instance.h"

struct xrt_app_instance;

namespace dcvr {
class dcvr_session;
class instance : public xrt_instance {
  xrt_result_t is_system_available(bool*);
  xrt_result_t create_system(
      xrt_system**,
      xrt_system_devices**,
      xrt_space_overseer**,
      xrt_system_compositor**);

  xrt_result_t get_prober(xrt_prober**);

  // monado main: the IPC app-policy handlers call this on every client
  // xrCreateSession flow; leaving it unset crashes the server (NULL fn ptr).
  xrt_result_t create_app_instance(xrt_app_instance**);

  dcvr_session* session = nullptr;
  ipc_server* server = nullptr;

 public:
  using base_t = xrt_instance;
  instance();
  void set_ipc_server(ipc_server*);
};
}  // namespace dcvr
