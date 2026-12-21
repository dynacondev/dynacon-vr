#include "target_instance_dcvr.h"

#include "b_app_policy.h"
#include "b_system.h"
#include "driver/session.h"
#include "ipc.h"
#include "utils/method.h"
#include "utils/trace.h"
#include "xrt/xrt_app_policy.h"
#include "xrt/xrt_instance.h"
#include "xrt/xrt_system.h"
#include <assert.h>

namespace dcvr {
xrt_result_t instance::is_system_available(bool* out_available) {
  assert(out_available != NULL);
  *out_available = true;
  return XRT_SUCCESS;
}

xrt_result_t instance::create_system(
    struct xrt_system** out_xsys,
    struct xrt_system_devices** out_xsysd,
    struct xrt_space_overseer** out_xspovrs,
    struct xrt_system_compositor** out_xsysc) {
  assert(out_xsysd != NULL);
  assert(*out_xsysd == NULL);
  assert(out_xsysc == NULL || *out_xsysc == NULL);
  assert(server);
  auto u_sys = b_system_create();
  *out_xsys = &u_sys->base;

  struct xrt_system_compositor* xsysc = NULL;
  auto res = dcvr::dcvr_session::create_session(
      std::move(connection),
      *u_sys,
      out_xsysd,
      out_xspovrs,
      out_xsysc);
  if (res != XRT_SUCCESS) {
    ipc_server_stop(server);
    return res;
  }
  session = (dcvr_session*)*out_xsysd;
  session->start(server);
  b_system_set_system_compositor(u_sys, *out_xsysc);
  return res;
}

xrt_result_t instance::get_prober(struct xrt_prober** out_xp) {
  *out_xp = nullptr;
  return XRT_ERROR_PROBER_NOT_SUPPORTED;
}

xrt_result_t instance::create_app_instance(xrt_app_instance** out_xainst) {
  assert(out_xainst != NULL);
  assert(*out_xainst == NULL);

  // Same as upstream t_instance: the base app-policy implementation tracks
  // per-client app instances/app systems; the IPC layer destroys them.
  auto* bainst = b_app_instance_create();
  if (bainst == nullptr)
    return XRT_ERROR_ALLOCATION;

  *out_xainst = &bainst->base;
  return XRT_SUCCESS;
}

instance::instance() : xrt_instance{
                           .is_system_available = method_pointer<&instance::is_system_available>,
                           .create_system = method_pointer<&instance::create_system>,
                           .get_prober = method_pointer<&instance::get_prober>,
                           .create_app_instance = method_pointer<&instance::create_app_instance>,
                           .destroy = [](xrt_instance* ptr) { dcvr::trace::shutdown(); delete (instance *)ptr; },
                           .startup_timestamp = os_monotonic_get_ns(),
                       } {
}

void instance::set_ipc_server(ipc_server* server) {
  this->server = server;
  if (session and not server)
    session->stop();
}

}  // namespace dcvr
xrt_result_t
xrt_instance_create(struct xrt_instance_info* ii, struct xrt_instance** out_xinst) {
  dcvr::trace::init();

  *out_xinst = new dcvr::instance();

  return XRT_SUCCESS;
}
