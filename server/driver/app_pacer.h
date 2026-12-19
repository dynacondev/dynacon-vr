#pragma once

#include <mutex>
#include <vector>

#include "util/u_pacing.h"

namespace dcvr {

class dcvr_session;
class app_pacer;

class pacing_app_factory : public u_pacing_app_factory {
  friend class app_pacer;
  std::mutex mutex;
  std::vector<app_pacer*> app_pacers;
  void remove_app(app_pacer*);

 public:
  using base_t = u_pacing_app_factory;

  pacing_app_factory();
  xrt_result_t create(struct u_pacing_app** out_upa);
  void destroy();

  int64_t get_frame_time();
};

}  // namespace dcvr
