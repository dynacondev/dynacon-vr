#pragma once

#include "os/os_threading.h"

namespace dcvr {

class scoped_lock {
  os_mutex& mutex;

 public:
  scoped_lock(os_mutex& mutex) : mutex(mutex) {
    os_mutex_lock(&mutex);
  }
  ~scoped_lock() {
    os_mutex_unlock(&mutex);
  }
};
}  // namespace dcvr
