#pragma once

#include <pthread.h>

#include <thread>
#include <utility>

namespace utils {
template <typename... Args>
std::thread named_thread(const std::string& name, Args&&... args) {
  std::thread t{std::forward<Args>(args)...};
  pthread_setname_np(t.native_handle(), name.substr(0, 15).c_str());
  return t;
}
}  // namespace utils
