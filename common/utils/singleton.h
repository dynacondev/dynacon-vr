#pragma once

#include <cassert>

template <typename T>
class singleton {
  // static_assert(std::derived_from<T, singleton<T>>);

  static T* instance_;

 protected:
  singleton() {
    assert(instance_ == nullptr);
    instance_ = reinterpret_cast<T*>(this);
  }

  ~singleton() {
    assert(instance_ == this);
    instance_ = nullptr;
  }

  singleton(const singleton&) = delete;
  singleton& operator=(const singleton&) = delete;

 public:
  static T& instance() {
    assert(instance_ != nullptr);
    return *reinterpret_cast<T*>(instance_);
  }
};

template <typename T>
T* singleton<T>::instance_;
