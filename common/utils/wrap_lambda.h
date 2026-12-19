#pragma once

#include <functional>

namespace details {
template <typename... Args>
struct add_void;

template <typename T, typename... Args>
struct add_void<std::function<T(Args...)>> {
  template <typename L>
  static T fn_0(void* userdata, Args... a) {
    L* f = (L*)userdata;
    return (*f)(a...);
  }

  template <typename L>
  static T fn(Args... a, void* userdata) {
    L* f = (L*)userdata;
    return (*f)(a...);
  }
};
}  // namespace details

template <typename T>
class wrap_lambda {
  T impl;

 public:
  wrap_lambda(T&& l) : impl(l) {}

  auto userdata_first() {
    using F = decltype(std::function(impl));
    return ::details::add_void<F>::template fn_0<T>;
  }

  operator auto() {
    using F = decltype(std::function(impl));
    return ::details::add_void<F>::template fn<T>;
  }

  operator void*() {
    return this;
  }
};
