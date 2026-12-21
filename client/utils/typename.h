#pragma once

#include <cassert>
#include <cxxabi.h>
#include <string>

template <typename T>
std::string type_name() {
  int status;
  char* demangled = abi::__cxa_demangle(typeid(T).name(), nullptr, nullptr, &status);
  assert(status == 0);

  std::string s = demangled;
  free(demangled);
  return s;
}
