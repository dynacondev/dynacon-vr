#pragma once

#include <functional>

#include "jnipp.h"

class intent {
  jni::object<"android/content/Intent"> obj;

 public:
  intent(const char* intent_type);
  intent(jobject);

  void set_type(const char* type);
  void add_category(const char* category);

  void start(std::function<void(int, intent&&)> callback);

  jni::object<"android/net/Uri"> get_uri();
};
