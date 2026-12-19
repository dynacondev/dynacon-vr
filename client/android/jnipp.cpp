#include "jnipp.h"

namespace jni::details {
void handle_java_exception() {
  auto& env = jni_thread::env();
  if (auto exc = env.ExceptionOccurred()) {
    env.ExceptionClear();

    std::string str = object<"java/lang/Object">{exc}.call<jni::string>("toString");

    throw std::runtime_error("Java exception " + str);
  }
}
}  // namespace jni::details
