#include <cassert>

#include "spirv_reflect.h"

namespace {

void check_link() {
  SpvReflectShaderModule module;
  const SpvReflectResult result = spvReflectCreateShaderModule(0, nullptr, &module);
  assert(result != SPV_REFLECT_RESULT_SUCCESS);
}

}  // namespace

int main() {
  check_link();
  return 0;
}
