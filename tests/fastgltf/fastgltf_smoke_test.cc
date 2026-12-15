#include <cassert>

#include "fastgltf/math.hpp"
#include "fastgltf/types.hpp"
#include "glm/glm.hpp"

namespace {

void check_types() {
  fastgltf::Asset asset;
  (void)asset;
  static_assert(fastgltf::Filter::Linear != fastgltf::Filter::Nearest);
  static_assert(fastgltf::PrimitiveType::Triangles != fastgltf::PrimitiveType::Points);
  fastgltf::math::fvec3 v(1.0f, 2.0f, 3.0f);
  assert(v.x() == 1.0f);
  glm::vec3 g(1.0f, 2.0f, 3.0f);
  assert(g.x == 1.0f);
}

}  // namespace

int main() {
  check_types();
  return 0;
}
