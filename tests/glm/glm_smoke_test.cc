#include <cassert>
#include <cmath>

#include "glm/ext/matrix_transform.hpp"
#include "glm/geometric.hpp"
#include "glm/glm.hpp"
#include "glm/gtc/matrix_access.hpp"
#include "glm/gtc/quaternion.hpp"
#include "glm/gtx/quaternion.hpp"

namespace {

void check_core() {
  glm::vec3 a(1.0f, 0.0f, 0.0f);
  glm::vec3 b(0.0f, 1.0f, 0.0f);
  assert(std::abs(glm::dot(a, b)) < 1e-6f);
  glm::vec3 c = glm::cross(a, b);
  assert(std::abs(c.z - 1.0f) < 1e-6f);
  glm::mat4 m(1.0f);
  assert(glm::row(m, 0).x == 1.0f);
  glm::mat4 t = glm::translate(m, glm::vec3(1.0f, 2.0f, 3.0f));
  assert(t[3].x == 1.0f);
  glm::quat q(1.0f, 0.0f, 0.0f, 0.0f);
  assert(std::abs(glm::length(q) - 1.0f) < 1e-6f);
}

}  // namespace

int main() {
  check_core();
  return 0;
}
