#include <cassert>
#include <cmath>

#include "Eigen/Dense"
#include "Eigen/Geometry"

namespace {

void check_dense() {
  Eigen::Vector3d t(1.0, 2.0, 3.0);
  assert(std::abs(t.norm() - std::sqrt(14.0)) < 1e-9);
  Eigen::Quaterniond q(1.0, 0.0, 0.0, 0.0);
  assert(std::abs(q.norm() - 1.0) < 1e-12);
  Eigen::Isometry3d o = Eigen::Isometry3d::Identity();
  o.translate(Eigen::Vector3d(1.0, 2.0, 3.0));
  o.rotate(q);
  Eigen::Vector3d p = o * Eigen::Vector3d::Zero();
  assert(std::abs(p.x() - 1.0) < 1e-9);
  Eigen::Matrix4d m = o.matrix();
  assert(std::abs(m(0, 3) - 1.0) < 1e-9);
}

}  // namespace

int main() {
  check_dense();
  return 0;
}
