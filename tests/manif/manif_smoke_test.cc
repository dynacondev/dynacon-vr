#include <cassert>
#include <cmath>

#include "manif/SE3.h"

namespace {

void check_se3() {
  const Eigen::Vector3d t(1.0, 2.0, 3.0);
  const Eigen::Quaterniond q(1.0, 0.0, 0.0, 0.0);
  const manif::SE3d T(t, q);
  const Eigen::Vector3d p(4.0, 5.0, 6.0);
  const Eigen::Vector3d moved = T.act(p);
  assert(std::abs(moved.x() - 5.0) < 1e-9);
  assert(std::abs(moved.y() - 7.0) < 1e-9);
  assert(std::abs(moved.z() - 9.0) < 1e-9);
  const Eigen::Vector3d back = T.inverse().act(moved);
  assert((back - p).norm() < 1e-9);
  assert(T.log().coeffs().norm() > 0.0);
  const manif::SE3d identity = manif::SE3d::Identity();
  assert(identity.log().coeffs().norm() == 0.0);
}

}  // namespace

int main() {
  check_se3();
  return 0;
}
