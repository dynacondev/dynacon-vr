#include <cassert>
#include <cmath>

#include "tiny_solver.h"

namespace {

// Fit y = a * x through (1, 2) and (2, 4): expect a = 2.
struct LineFit {
  using Scalar = double;
  enum {
    NUM_RESIDUALS = 2,
    NUM_PARAMETERS = 1,
  };

  bool operator()(const double* parameters, double* residuals, double* jacobian) const {
    residuals[0] = parameters[0] * 1.0 - 2.0;
    residuals[1] = parameters[0] * 2.0 - 4.0;
    if (jacobian != nullptr) {
      jacobian[0] = 1.0;
      jacobian[1] = 2.0;
    }
    return true;
  }
};

void check_solve() {
  LineFit f;
  ceres::TinySolver<LineFit> solver;
  solver.options.max_num_iterations = 20;
  Eigen::Matrix<double, 1, 1> x;
  x << 0.0;
  const auto summary = solver.Solve(f, &x);
  assert(summary.status != ceres::TinySolver<LineFit>::HIT_MAX_ITERATIONS);
  assert(summary.final_cost < summary.initial_cost);
  assert(std::abs(x(0) - 2.0) < 1e-6);
}

}  // namespace

int main() {
  check_solve();
  return 0;
}
