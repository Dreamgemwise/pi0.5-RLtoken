#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace fr3::lift {

// Column-major homogeneous base-to-end-effector pose, matching the FCI pose
// layout. This helper has no robot, gripper or communication dependencies.
using Pose = std::array<double, 16>;
constexpr double kHeight = .05;

struct ScalarSample {
  double position = 0.;       // Relative base-Z displacement, metres.
  double velocity = 0.;       // m/s
  double acceleration = 0.;   // m/s^2
  double jerk = 0.;           // m/s^3
};

inline void validate_pose(const Pose& pose) {
  for (double value : pose)
    if (!std::isfinite(value)) throw std::invalid_argument("Lift pose must be finite");
  constexpr double homogeneous_tolerance = 1e-9;
  for (std::size_t index : {3U, 7U, 11U})
    if (std::abs(pose[index]) > homogeneous_tolerance)
      throw std::invalid_argument("Lift pose must be a homogeneous transform");
  if (std::abs(pose[15] - 1.) > homogeneous_tolerance)
    throw std::invalid_argument("Lift pose must be a homogeneous transform");

  constexpr double rotation_tolerance = 1e-6;
  for (std::size_t column = 0; column < 3; ++column) {
    for (std::size_t other = column; other < 3; ++other) {
      double dot = 0.;
      for (std::size_t row = 0; row < 3; ++row)
        dot += pose[4 * column + row] * pose[4 * other + row];
      if (std::abs(dot - (column == other ? 1. : 0.)) > rotation_tolerance)
        throw std::invalid_argument("Lift pose rotation must be orthonormal");
    }
  }
  const double determinant =
      pose[0] * (pose[5] * pose[10] - pose[9] * pose[6]) -
      pose[4] * (pose[1] * pose[10] - pose[9] * pose[2]) +
      pose[8] * (pose[1] * pose[6] - pose[5] * pose[2]);
  if (std::abs(determinant - 1.) > rotation_tolerance)
    throw std::invalid_argument("Lift pose rotation must have determinant +1");
}

class Trajectory {
 public:
  explicit Trajectory(double duration = 8.) : duration_(duration) {
    if (!std::isfinite(duration) || duration < 3. || duration > 60.)
      throw std::invalid_argument("Lift duration must be finite and between 3 and 60 seconds");
  }

  double duration() const { return duration_; }

  ScalarSample scalar(double time) const {
    if (!std::isfinite(time) || time < 0.)
      throw std::invalid_argument("Lift time must be finite and nonnegative");
    if (time == 0.) return {};
    if (time >= duration_) return {kHeight, 0., 0., 0.};
    const double u = time / duration_;
    const double remaining = 1. - u;
    const double u2 = u * u;
    const double u3 = u2 * u;
    // Septic minimum-snap blend: s = 35u^4 - 84u^5 + 70u^6 - 20u^7.
    const double position = u2 * u2 * (35. + u * (-84. + u * (70. - 20. * u)));
    const double velocity = 140. * u3 * remaining * remaining * remaining;
    const double acceleration = 420. * u2 * remaining * remaining * (1. - 2. * u);
    const double jerk = 840. * u * remaining * (1. - 5. * u + 5. * u2);
    return {kHeight * std::clamp(position, 0., 1.),
            kHeight * velocity / duration_,
            kHeight * acceleration / (duration_ * duration_),
            kHeight * jerk / (duration_ * duration_ * duration_)};
  }

  Pose sample(const Pose& start, double time) const {
    validate_pose(start);
    const auto displacement = scalar(time);
    Pose result = start;
    // Base-frame +Z is element 14, independently of the tool's orientation.
    result[14] += displacement.position;
    if (!std::isfinite(result[14]))
      throw std::invalid_argument("Lift target Z must be finite");
    return result;
  }

 private:
  double duration_;
};

}  // namespace fr3::lift
