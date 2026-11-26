#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

#include <franka/rate_limiting.h>

namespace fr3 {

// Keep the q/v/a passed to the single libfranka derivative limiter in one
// outgoing command history, without adding another trajectory filter. Use only
// with the FCI low-pass filter disabled; otherwise application positions and
// later robot derivatives describe different signals. libfranka's limiter uses
// a fixed 1 ms interval, independent of the trajectory's policy_dt.
// This enforces derivative bounds, not arbitrary step-target convergence.
class JointPositionLimiter {
 public:
  using JointArray = std::array<double, 7>;
  static constexpr double kDt = franka::kDeltaT;

  void reset(const JointArray& position,
             const JointArray& velocity = JointArray{},
             const JointArray& acceleration = JointArray{}) {
    require_finite(position);
    require_finite(velocity);
    require_finite(acceleration);
    position_ = position;
    velocity_ = velocity;
    acceleration_ = acceleration;
    initialized_ = true;
  }

  const JointArray& update(const JointArray& target,
                           const JointArray& upper_velocity,
                           const JointArray& lower_velocity,
                           const JointArray& max_acceleration,
                           const JointArray& max_jerk) {
    if (!initialized_) {
      throw std::logic_error("Joint position limiter must be initialized before update");
    }
    require_finite(target);
    validate_bounds(upper_velocity, lower_velocity, max_acceleration, max_jerk);

    const JointArray next_position = franka::limitRate(
        upper_velocity, lower_velocity, max_acceleration, max_jerk,
        target, position_, velocity_, acceleration_);
    return commit_position(next_position);
  }

  // Explicit stop path: reduce the *outgoing* reference velocity to zero using
  // the velocity overload, then integrate that velocity once. A position hold
  // step would keep chasing a frozen endpoint and is not a braking command.
  const JointArray& brake(const JointArray& upper_velocity,
                          const JointArray& lower_velocity,
                          const JointArray& max_acceleration,
                          const JointArray& max_jerk) {
    if (!initialized_) {
      throw std::logic_error("Joint position limiter must be initialized before braking");
    }
    validate_bounds(upper_velocity, lower_velocity, max_acceleration, max_jerk);
    const JointArray stopped_velocity{};
    const JointArray next_velocity = franka::limitRate(
        upper_velocity, lower_velocity, max_acceleration, max_jerk,
        stopped_velocity, velocity_, acceleration_);
    JointArray next_position{};
    for (std::size_t i = 0; i < position_.size(); ++i) {
      next_position[i] = position_[i] + kDt * next_velocity[i];
    }
    return commit_position(next_position);
  }

  bool initialized() const { return initialized_; }
  const JointArray& position() const { return position_; }
  const JointArray& velocity() const { return velocity_; }
  const JointArray& acceleration() const { return acceleration_; }

 private:
  const JointArray& commit_position(const JointArray& next_position) {
    JointArray next_velocity{};
    JointArray next_acceleration{};
    for (std::size_t i = 0; i < position_.size(); ++i) {
      next_velocity[i] = (next_position[i] - position_[i]) / kDt;
      next_acceleration[i] = (next_velocity[i] - velocity_[i]) / kDt;
    }
    require_finite(next_position);
    require_finite(next_velocity);
    require_finite(next_acceleration);
    position_ = next_position;
    velocity_ = next_velocity;
    acceleration_ = next_acceleration;
    return position_;
  }

  static void validate_bounds(const JointArray& upper_velocity,
                              const JointArray& lower_velocity,
                              const JointArray& max_acceleration,
                              const JointArray& max_jerk) {
    require_finite(upper_velocity);
    require_finite(lower_velocity);
    require_finite(max_acceleration);
    require_finite(max_jerk);
    for (std::size_t i = 0; i < upper_velocity.size(); ++i) {
      if (upper_velocity[i] < 0.0 || lower_velocity[i] > 0.0 ||
          upper_velocity[i] < lower_velocity[i] || max_acceleration[i] <= 0.0 ||
          max_jerk[i] <= 0.0) {
        throw std::invalid_argument("Invalid joint position limiter derivative bounds");
      }
    }
  }

  static void require_finite(const JointArray& values) {
    for (double value : values) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("Joint position limiter values must be finite");
      }
    }
  }

  JointArray position_{};
  JointArray velocity_{};
  JointArray acceleration_{};
  bool initialized_ = false;
};

}  // namespace fr3
