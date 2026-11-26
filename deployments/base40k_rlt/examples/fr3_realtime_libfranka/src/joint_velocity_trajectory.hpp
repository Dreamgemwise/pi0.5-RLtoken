#pragma once

#include <utility>

#include "common.hpp"

namespace fr3 {

using JointPositions = std::array<double, kJointDof>;
using JointVelocity = std::array<float, kJointDof>;

// Consume velocity predictions in control time, without filtering future rows.
// The caller supplies its last rate-limited command to avoid accumulating a
// position backlog when the robot cannot follow the requested velocity.
class JointVelocityTrajectory {
 public:
  explicit JointVelocityTrajectory(double ema_alpha) : ema_alpha_(ema_alpha) {
    if (!std::isfinite(ema_alpha) || ema_alpha <= 0.0 || ema_alpha > 1.0) {
      throw std::invalid_argument("EMA alpha must be in (0, 1]");
    }
    velocities_.reserve(kDefaultActionHorizon);
  }

  void set_command(std::vector<JointVelocity> velocities, double policy_dt) {
    if (velocities.empty() || !std::isfinite(policy_dt) || policy_dt <= 0.0 || policy_dt > 1.0) {
      throw std::invalid_argument("Expected a nonempty velocity chunk and policy_dt in (0, 1]");
    }
    velocities_ = std::move(velocities);
    policy_dt_ = policy_dt;
    decay_rate_ = ema_alpha_ < 1.0 ? -std::log1p(-ema_alpha_) / policy_dt_ : 0.0;
    step_index_ = 0;
    step_elapsed_ = 0.0;
    // Preserve only the EMA reached by previously consumed control time.
  }

  JointPositions step(double elapsed_seconds, const JointPositions& last_sent_position) {
    return step(elapsed_seconds, last_sent_position, [](std::size_t) {});
  }

  // Report a row only when its first positive interval is actually consumed.
  // Callers can enqueue row-aligned side effects without looking into future
  // predictions. The callback runs on the caller's control thread.
  template <typename OnRow>
  JointPositions step(double elapsed_seconds, const JointPositions& last_sent_position,
                      OnRow&& on_row) {
    if (!active() || !std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0) {
      return last_sent_position;
    }

    JointPositions target = last_sent_position;
    double remaining = elapsed_seconds;
    while (remaining > 0.0 && active()) {
      const double available = policy_dt_ - step_elapsed_;
      const bool finishes_step = remaining >= available;
      const double duration = std::min(remaining, available);
      if (duration > 0.0 && step_elapsed_ == 0.0) {
        on_row(step_index_);
      }
      // Convert the per-policy-step alpha into an equivalent continuous EMA.
      // Exact integration makes the result independent of control tick size.
      const double gain = ema_alpha_ < 1.0 ? -std::expm1(-decay_rate_ * duration) : 1.0;
      for (std::size_t i = 0; i < kJointDof; ++i) {
        const double requested = static_cast<double>(velocities_[step_index_][i]);
        if (ema_alpha_ < 1.0) {
          const double previous = filtered_velocity_[i];
          target[i] += requested * duration + (previous - requested) * gain / decay_rate_;
          filtered_velocity_[i] = previous + gain * (requested - previous);
        } else {
          target[i] += requested * duration;
          filtered_velocity_[i] = requested;
        }
      }
      target = clamp_joint_position(target);
      remaining -= duration;
      if (finishes_step) {
        ++step_index_;
        step_elapsed_ = 0.0;
      } else {
        step_elapsed_ += duration;
      }
    }
    if (!active()) {
      // Never extrapolate beyond the received horizon. The existing rate
      // limiter handles deceleration while subsequent ticks hold position.
      filtered_velocity_.fill(0.0);
    }
    return target;
  }

  bool active() const { return step_index_ < velocities_.size(); }
  const JointPositions& filtered_velocity() const { return filtered_velocity_; }
  std::size_t step_index() const { return step_index_; }

 private:
  double ema_alpha_;
  double policy_dt_ = kDefaultPolicyDt;
  double decay_rate_ = 0.0;
  std::vector<JointVelocity> velocities_;
  std::size_t step_index_ = 0;
  double step_elapsed_ = 0.0;
  JointPositions filtered_velocity_{};
};

}  // namespace fr3
