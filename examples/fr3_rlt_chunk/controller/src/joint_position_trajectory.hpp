#pragma once

#include <utility>

#include "common.hpp"

namespace fr3 {

using PositionTarget = std::array<double, kJointDof>;

// Piper merges every action dimension, including grippers. Keep the same
// temporal weights as the joint queue, without retiming its original rows.
inline void blend_position_gripper_rows(std::vector<float>& incoming, double new_dt,
    double new_elapsed, double overlap_duration, const std::vector<float>& previous,
    double old_dt, double old_elapsed, float old_origin) {
  if (incoming.empty()) return;
  const auto first = std::min(incoming.size(), static_cast<std::size_t>(new_elapsed / new_dt));
  std::size_t overlap_end = first;
  while (overlap_end < incoming.size() &&
         (overlap_end + 1)*new_dt <= new_elapsed + overlap_duration + 1e-10) ++overlap_end;
  const std::size_t length = overlap_end - first;
  if (length < 2) return;
  const auto old_at = [&](double time) {
    if (previous.empty()) return old_origin;
    if (time <= 0) return old_origin;
    if (time >= previous.size()*old_dt) return previous.back();
    const auto row = std::min(static_cast<std::size_t>(time / old_dt), previous.size()-1);
    const float before = row == 0 ? old_origin : previous[row-1];
    const double phase = std::clamp((time-row*old_dt)/old_dt,0.,1.);
    return static_cast<float>(before + phase*(previous[row]-before));
  };
  for (std::size_t row=first; row<overlap_end; ++row) {
    const double weight = static_cast<double>(row-first)/(length-1);
    const float old = old_at(old_elapsed + (row+1)*new_dt - new_elapsed);
    incoming[row] = clamp_float(static_cast<float>((1-weight)*old + weight*incoming[row]),0.F,1.F);
  }
}

// Time-indexed absolute hardware positions. A target is never integrated as
// velocity and never rebased on the last rate-limited output. Keeping the
// absolute target after the horizon lets the downstream limiter finish tracking.
class JointPositionTrajectory {
 public:
  void set_command(std::vector<PositionTarget> positions, double policy_dt,
                   const PositionTarget& origin, double elapsed_offset = 0.0) {
    if (positions.empty() || !std::isfinite(policy_dt) || policy_dt <= 0.0 || policy_dt > 1.0 ||
        !std::isfinite(elapsed_offset) || elapsed_offset < 0.0) {
      throw std::invalid_argument("Expected positions, policy_dt in (0,1], and nonnegative elapsed offset");
    }
    for (double value : origin) {
      if (!std::isfinite(value)) throw std::invalid_argument("Position origin must be finite");
    }
    for (auto& position : positions) {
      for (double value : position) {
        if (!std::isfinite(value)) throw std::invalid_argument("Position targets must be finite");
      }
      position = clamp_joint_position(position);
    }
    positions_ = std::move(positions);
    curve_ = PositionCurve{};
    origin_ = clamp_joint_position(origin);
    policy_dt_ = policy_dt;
    elapsed_ = std::min(elapsed_offset, positions_.size() * policy_dt_);
    step_index_ = std::min(static_cast<std::size_t>(elapsed_ / policy_dt_), positions_.size());
    row_started_ = false;
    update_requested_velocity();
  }

  // Merge at the control callback's adoption instant, never at Python send
  // time. The old curve keeps running during inference and transport.
  void set_blended_command(std::vector<PositionTarget> positions, double policy_dt,
                           const PositionTarget& origin, double start_ts,
                           double adoption_ts, const PositionTarget& fallback_q,
                           const PositionTarget& fallback_dq,
                           std::size_t overlap_steps = 0, std::size_t min_overlap_steps = 4) {
    for (auto& q : positions) q = clamp_joint_position(q);
    const auto continuity_anchor = curve_.count
        ? clamp_joint_position(curve_.sample(elapsed_).q) : fallback_q;
    PositionCurve previous = curve_;
    if (previous.count) {
      // Bind the old curve's servo phase to the exact adoption clock. Do not
      // advance it by Python timing estimates or reset it to measured q.
      previous.start_ts = adoption_ts - elapsed_;
    }
    auto merged = blend_position_curve(previous.count ? &previous : nullptr,
        positions, policy_dt, origin, start_ts, adoption_ts,
        fallback_q, fallback_dq, overlap_steps, min_overlap_steps);
    // Avoid cancellation of sub-millisecond precision when subtracting two
    // Unix epoch timestamps: preserve the exact current servo sample.
    merged.positions[0] = continuity_anchor;
    for (std::size_t j = 0; j < kJointDof; ++j) {
      merged.velocities[0][j] = (merged.positions[1][j] - merged.positions[0][j]) /
                                (merged.times[1] - merged.times[0]);
    }
    set_command(std::move(positions), policy_dt, origin, adoption_ts - start_ts);
    curve_ = std::move(merged);
    update_requested_velocity();
  }

  // Direct RTC suffix switching is intentionally separate from legacy queue
  // averaging. Construct and validate the complete suffix before replacing
  // the active queue. No outer limiter/OTG state is reset by this operation.
  void set_suffix_command(std::vector<PositionTarget> positions, double policy_dt,
                          const PositionTarget& origin, double start_ts,
                          double adoption_ts) {
    for (auto& q : positions) {
      position_curve_detail::finite_target(q);
      q = clamp_joint_position(q);
    }
    position_curve_detail::finite_target(origin);
    const auto clamped_origin = clamp_joint_position(origin);
    auto suffix = make_position_suffix_curve(positions, policy_dt, clamped_origin,
                                            start_ts, adoption_ts);
    const auto first_future_row = positions.size() - (suffix.count - 1);
    set_command(std::move(positions), policy_dt, clamped_origin, suffix.times[0]);
    curve_ = std::move(suffix);
    // Derive this from actual unexpired knots, not floating-point division.
    // In particular, exact epoch-time boundaries must not replay a gripper row.
    step_index_ = first_future_row;
    update_requested_velocity();
  }

  void set_hold_command(std::vector<PositionTarget> positions, double policy_dt,
                        const PositionTarget& hold, double elapsed_offset) {
    for (auto& q : positions) q = hold;
    set_command(std::move(positions), policy_dt, hold, elapsed_offset);
    curve_.count = 2;
    curve_.times[0] = elapsed_;
    curve_.times[1] = positions_.size() * policy_dt_;
    curve_.positions[0] = hold;
    curve_.positions[1] = hold;
  }

  PositionTarget step(double elapsed_seconds, const PositionTarget& last_sent_position) {
    return step(elapsed_seconds, last_sent_position, [](std::size_t) {});
  }

  template <typename OnRow>
  PositionTarget step(double elapsed_seconds, const PositionTarget& last_sent_position, OnRow&& on_row) {
    if (positions_.empty()) return last_sent_position;
    if (std::isfinite(elapsed_seconds) && elapsed_seconds > 0.0) {
      double remaining = elapsed_seconds;
      while (remaining > 0.0 && active()) {
        const double row_end = (step_index_ + 1) * policy_dt_;
        const double available = std::max(0.0, row_end - elapsed_);
        if (available <= 1e-12) {
          elapsed_ = row_end;
          ++step_index_;
          row_started_ = false;
          continue;
        }
        if (!row_started_) {
          on_row(step_index_);
          row_started_ = true;
        }
        const double duration = std::min(remaining, available);
        elapsed_ += duration;
        remaining -= duration;
        if (available - duration <= 1e-12) {
          elapsed_ = row_end;
          ++step_index_;
          row_started_ = false;
        }
      }
    }
    update_requested_velocity();
    if (curve_.count) return clamp_joint_position(curve_.sample(elapsed_).q);
    if (!active()) return positions_.back();
    const auto& previous = step_index_ == 0 ? origin_ : positions_[step_index_ - 1];
    const auto& next = positions_[step_index_];
    const double phase = std::clamp((elapsed_ - step_index_ * policy_dt_) / policy_dt_, 0.0, 1.0);
    PositionTarget target{};
    for (std::size_t i = 0; i < kJointDof; ++i) {
      target[i] = previous[i] + phase * (next[i] - previous[i]);
    }
    return target;
  }

  bool active() const { return step_index_ < positions_.size(); }
  std::size_t step_index() const { return step_index_; }
  const PositionTarget& requested_velocity() const { return requested_velocity_; }
  const PositionCurve& curve() const { return curve_; }
  double elapsed() const { return elapsed_; }

 private:
  void update_requested_velocity() {
    requested_velocity_.fill(0.0);
    if (curve_.count) {
      requested_velocity_ = curve_.sample(elapsed_).dq;
      return;
    }
    if (!active()) return;
    const auto& previous = step_index_ == 0 ? origin_ : positions_[step_index_ - 1];
    for (std::size_t i = 0; i < kJointDof; ++i) {
      requested_velocity_[i] = (positions_[step_index_][i] - previous[i]) / policy_dt_;
    }
  }

  std::vector<PositionTarget> positions_;
  PositionTarget origin_{};
  PositionTarget requested_velocity_{};
  double policy_dt_ = kDefaultPolicyDt;
  double elapsed_ = 0.0;
  std::size_t step_index_ = 0;
  bool row_started_ = false;
  PositionCurve curve_{};
};

}  // namespace fr3
