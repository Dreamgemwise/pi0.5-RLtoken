#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace fr3 {

using PositionTarget = std::array<double, 7>;

struct PositionCurveSample {
  PositionTarget q{};
  PositionTarget dq{};
};

// A bounded, nonrecursive snapshot of a position plan. Knot times are seconds
// relative to the observation clock start_ts, not seconds since receipt.
// No allocation or mutation is needed to sample it in the servo callback.
struct PositionCurve {
  static constexpr std::size_t kMaxKnots = 64;

  double start_ts = 0.0;
  double blend_duration = 0.0;
  std::size_t count = 0;
  std::array<double, kMaxKnots> times{};
  std::array<PositionTarget, kMaxKnots> positions{};
  std::array<PositionTarget, kMaxKnots> velocities{};

  PositionCurveSample sample(double relative_s) const {
    if (count == 0 || count > kMaxKnots || !std::isfinite(relative_s)) {
      throw std::invalid_argument("Cannot sample an empty/invalid position curve or nonfinite clock");
    }
    if (relative_s < times[0]) {
      // Only used to seed a replacement at its first knot. Execution begins
      // at adoption; velocity here is the first linear segment slope.
      return {positions[0], velocities[0]};
    }
    if (count == 1 || relative_s >= times[count - 1]) {
      return {positions[count - 1], {}};
    }

    const auto after = std::upper_bound(times.begin(), times.begin() + count, relative_s);
    const std::size_t right = static_cast<std::size_t>(after - times.begin());
    const std::size_t left = right - 1;
    const double h = times[right] - times[left];
    if (!(h > 0.0)) {
      throw std::invalid_argument("Position curve knot times must increase strictly");
    }
    const double s = std::clamp((relative_s - times[left]) / h, 0.0, 1.0);
    PositionCurveSample result;
    for (std::size_t j = 0; j < result.q.size(); ++j) {
      const double q0 = positions[left][j];
      const double q1 = positions[right][j];
      result.q[j] = q0 + s * (q1 - q0);
      result.dq[j] = (q1 - q0) / h;
    }
    return result;
  }
};

namespace position_curve_detail {

inline void finite_target(const PositionTarget& values) {
  for (const double value : values) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("Position curve values must be finite");
    }
  }
}

inline void validate_curve(const PositionCurve& curve) {
  if (curve.count == 0 || curve.count > PositionCurve::kMaxKnots ||
      !std::isfinite(curve.start_ts) || !std::isfinite(curve.blend_duration) ||
      curve.blend_duration < 0.0) {
    throw std::invalid_argument("Invalid previous position curve");
  }
  for (std::size_t k = 0; k < curve.count; ++k) {
    if (!std::isfinite(curve.times[k]) ||
        (k > 0 && !(curve.times[k] > curve.times[k - 1]))) {
      throw std::invalid_argument("Position curve knot times must be finite and increase strictly");
    }
    finite_target(curve.positions[k]);
    finite_target(curve.velocities[k]);
  }
}

inline PositionCurveSample sample_raw(const std::vector<PositionTarget>& positions,
                                     const PositionTarget& origin,
                                     double policy_dt, double relative_s) {
  const double end = static_cast<double>(positions.size()) * policy_dt;
  if (relative_s >= end) return {positions.back(), {}};
  const double clamped_s = std::max(0.0, relative_s);
  const std::size_t row = std::min(static_cast<std::size_t>(clamped_s / policy_dt),
                                 positions.size() - 1);
  const auto& before = row == 0 ? origin : positions[row - 1];
  const auto& after = positions[row];
  const double phase = std::clamp((clamped_s - row * policy_dt) / policy_dt, 0.0, 1.0);
  PositionCurveSample result;
  for (std::size_t j = 0; j < result.q.size(); ++j) {
    result.q[j] = before[j] + phase * (after[j] - before[j]);
    result.dq[j] = (after[j] - before[j]) / policy_dt;
  }
  return result;
}

// Epoch timestamps lose sub-microsecond precision when subtracted. If the
// adoption timestamp is exactly an original knot's absolute timestamp, keep
// that knot's exact relative time instead of dispatching it again because
// (adoption-start)/dt rounded just below its integer row boundary.
inline double elapsed_on_position_clock(double start_ts, double adoption_ts,
                                        double policy_dt) {
  const double elapsed = adoption_ts - start_ts;
  const double row = std::round(elapsed / policy_dt);
  const double knot = row * policy_dt;
  if (std::isfinite(knot) && start_ts + knot == adoption_ts) return knot;
  return elapsed;
}

}  // namespace position_curve_detail

// Switch the goal directly to the new chunk's time-aligned suffix. There is no
// old-goal anchor or old/new averaging: the adoption anchor is sampled from the
// NEW raw curve, followed by every original unexpired knot. The goal may jump
// at adoption; a downstream continuous OTG must retain its own q/v/a history.
// The original observation clock and horizon endpoint are never restarted.
inline PositionCurve make_position_suffix_curve(
    const std::vector<PositionTarget>& positions,
    double policy_dt,
    const PositionTarget& origin,
    double start_ts,
    double adoption_ts) {
  using namespace position_curve_detail;
  if (positions.empty() || positions.size() > 50 ||
      !std::isfinite(policy_dt) || policy_dt <= 0.0 || policy_dt > 1.0 ||
      !std::isfinite(start_ts) || !std::isfinite(adoption_ts) || adoption_ts < start_ts) {
    throw std::invalid_argument("Invalid position suffix command or clock");
  }
  finite_target(origin);
  for (const auto& q : positions) finite_target(q);
  const double elapsed = elapsed_on_position_clock(start_ts, adoption_ts, policy_dt);
  const double end = positions.size() * policy_dt;
  if (!std::isfinite(elapsed) || !(elapsed < end)) {
    throw std::invalid_argument("Position suffix command has already expired");
  }

  PositionCurve result;
  result.start_ts = start_ts;
  result.times[result.count] = elapsed;
  result.positions[result.count++] = sample_raw(positions, origin, policy_dt, elapsed).q;
  for (std::size_t row = 0; row < positions.size(); ++row) {
    const double time = (row + 1) * policy_dt;
    if (time > elapsed) {
      result.times[result.count] = time;
      result.positions[result.count++] = positions[row];
    }
  }
  if (result.count < 3) {
    throw std::invalid_argument("Position suffix has fewer than two unexpired targets");
  }
  for (std::size_t k = 0; k + 1 < result.count; ++k) {
    const double duration = result.times[k + 1] - result.times[k];
    for (std::size_t joint = 0; joint < origin.size(); ++joint) {
      result.velocities[k][joint] =
          (result.positions[k + 1][joint] - result.positions[k][joint]) / duration;
    }
  }
  result.velocities[result.count - 1].fill(0.0);
  validate_curve(result);
  return result;
}

// Tea_mem/Piper-style temporal queue merging, with the FR3 action timestamps
// retained. The first future queue item is entirely old; linear old/new weights
// run to entirely new at the last overlap item. Adoption adds the current old
// position as an anchor so the queue replacement has no position step.
// Interpolation is piecewise linear. This does not claim velocity continuity.
//
// overlap_steps == 0 uses the old queue's common remaining rows. A short old
// queue is padded by holding its tail to min_overlap_steps, just as Piper's
// StreamActionBuffer does. Every original unexpired 15 Hz knot is retained;
// adopting a plan neither retimes its action rows nor extends its end.
inline PositionCurve blend_position_curve(
    const PositionCurve* previous,
    const std::vector<PositionTarget>& new_positions,
    double policy_dt,
    const PositionTarget& new_origin,
    double new_start_ts,
    double adoption_ts,
    const PositionTarget& fallback_q,
    const PositionTarget& fallback_dq,
    std::size_t overlap_steps = 0,
    std::size_t min_overlap_steps = 4) {
  using namespace position_curve_detail;
  if (new_positions.empty() || new_positions.size() > 50 ||
      !std::isfinite(policy_dt) || policy_dt <= 0.0 || policy_dt > 1.0 ||
      !std::isfinite(new_start_ts) || !std::isfinite(adoption_ts) ||
      adoption_ts < new_start_ts || min_overlap_steps == 0) {
    throw std::invalid_argument("Invalid position-curve command, time, or overlap");
  }
  finite_target(new_origin);
  finite_target(fallback_q);
  finite_target(fallback_dq);
  for (const auto& q : new_positions) finite_target(q);
  if (previous != nullptr && previous->count == 0) previous = nullptr;
  if (previous != nullptr) validate_curve(*previous);

  const double offset = adoption_ts - new_start_ts;
  const double end = static_cast<double>(new_positions.size()) * policy_dt;
  const double remaining = end - offset;
  if (!(remaining > 1e-10)) {
    throw std::invalid_argument("Position-curve command has already expired");
  }
  const double old_offset = previous == nullptr ? 0.0 : adoption_ts - previous->start_ts;
  PositionCurve result;
  result.start_ts = new_start_ts;
  // At most 50 original action-row knots plus one adoption anchor. Never add
  // a second interpolation clock or recursively retain prior plan objects.
  result.times[result.count++] = offset;
  for (std::size_t row = 0; row < new_positions.size(); ++row) {
    const double time = (row + 1) * policy_dt;
    if (time > offset + 1e-10) result.times[result.count++] = time;
  }
  const std::size_t future_count = result.count - 1;
  if (future_count < 2) {
    // Piper's L=1 case keeps its old single point, while a new terminal target
    // would require weight=1. Reject this nearly expired command instead of
    // silently changing that special case or replacing the active old plan.
    throw std::invalid_argument("Position-curve command has fewer than two unexpired targets");
  }
  std::size_t old_count = 0;
  if (previous != nullptr) {
    for (std::size_t k = 1; k < result.count; ++k) {
      const double old_time = old_offset + result.times[k] - offset;
      if (old_time <= previous->times[previous->count - 1] + 1e-10) ++old_count;
    }
  }
  const std::size_t desired_overlap = overlap_steps == 0 ? old_count : overlap_steps;
  const std::size_t overlap = std::min(future_count,
      std::max<std::size_t>(2, std::max(desired_overlap, min_overlap_steps)));
  result.blend_duration = result.times[overlap] - offset;

  const auto first = previous == nullptr ? PositionCurveSample{fallback_q, {}} :
      previous->sample(old_offset);
  result.positions[0] = first.q;
  for (std::size_t k = 1; k < result.count; ++k) {
    const double delta = result.times[k] - offset;
    const auto old = previous == nullptr ? PositionCurveSample{fallback_q, {}} :
        previous->sample(old_offset + delta);
    const auto next = sample_raw(new_positions, new_origin, policy_dt, result.times[k]);
    const std::size_t item = k - 1;
    const double weight = item < overlap ? static_cast<double>(item) / (overlap - 1) : 1.0;
    for (std::size_t j = 0; j < fallback_q.size(); ++j) {
      result.positions[k][j] = (1.0 - weight) * old.q[j] + weight * next.q[j];
    }
  }
  // The slopes describe the piecewise-linear result; they do not influence its
  // positions, and are not an additional smoothing/feedback controller.
  for (std::size_t k = 0; k + 1 < result.count; ++k) {
    const double gap = result.times[k + 1] - result.times[k];
    for (std::size_t j = 0; j < fallback_q.size(); ++j) {
      result.velocities[k][j] = (result.positions[k + 1][j] - result.positions[k][j]) / gap;
    }
  }
  result.velocities[result.count - 1].fill(0.0);
  validate_curve(result);
  return result;
}

}  // namespace fr3
