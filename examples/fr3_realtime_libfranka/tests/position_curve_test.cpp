#include "position_curve.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance, const std::string& message) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message + ": actual=" + std::to_string(actual) +
                             " expected=" + std::to_string(expected));
  }
}

template <typename F>
void rejects(F action, const std::string& message) {
  try { action(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error(message);
}

fr3::PositionTarget base() {
  return {{0.1, 0.1, 0.2, -2.2, 0.0, 2.2, 1.0}};
}

fr3::PositionTarget slope(double value) {
  fr3::PositionTarget result{};
  result[0] = value;
  result[5] = -value * 0.5;
  return result;
}

fr3::PositionCurve old_line(double start, double velocity = 0.04) {
  fr3::PositionCurve result;
  result.start_ts = start;
  result.count = 4;
  for (std::size_t k = 0; k < result.count; ++k) {
    result.times[k] = static_cast<double>(k);
    result.positions[k] = base();
    result.positions[k][0] += velocity * k;
    result.positions[k][5] -= velocity * k * 0.5;
    result.velocities[k] = slope(velocity);
  }
  result.velocities[result.count - 1].fill(0.0);
  return result;
}

std::vector<fr3::PositionTarget> new_line(double offset = 0.08, double dt = 1.0 / 15.0,
                                         std::size_t count = 50) {
  std::vector<fr3::PositionTarget> values(count, base());
  for (std::size_t k = 0; k < count; ++k) {
    values[k][0] += offset + (k + 1) * dt * 0.02;
    values[k][5] -= offset + (k + 1) * dt * 0.01;
  }
  return values;
}

void adoption_position_and_first_future_queue_item_are_old() {
  const auto previous = old_line(100.0);
  const double observation = 100.57;
  const double adoption = 100.72;
  const auto expected = previous.sample(adoption - previous.start_ts);
  auto origin = base();
  origin[0] -= 0.20;
  const auto curve = fr3::blend_position_curve(&previous, new_line(), 1.0 / 15.0,
      origin, observation, adoption, base(), {});
  close(curve.times[0], adoption - observation, 0.0, "Receipt knot must use actual delay");
  const auto current = curve.sample(adoption - curve.start_ts);
  const auto immediately_after = curve.sample(adoption - curve.start_ts + 1e-7);
  const auto next_old = previous.sample(observation + curve.times[1] - previous.start_ts);
  for (std::size_t j = 0; j < 7; ++j) {
    close(current.q[j], expected.q[j], 1e-13, "Position jumped at replacement");
    close(curve.positions[1][j], next_old.q[j], 1e-13,
          "The first pending queue item must be 100 percent old");
    close(immediately_after.q[j], expected.q[j] + current.dq[j] * 1e-7,
          1e-10, "First infinitesimal execution step is discontinuous");
  }
}

void future_items_follow_tea_linear_old_new_weights() {
  const auto previous = old_line(100.0);
  const auto targets = new_line(0.08, .1);
  const auto curve = fr3::blend_position_curve(&previous, targets, .1,
      base(), 100.1, 100.25, base(), {}, 4);
  check(curve.count == 50, "Expired first row must be skipped, with one adoption anchor added");
  for (std::size_t item = 0; item < 49; ++item) {
    const std::size_t k = item + 1;
    const auto old = previous.sample(100.1 + curve.times[k] - previous.start_ts);
    const auto& next = targets[item + 1];
    const double weight = item < 4 ? static_cast<double>(item) / 3.0 : 1.0;
    for (std::size_t j = 0; j < 7; ++j) {
      const double expected = (1 - weight) * old.q[j] + weight * next[j];
      close(curve.positions[k][j], expected, 1e-12,
            "Temporal merge differs from tea linspace(1,0,L) weights");
    }
  }
  close(curve.blend_duration, .5 - .15, 1e-12,
        "Blend duration must end at the last overlapping original row, not at an invented knot");
}

void interpolation_is_linear_and_terminal_target_holds() {
  const auto previous = old_line(100.0);
  const auto targets = new_line();
  const auto curve = fr3::blend_position_curve(&previous, targets, 1.0 / 15.0,
      base(), 100.4, 100.537, base(), {}, 7);
  for (std::size_t k = 1; k + 1 < curve.count; ++k) {
    const double epsilon = std::min(curve.times[k] - curve.times[k - 1],
                                     curve.times[k + 1] - curve.times[k]) * 1e-7;
    const auto left = curve.sample(curve.times[k] - epsilon);
    const auto at = curve.sample(curve.times[k]);
    const auto right = curve.sample(curve.times[k] + epsilon);
    for (std::size_t j = 0; j < 7; ++j) {
      close(left.q[j], at.q[j], 1e-7, "Left position discontinuity at knot");
      close(right.q[j], at.q[j], 1e-7, "Right position discontinuity at knot");
    }
  }
  for (std::size_t k = 0; k + 1 < curve.count; ++k) {
    const double midpoint = .5 * (curve.times[k] + curve.times[k + 1]);
    const auto sample = curve.sample(midpoint);
    for (std::size_t j = 0; j < 7; ++j) {
      close(sample.q[j], .5 * (curve.positions[k][j] + curve.positions[k + 1][j]),
            1e-12, "Position sampling is not linear between queue items");
      close(sample.dq[j], (curve.positions[k + 1][j] - curve.positions[k][j]) /
            (curve.times[k + 1] - curve.times[k]), 1e-12,
            "Reported velocity is not the linear segment slope");
    }
  }
  const double end = targets.size() / 15.0;
  const auto hold = curve.sample(end + 10.0);
  const auto at = curve.sample(end);
  for (std::size_t j = 0; j < 7; ++j) {
    close(hold.q[j], targets.back()[j], 0.0, "Terminal position changed after horizon");
    close(at.dq[j], 0.0, 0.0, "Terminal velocity must be zero");
    close(hold.dq[j], 0.0, 0.0, "Hold must not extrapolate velocity");
  }
}

void first_plan_and_finished_previous_start_without_position_step() {
  const auto previous = old_line(100.0);
  const auto targets = new_line();
  const auto first = fr3::blend_position_curve(nullptr, targets, 1.0 / 15.0,
      base(), 100.0, 100.12, base(), {});
  const auto begin = first.sample(0.12);
  for (std::size_t j = 0; j < 7; ++j) {
    close(begin.q[j], base()[j], 1e-13, "First model plan must enter from current fallback position");
    close(begin.dq[j], 0.0, 1e-12, "First model plan must preserve fallback hold velocity");
  }
  close(first.blend_duration, 5.0 / 15.0 - .12, 1e-12,
        "First plan should overlap its first four future queue items");
  const auto finished = fr3::blend_position_curve(&previous, targets, 1.0 / 15.0,
      base(), 104.0, 104.12, base(), {});
  close(finished.positions[0][0], previous.positions[previous.count - 1][0], 0.0,
        "Finished previous curve must keep its held endpoint at replacement");
  close(finished.blend_duration, 5.0 / 15.0 - .12, 1e-12,
        "Holding previous should use four padded queue items");

  const auto moving = fr3::blend_position_curve(nullptr, targets, 1.0 / 15.0,
      base(), 100.0, 100.12, base(), slope(0.04));
  const auto moving_start = moving.sample(moving.times[0]);
  close(moving_start.dq[0], 0, 1e-12,
        "Piper-style seed queue holds fallback position, without invented velocity extrapolation");
  const auto after = moving.sample(moving.times[0] + 1e-7);
  close(after.q[0], base()[0], 1e-10, "Seeded old queue must keep its held position");
}

void original_row_timestamps_and_end_are_preserved() {
  const auto previous = old_line(100.0);
  for (double latency : {0.0, 0.02, 0.066666 - 1e-6, 0.133333, 0.15, 0.333, 3.20}) {
    const auto curve = fr3::blend_position_curve(&previous, new_line(), 1.0 / 15.0,
        base(), 100.0, 100.0 + latency, base(), {});
    close(curve.times[curve.count - 1], 50.0 / 15.0, 1e-13,
          "Adoption delay must not shift the horizon endpoint");
    check(curve.count <= 51, "Knot count should remain bounded by action rows plus one adoption anchor");
    for (std::size_t row = 0; row < 50; ++row) {
      const double when = (row + 1) / 15.0;
      if (when <= curve.times[0] + 1e-10) continue;
      bool found = false;
      for (std::size_t k = 0; k < curve.count; ++k) found |= std::abs(curve.times[k] - when) < 1e-10;
      check(found, "A future original 15 Hz knot was dropped or retimed");
    }
  }
}

void repeated_replans_and_epoch_clocks_remain_position_continuous() {
  const double epoch = 1794457656.0;
  auto curve = old_line(epoch);
  for (std::size_t iteration = 1; iteration <= 500; ++iteration) {
    const double adoption = epoch + iteration / 3.0;
    const double observation = adoption - 0.10 - 0.04 * (iteration % 5) / 5.0;
    const auto prior = curve.sample(adoption - curve.start_ts);
    auto incoming = new_line((iteration % 2 == 0 ? 1 : -1) * 0.08);
    const auto replacement = fr3::blend_position_curve(&curve, incoming, 1.0 / 15.0,
        base(), observation, adoption, base(), {});
    const auto at = replacement.sample(adoption - replacement.start_ts);
    for (std::size_t j = 0; j < 7; ++j) {
      close(at.q[j], prior.q[j], 1e-10, "Repeated replacement accumulated a position jump");
    }
    check(replacement.count <= 51, "Repeated replans grew an unbounded curve");
    curve = replacement;
  }
  const double final = curve.times[curve.count - 1];
  const auto one = curve.sample(final);
  for (int tick = 0; tick < 1000; ++tick) (void)curve.sample(curve.times[0] + (final - curve.times[0]) * tick / 1000.0);
  const auto many = curve.sample(final);
  check(one.q == many.q && one.dq == many.dq, "Sampling must not depend on servo tick partition");
}

void piecewise_linear_queue_does_not_claim_velocity_continuity() {
  const auto previous = old_line(100.0, 0.0);
  const auto curve = fr3::blend_position_curve(&previous, new_line(0.2, .1), .1,
      base(), 100.0, 100.15, base(), {}, 4);
  const double knot = curve.times[1];
  const auto left = curve.sample(knot - 1e-8);
  const auto right = curve.sample(knot + 1e-8);
  check(std::abs(left.dq[0] - right.dq[0]) > .1,
        "This reference queue should demonstrate that linear merging is not a C1 guarantee");
  close(left.q[0], right.q[0], 1e-7, "Linear queue merge must still be position continuous");
}

void suffix_honors_new_targets_without_an_old_goal_anchor() {
  const auto targets = new_line(.08, .1);
  const auto curve = fr3::make_position_suffix_curve(targets, .1, base(), 100., 100.15);
  close(curve.start_ts, 100., 0., "Suffix must retain the original observation timestamp");
  close(curve.times[0], .15, 1e-13, "Suffix adoption phase was restarted");
  close(curve.blend_duration, 0., 0., "Direct suffix must not report an averaging interval");
  check(curve.count == 50, "Expected one adoption sample and 49 unexpired targets");
  close(curve.positions[0][0], base()[0] + .08 + .15*.02, 1e-12,
        "Adoption sample must come from the new curve, not the old goal or a hold anchor");
  for (std::size_t k = 1; k < curve.count; ++k) {
    close(curve.times[k], (k + 1)*.1, 1e-12, "Suffix changed a surviving target's deadline");
    check(curve.positions[k] == targets[k], "A surviving target was averaged or replaced");
  }
  for (const double when : {.151, .163, .199, .2, .237, 1.537, 4.999}) {
    const auto sample = curve.sample(when);
    close(sample.q[0], base()[0] + .08 + when*.02, 1e-12,
          "Suffix must sample the original raw line without a boundary blend");
    close(sample.q[5], base()[5] - .08 - when*.01, 1e-12,
          "Suffix interpolation changed another joint");
  }
  const auto held = curve.sample(20.);
  check(held.q == targets.back(), "Suffix end must keep the new endpoint");
  check(held.dq == fr3::PositionTarget{}, "Suffix end must not extrapolate velocity");
}

void suffix_epoch_boundaries_drop_exactly_expired_knots() {
  const double epoch = 1794559573.5443139;
  const double dt = 1./15.;
  const auto targets = new_line(.02, dt);
  for (const std::size_t expired : {0U, 1U, 2U, 7U, 13U, 29U, 48U}) {
    const double adoption = epoch + expired*dt;
    const auto curve = fr3::make_position_suffix_curve(targets, dt, base(), epoch, adoption);
    close(curve.times[0], expired*dt, 0., "Epoch subtraction changed an exact row boundary");
    check(curve.count == 1 + targets.size() - expired,
          "Exact deadline was replayed or an unexpired target was skipped");
    for (std::size_t k=1; k<curve.count; ++k) {
      close(curve.times[k], (expired+k)*dt, 0., "Original suffix knot was retimed");
      check(curve.positions[k] == targets[expired+k-1], "Suffix target is not the received target");
    }
    if (expired) check(curve.positions[0] == targets[expired-1], "Boundary anchor differs from new knot");
  }
  const double boundary = epoch + 7*dt;
  const auto before = fr3::make_position_suffix_curve(targets, dt, base(), epoch, boundary - 1e-5);
  const auto after = fr3::make_position_suffix_curve(targets, dt, base(), epoch, boundary + 1e-5);
  check(before.count == 1+50-6 && after.count == 1+50-7,
        "Adoption on either side of a deadline must preserve the correct unexpired set");
}

void repeated_suffix_switches_do_not_retain_previous_targets() {
  const double epoch = 1794559573.;
  for (std::size_t k=1; k<=500; ++k) {
    const double observation = epoch + k/3.;
    const double adoption = observation + .12 + .003*(k%7);
    const auto targets = new_line(k%2 ? .08 : -.07);
    const auto curve = fr3::make_position_suffix_curve(targets, 1./15., base(), observation, adoption);
    check(curve.count <= 51 && curve.blend_duration == 0., "Suffix grew or acquired an old-plan blend");
    close(curve.times[curve.count-1], 50./15., 1e-13, "Repeated switching extended the horizon");
    for (std::size_t point=1; point<curve.count; ++point) {
      const auto row = static_cast<std::size_t>(std::llround(curve.times[point]*15.))-1;
      check(curve.positions[point] == targets[row], "Repeated switch retained a previous proposal");
    }
  }
}

void invalid_or_nearly_expired_suffixes_are_rejected() {
  const auto targets = new_line();
  rejects([&] { fr3::make_position_suffix_curve({}, .1, base(), 100., 100.); }, "Empty suffix accepted");
  rejects([&] { fr3::make_position_suffix_curve(new_line(0,.1,51), .1, base(), 100., 100.); }, "Oversized suffix accepted");
  rejects([&] { fr3::make_position_suffix_curve(targets, 0., base(), 100., 100.); }, "Zero suffix dt accepted");
  rejects([&] { fr3::make_position_suffix_curve(targets, .1, base(), 100., 99.); }, "Future-dated suffix accepted");
  rejects([&] { fr3::make_position_suffix_curve(targets, .1, base(), 100., 105.); }, "Expired suffix accepted");
  rejects([&] { fr3::make_position_suffix_curve(targets, .1, base(), 100., 104.95); }, "One-future-target suffix accepted");
  auto bad = targets;
  bad[7][0] = std::numeric_limits<double>::infinity();
  rejects([&] { fr3::make_position_suffix_curve(bad, .1, base(), 100., 100.); }, "Infinite suffix target accepted");
}

void malformed_values_and_expired_horizons_are_rejected() {
  const auto targets = new_line();
  rejects([&] { fr3::blend_position_curve(nullptr, {}, .1, base(), 100, 100, base(), {}); }, "Empty chunk accepted");
  rejects([&] { fr3::blend_position_curve(nullptr, new_line(0, .1, 51), .1, base(), 100, 100, base(), {}); }, "Oversized chunk accepted");
  rejects([&] { fr3::blend_position_curve(nullptr, targets, 0, base(), 100, 100, base(), {}); }, "Zero dt accepted");
  rejects([&] { fr3::blend_position_curve(nullptr, targets, .1, base(), 100, 99, base(), {}); }, "Adoption before observation accepted");
  rejects([&] { fr3::blend_position_curve(nullptr, targets, .1, base(), 100, 105, base(), {}); }, "Fully expired chunk accepted");
  rejects([&] { fr3::blend_position_curve(nullptr, targets, .1, base(), 100, 104.95, base(), {}); },
          "A chunk with only one future target must be rejected rather than change Piper's L=1 rule");
  auto malformed = targets;
  malformed[0][2] = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { fr3::blend_position_curve(nullptr, malformed, .1, base(), 100, 100, base(), {}); }, "NaN action accepted");
  auto invalid_previous = old_line(100);
  invalid_previous.velocities[0][0] = std::numeric_limits<double>::infinity();
  rejects([&] { fr3::blend_position_curve(&invalid_previous, targets, .1, base(), 100, 100.1, base(), {}); }, "Infinite previous slope accepted");
  fr3::PositionCurve empty;
  rejects([&] { empty.sample(0); }, "Empty curve sampled");
}

}  // namespace

int main() {
  try {
    adoption_position_and_first_future_queue_item_are_old();
    future_items_follow_tea_linear_old_new_weights();
    interpolation_is_linear_and_terminal_target_holds();
    first_plan_and_finished_previous_start_without_position_step();
    original_row_timestamps_and_end_are_preserved();
    repeated_replans_and_epoch_clocks_remain_position_continuous();
    piecewise_linear_queue_does_not_claim_velocity_continuity();
    suffix_honors_new_targets_without_an_old_goal_anchor();
    suffix_epoch_boundaries_drop_exactly_expired_knots();
    repeated_suffix_switches_do_not_retain_previous_targets();
    invalid_or_nearly_expired_suffixes_are_rejected();
    malformed_values_and_expired_horizons_are_rejected();
    std::cout << "Time-aligned Piper temporal queue tests passed\n";
  } catch (const std::exception& error) {
    std::cerr << "Position curve test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
