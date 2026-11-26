#include "joint_position_limiter.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using Limiter = fr3::JointPositionLimiter;
using Array = Limiter::JointArray;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void near(double value, double expected, double tolerance, const std::string& message) {
  require(std::abs(value - expected) <= tolerance,
          message + ": got " + std::to_string(value) + ", expected " + std::to_string(expected));
}

Array constant(double value) {
  Array result{};
  result.fill(value);
  return result;
}

Array initial() { return {{0.1, 0.2, 0.3, -2.2, 0.1, 2.2, 1.1}}; }

struct Bounds {
  Array upper = constant(0.3);
  Array lower = constant(-0.3);
  Array acceleration = constant(2.0);
  Array jerk = constant(200.0);
};

void advance_checked(Limiter& limiter, const Array& target, const Bounds& bounds,
                     bool brake = false) {
  const auto previous_position = limiter.position();
  const auto previous_velocity = limiter.velocity();
  const auto previous_acceleration = limiter.acceleration();
  const auto& next = brake
      ? limiter.brake(bounds.upper, bounds.lower, bounds.acceleration, bounds.jerk)
      : limiter.update(target, bounds.upper, bounds.lower, bounds.acceleration, bounds.jerk);
  for (std::size_t i = 0; i < next.size(); ++i) {
    const double velocity = (next[i] - previous_position[i]) / Limiter::kDt;
    const double acceleration = (velocity - previous_velocity[i]) / Limiter::kDt;
    const double jerk = (acceleration - previous_acceleration[i]) / Limiter::kDt;
    near(limiter.velocity()[i], velocity, 1e-12, "Stored velocity differs from sent position history");
    near(limiter.acceleration()[i], acceleration, 1e-9, "Stored acceleration differs from sent velocity history");
    require(velocity <= bounds.upper[i] + 1e-8 && velocity >= bounds.lower[i] - 1e-8,
            "Sent position history violates velocity limit");
    require(std::abs(acceleration) <= bounds.acceleration[i] + 1e-6,
            "Sent position history violates acceleration limit");
    require(std::abs(jerk) <= bounds.jerk[i] + 0.002,
            "Sent position history violates jerk limit: " + std::to_string(jerk));
  }
}

void long_target_pulses_and_reversals_respect_limits() {
  Limiter limiter;
  limiter.reset(initial());
  Bounds bounds;
  double worst_position_error = 0.0;
  double final_second_min = std::numeric_limits<double>::infinity();
  double final_second_max = -std::numeric_limits<double>::infinity();
  for (int tick = 0; tick < 16000; ++tick) {
    auto target = initial();
    const double displacement = tick < 2000 ? 0.22 : tick < 4000 ? -0.18 :
                                tick < 6000 ? 0.12 : 0.0;
    for (std::size_t i = 0; i < target.size(); ++i) {
      target[i] += (i % 2 ? -1.0 : 1.0) * displacement;
    }
    advance_checked(limiter, target, bounds);
    for (std::size_t i = 0; i < target.size(); ++i) {
      worst_position_error = std::max(worst_position_error, std::abs(limiter.position()[i] - target[i]));
    }
    if (tick >= 15000) {
      final_second_min = std::min(final_second_min, limiter.position()[0]);
      final_second_max = std::max(final_second_max, limiter.position()[0]);
    }
  }
  require(worst_position_error > 0.05, "Pulse scenario did not exercise derivative limiting");
  // The actual libfranka limiter can continue overshooting a discontinuous
  // position target despite respecting all derivative bounds. This stress
  // test verifies bounds and coherent history only, not step convergence.
  // Do not disguise that limitation by adding another damping filter here.
  std::cout << "Discontinuous step stress: final-second position span="
            << final_second_max - final_second_min
            << " rad (bounds check only; arbitrary step convergence is not promised)\n";
}

void executable_smooth_target_finishes_at_held_endpoint() {
  Limiter limiter;
  limiter.reset(initial());
  Bounds bounds;
  for (int tick = 0; tick < 7000; ++tick) {
    const double u = std::min(1.0, (tick + 1) * Limiter::kDt / 3.0);
    const double blend = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
    auto target = initial();
    for (std::size_t i = 0; i < target.size(); ++i) {
      target[i] += (i % 2 ? -1.0 : 1.0) * 0.2 * blend;
    }
    advance_checked(limiter, target, bounds);
  }
  for (std::size_t i = 0; i < initial().size(); ++i) {
    const double expected = initial()[i] + (i % 2 ? -1.0 : 1.0) * 0.2;
    near(limiter.position()[i], expected, 1e-9, "Feasible smooth final held target did not converge");
    near(limiter.velocity()[i], 0.0, 1e-9, "Feasible held target has residual velocity");
    near(limiter.acceleration()[i], 0.0, 1e-6, "Feasible held target has residual acceleration");
  }
}

void nonzero_initial_derivatives_and_chunk_changes_keep_history() {
  Limiter limiter;
  Array velocity = constant(0.08);
  Array acceleration = constant(0.2);
  limiter.reset(initial(), velocity, acceleration);
  Bounds bounds;
  for (int tick = 0; tick < 1000; ++tick) {
    auto target = initial();
    // Imitate replacement chunks every 7 ms without ever resetting the limiter.
    target[0] += ((tick / 7) % 2 == 0) ? 0.15 : -0.15;
    target[1] -= 0.05;
    advance_checked(limiter, target, bounds);
  }
}

void output_matches_one_unmodified_libfranka_limit_call() {
  Limiter limiter;
  limiter.reset(initial(), constant(0.08), constant(0.2));
  Bounds bounds;
  for (int tick = 0; tick < 2000; ++tick) {
    auto target = initial();
    target[0] += tick % 13 < 6 ? 0.15 : -0.15;
    target[3] += 0.03;
    const auto expected = franka::limitRate(bounds.upper, bounds.lower, bounds.acceleration,
                                           bounds.jerk, target, limiter.position(),
                                           limiter.velocity(), limiter.acceleration());
    const auto actual = limiter.update(target, bounds.upper, bounds.lower,
                                       bounds.acceleration, bounds.jerk);
    for (std::size_t i = 0; i < actual.size(); ++i) {
      near(actual[i], expected[i], 0.0, "Additional filtering altered the single limiter output");
    }
  }
}

void explicit_brake_stops_with_coherent_history_and_holds() {
  Limiter limiter;
  const Array velocity{{0.2, -0.16, 0.08, 0.1, -0.05, 0.03, -0.12}};
  const Array acceleration{{0.3, -0.2, 0.4, -0.1, 0.2, -0.1, 0.3}};
  limiter.reset(initial(), velocity, acceleration);
  Bounds bounds;
  double final_second_min = std::numeric_limits<double>::infinity();
  double final_second_max = -std::numeric_limits<double>::infinity();
  for (int tick = 0; tick < 5000; ++tick) {
    advance_checked(limiter, {}, bounds, true);
    if (tick >= 4000) {
      final_second_min = std::min(final_second_min, limiter.position()[0]);
      final_second_max = std::max(final_second_max, limiter.position()[0]);
    }
  }
  double maximum_displacement = 0.0;
  for (std::size_t i = 0; i < initial().size(); ++i) {
    near(limiter.velocity()[i], 0.0, 1e-9, "Explicit braking did not reach zero reference velocity");
    near(limiter.acceleration()[i], 0.0, 1e-6, "Explicit braking did not settle acceleration");
    maximum_displacement = std::max(maximum_displacement, std::abs(limiter.position()[i] - initial()[i]));
  }
  require(maximum_displacement > 0.001 && maximum_displacement < 0.05,
          "Braking unexpectedly reset the position or traveled excessively");
  require(final_second_max - final_second_min < 1e-9, "Explicit stop left residual position oscillation");
  std::cout << "Explicit brake: maximum reference displacement=" << maximum_displacement
            << " rad; final-second span=" << final_second_max - final_second_min << " rad\n";
}

template <class Function>
void invalid(Function&& call, const std::string& message) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(message);
}

void malformed_values_do_not_poison_history() {
  Limiter limiter;
  Bounds bounds;
  bool rejected = false;
  try {
    limiter.update(initial(), bounds.upper, bounds.lower, bounds.acceleration, bounds.jerk);
  } catch (const std::logic_error&) {
    rejected = true;
  }
  require(rejected, "Uninitialized limiter accepted a target");
  limiter.reset(initial());
  const auto saved = limiter.position();
  auto invalid_array = initial();
  invalid_array[2] = std::numeric_limits<double>::quiet_NaN();
  invalid([&] { limiter.reset(invalid_array); }, "Nonfinite reset position was accepted");
  invalid([&] { limiter.reset(saved, invalid_array); }, "Nonfinite reset velocity was accepted");
  invalid([&] { limiter.reset(saved, {}, invalid_array); }, "Nonfinite reset acceleration was accepted");
  invalid([&] { limiter.update(invalid_array, bounds.upper, bounds.lower, bounds.acceleration, bounds.jerk); },
          "Nonfinite target was accepted");
  invalid([&] { limiter.update(saved, invalid_array, bounds.lower, bounds.acceleration, bounds.jerk); },
          "Nonfinite bounds were accepted");
  invalid([&] { limiter.update(saved, bounds.upper, bounds.lower, constant(0), bounds.jerk); },
          "Nonpositive acceleration bound was accepted");
  invalid([&] { limiter.update(saved, constant(-1), bounds.lower, bounds.acceleration, bounds.jerk); },
          "Negative upper velocity bound was accepted");
  require(limiter.position() == saved, "Rejected input changed limiter history");
  advance_checked(limiter, saved, bounds);
  invalid([&] { limiter.brake(bounds.upper, bounds.lower, bounds.acceleration, constant(-1)); },
          "Invalid brake jerk limit was accepted");
}

}  // namespace

int main() {
  try {
    long_target_pulses_and_reversals_respect_limits();
    executable_smooth_target_finishes_at_held_endpoint();
    nonzero_initial_derivatives_and_chunk_changes_keep_history();
    output_matches_one_unmodified_libfranka_limit_call();
    explicit_brake_stops_with_coherent_history_and_holds();
    malformed_values_do_not_poison_history();
    std::cout << "Joint position limiter history tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Joint position limiter test failed: " << error.what() << '\n';
    return 1;
  }
}
