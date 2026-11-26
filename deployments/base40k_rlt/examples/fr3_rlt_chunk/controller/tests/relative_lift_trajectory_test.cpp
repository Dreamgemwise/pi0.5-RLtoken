#include "relative_lift_trajectory.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using fr3::lift::Pose;
using fr3::lift::Trajectory;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_invalid(Function function, const char* message) {
  bool rejected = false;
  try { function(); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, message);
}

Pose rotated_start() {
  // Tool Z points along base +X. Lifting must nevertheless change base Z only.
  return {0., 0., -1., 0.,
          0., 1., 0., 0.,
          1., 0., 0., 0.,
          .45, -.12, .10, 1.};
}

void base_z_only_and_continuous_endpoints() {
  const auto start = rotated_start();
  const Trajectory trajectory;
  require(trajectory.duration() == 8., "Default lift duration changed");
  double previous_z = start[14];
  double maximum_speed = 0.;
  for (int tick = 0; tick <= 10000; ++tick) {
    const double time = tick * .001;
    const auto pose = trajectory.sample(start, time);
    const auto scalar = trajectory.scalar(time);
    for (std::size_t index = 0; index < pose.size(); ++index)
      if (index != 14) require(pose[index] == start[index], "Lift changed X/Y, rotation or homogeneous row");
    require(pose[14] >= previous_z - 1e-15, "Lift moved down along base Z");
    require(pose[14] <= start[14] + fr3::lift::kHeight + 1e-15, "Lift overshot 5cm");
    require(std::abs(pose[14] - start[14] - scalar.position) < 3e-17,
            "Scalar displacement differs from pose translation");
    require(scalar.velocity >= 0., "Monotone lift acquired negative velocity");
    maximum_speed = std::max(maximum_speed, scalar.velocity);
    previous_z = pose[14];
  }
  for (double time : {0., 8., 9., 1000000.}) {
    const auto sample = trajectory.scalar(time);
    require(sample.velocity == 0. && sample.acceleration == 0. && sample.jerk == 0.,
            "Lift endpoint or hold has nonzero derivatives");
    require(sample.position == (time == 0. ? 0. : .05), "Lift endpoint displacement is wrong");
  }
  require(std::abs(maximum_speed - .013671875) < 1e-15, "Default lift peak speed is wrong");
  require(trajectory.sample(start, 0.) == start, "First lift command differs from initial pose");
  const auto end = trajectory.sample(start, 8.);
  require(std::abs(end[14] - start[14] - .05) < 2e-17, "Lift does not finish exactly 50mm above start");
  require(trajectory.sample(start, 20.) == end, "Lift hold does not keep its endpoint");
}

void scalar_derivatives_match_finite_differences() {
  const Trajectory trajectory(6.);
  constexpr double h = 1e-4;
  for (double t : {.2, 1., 2., 3., 4.5, 5.8}) {
    const auto before = trajectory.scalar(t - h), at = trajectory.scalar(t), after = trajectory.scalar(t + h);
    require(std::abs((after.position - before.position) / (2. * h) - at.velocity) < 1e-9,
            "Analytic lift velocity disagrees with displacement derivative");
    require(std::abs((after.velocity - before.velocity) / (2. * h) - at.acceleration) < 1e-9,
            "Analytic lift acceleration disagrees with velocity derivative");
    require(std::abs((after.acceleration - before.acceleration) / (2. * h) - at.jerk) < 1e-9,
            "Analytic lift jerk disagrees with acceleration derivative");
  }
}

void invalid_inputs_are_rejected() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  for (double duration : {-1., 0., 2.999, 60.001, nan, infinity})
    require_invalid([&] { Trajectory value(duration); }, "Invalid lift duration was accepted");
  require(Trajectory(3.).duration() == 3. && Trajectory(60.).duration() == 60., "Boundary durations were rejected");
  const Trajectory trajectory;
  for (double time : {-1., nan, infinity}) {
    require_invalid([&] { trajectory.scalar(time); }, "Invalid scalar time was accepted");
    require_invalid([&] { trajectory.sample(rotated_start(), time); }, "Invalid pose time was accepted");
  }
  const auto valid = rotated_start();
  for (std::size_t index = 0; index < 16; ++index) {
    auto bad = valid;
    bad[index] = nan;
    require_invalid([&] { trajectory.sample(bad, 1.); }, "Nonfinite pose element was accepted");
  }
  for (std::size_t index : {3U, 7U, 11U, 15U}) {
    auto bad = valid;
    bad[index] += .01;
    require_invalid([&] { trajectory.sample(bad, 1.); }, "Invalid homogeneous row was accepted");
  }
  auto scaled = valid; scaled[8] = 2.;
  require_invalid([&] { trajectory.sample(scaled, 1.); }, "Scaled rotation was accepted");
  auto skew = valid; skew[4] = .2;
  require_invalid([&] { trajectory.sample(skew, 1.); }, "Nonorthogonal rotation was accepted");
  auto reflection = valid;
  for (std::size_t row = 0; row < 3; ++row) reflection[row] *= -1.;
  require_invalid([&] { trajectory.sample(reflection, 1.); }, "Reflected rotation was accepted");
}
}  // namespace

int main() {
  try {
    base_z_only_and_continuous_endpoints();
    scalar_derivatives_match_finite_differences();
    invalid_inputs_are_rejected();
    std::cout << "Relative base-Z 5cm lift trajectory tests passed; no hardware or gripper access\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
