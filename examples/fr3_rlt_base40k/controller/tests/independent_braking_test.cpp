#include "joint_position_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using Reference = fr3::JointPositionReference;
using Array = Reference::JointArray;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
Array filled(double value) { Array a{}; a.fill(value); return a; }
Array initial() { return {.1, .2, .3, -2.2, .1, 2.2, 1.1}; }
Reference::Limits limits() {
  return {filled(.6), filled(-.6), filled(1.), filled(200.), filled(-4.), filled(4.)};
}

// A locally constant-acceleration interval immediately before the snapshot
// provides compatible discrete position-difference history without altering
// the continuous q/v/a from the recorded numerical failure.
Reference::State compatible_state(const Array& q, const Array& v, const Array& a) {
  Reference::State state;
  state.initialized = true;
  state.position = q;
  state.velocity = v;
  state.acceleration = a;
  state.discrete_acceleration = a;
  for (std::size_t j = 0; j < 7; ++j)
    state.discrete_velocity[j] = v[j] - .5 * Reference::kDt * a[j];
  return state;
}

bool same_state(const Reference::State& a, const Reference::State& b) {
  return a.initialized == b.initialized && a.position == b.position &&
      a.velocity == b.velocity && a.acceleration == b.acceleration &&
      a.discrete_velocity == b.discrete_velocity &&
      a.discrete_acceleration == b.discrete_acceleration;
}

void require_held(const Reference& reference) {
  for (std::size_t j = 0; j < 7; ++j) {
    require(std::abs(reference.velocity()[j]) < 1e-9, "Brake left continuous velocity");
    require(std::abs(reference.acceleration()[j]) < 1e-8, "Brake left acceleration");
    require(std::abs(reference.discrete_velocity()[j]) < 1e-9, "Brake left discrete velocity");
  }
}

void recorded_near_stop_state_converges() {
  // Seed 5.20047 s / action_seq 16 from the Joint recorded-plan prediction
  // sweep. Ruckig 0.9.2 Time-synchronized velocity planning returned -111 for
  // this mixed-scale state. Do not assert that all future Ruckig versions fail.
  const Array q{.1798478021758863, .1942913338083096, .1569479956764085,
      -2.214279715762694, -.09149142648161337, 2.280535845296587, 1.348234827770607};
  const Array v{.0009769093333789496, .0009769093334585752, .0009769093372154333,
      .0009769093333789631, -.0009769093373525987, -.0006251502077147929,
      .0009769093364313476};
  const Array a{-.6251106069632831, -.6251106069887564, -.625110603230947,
      -.6251106069632872, .6251106030340866, .09447785642867484, -.6251106039108913};
  auto b = limits();
  b.upper_velocity = {.5238, .5238, .5238, .5238, 1.0518, .8358, 1.0518};
  b.lower_velocity = {-.5238, -.5238, -.5238, -.4563481773306531 / .999999,
      -1.0518, -.8046883151029247 / .999999, -1.0518};
  b.max_acceleration.fill(.9999);
  b.max_jerk.fill(199.99996);
  Reference reference;
  reference.restore(compatible_state(q, v, a));
  Array settled{};
  for (int tick = 0; tick < 2000; ++tick) {
    reference.brake(b);
    if (tick == 999) settled = reference.position();
    if (tick >= 1000)
      for (std::size_t j = 0; j < 7; ++j)
        require(std::abs(reference.position()[j] - settled[j]) < 1e-10,
            "Recorded near-stop state did not hold after settling");
  }
  require_held(reference);
  std::cout << "Recorded near-stop velocity-planning regression: converged and held\n";
}

void mixed_scale_axes_stop_independently_and_hold() {
  const auto b = limits();
  Reference reference;
  reference.restore(compatible_state(initial(),
      {.15, -.07, .001, -.00001, 0., .2, -.0001},
      {.3, -.25, -.08, .02, 0., .1, -.04}));
  std::array<int, 7> stopped_at;
  stopped_at.fill(-1);
  Array stopped_position{};
  for (int tick = 0; tick < 2000; ++tick) {
    reference.brake(b);
    for (std::size_t j = 0; j < 7; ++j) {
      const bool quiet = std::abs(reference.velocity()[j]) < 1e-10 &&
          std::abs(reference.acceleration()[j]) < 1e-9;
      if (quiet && stopped_at[j] < 0) {
        stopped_at[j] = tick;
        stopped_position[j] = reference.position()[j];
      }
      if (stopped_at[j] >= 0) {
        require(quiet, "An already stopped axis resumed motion while another axis braked");
        require(std::abs(reference.position()[j] - stopped_position[j]) < 1e-10,
            "An independently stopped axis drifted");
      }
    }
  }
  require_held(reference);
  for (int tick : stopped_at) require(tick >= 0, "Mixed-scale axis failed to stop");
  require(stopped_at[4] == 0, "Initially stationary axis did not remain stationary");
  require(stopped_at[2] < stopped_at[5], "Small-velocity axis did not stop before large-velocity axis");
  std::cout << "Independent stop ticks:";
  for (int tick : stopped_at) std::cout << ' ' << tick;
  std::cout << '\n';
}

void low_jerk_moving_endpoint_predicts_exactly() {
  fr3::PositionCurve curve;
  curve.count = 51;
  const auto start = initial();
  for (std::size_t row = 0; row < curve.count; ++row) {
    const double t = row / 15.;
    curve.times[row] = t;
    for (std::size_t j = 0; j < 7; ++j)
      curve.positions[row][j] = start[j] + (j % 2 ? 1. : -1.) * .15 * std::min(t, 3.);
  }
  const auto b = limits();
  Reference actual;
  actual.reset(start);
  for (int tick = 1; tick <= 2800; ++tick) actual.step(curve, tick * Reference::kDt, b);
  Reference prediction(actual.config());
  prediction.restore(actual.state());
  for (int tick = 2801; tick <= 7000; ++tick) {
    const double t = tick * Reference::kDt;
    actual.step(curve, t, b);
    prediction.step(curve, t, b);
    require(same_state(actual.state(), prediction.state()),
        "Low-jerk endpoint prediction diverged from outgoing reference history");
  }
  require_held(actual);
  for (std::size_t j = 0; j < 7; ++j)
    require(std::abs(actual.position()[j] - curve.positions[curve.count - 1][j]) < 1e-9,
        "Low-jerk moving endpoint failed to converge");
}

fr3::PositionCurve held_target(const Array& q) {
  fr3::PositionCurve curve;
  curve.count = 2;
  curve.times[1] = 5.;
  curve.positions[0] = q;
  curve.positions[1] = q;
  return curve;
}

void exact_and_roundoff_targets_use_continuous_braking_history() {
  // First baseline prediction failure after independent-braking correction:
  // q error 3.89e-14 rad, residual v/a near machine precision, Position -111.
  const Array q{.07833327353000641, .3181464374065788, .119050607085228,
      -2.34673810005188, -.08608413487672806, 2.425835371017456, 1.285791873931885};
  const Array v{2.968374538948295e-20, 1.199453372092286e-21, 7.701493952862321e-21,
      1.8388000848642e-18, 5.642228887634697e-20, -2.356982806036669e-20,
      6.24919614176774e-20};
  const Array a{0., -5.637851296924623e-17, 0., -3.196228004487267e-16,
      5.490991665738488e-17, 0., -1.573998974235304e-17};
  auto b = limits();
  b.upper_velocity = {.5238, .5118425632374113 / .999999, .5238, .5238,
      1.0518, .8358, 1.0518};
  b.lower_velocity = {-.5238, -.5238, -.5238, -.4135461515949654 / .999999,
      -1.0518, -.8358, -1.0518};
  b.max_acceleration.fill(1.9998);
  b.max_jerk.fill(999.9998);
  for (const bool roundoff_target : {false, true}) {
    auto target = q;
    if (roundoff_target) target[1] = .3181464374065399;
    Reference step_reference, brake_reference;
    const auto state = compatible_state(q, v, a);
    step_reference.restore(state);
    brake_reference.restore(state);
    const auto curve = held_target(target);
    for (int tick = 0; tick < 2000; ++tick) {
      step_reference.step(curve, tick * Reference::kDt, b);
      brake_reference.brake(b);
      require(same_state(step_reference.state(), brake_reference.state()),
          "Stationary numerical residual reset state instead of committing bounded braking");
      for (std::size_t j = 0; j < 7; ++j)
        require(std::abs(step_reference.position()[j] - target[j]) <= 1e-12,
            "Stationary numerical residual accumulated position drift");
    }
    require_held(step_reference);
  }
}

void real_small_targets_are_still_tracked() {
  const auto q = initial();
  auto target = q;
  for (std::size_t j = 0; j < 7; ++j) target[j] += (j % 2 ? 1. : -1.) * 1e-7;
  const auto curve = held_target(target);
  Reference reference;
  reference.reset(q);
  const auto b = limits();
  for (int tick = 0; tick < 2000; ++tick)
    reference.step(curve, tick * Reference::kDt, b);
  for (std::size_t j = 0; j < 7; ++j) {
    require(std::abs(reference.position()[j] - q[j]) > .5e-7,
        "Numerical hold swallowed a real small target");
    require(std::abs(reference.position()[j] - target[j]) <= 2e-12,
        "Real small target failed to converge");
  }
  require_held(reference);
}

void infeasible_bounds_reject_without_mutating_history() {
  Reference reference;
  reference.restore(compatible_state(initial(), filled(.2), filled(0.)));
  const auto before = reference.state();
  auto b = limits();
  b.upper_velocity.fill(.1);
  bool rejected = false;
  try { reference.brake(b); }
  catch (const std::runtime_error&) { rejected = true; }
  require(rejected, "Infeasible velocity-limit shrink was accepted");
  require(same_state(reference.state(), before), "Failed brake changed outgoing reference history");

  b = limits();
  b.upper_position[0] = before.position[0] + 1e-6;
  rejected = false;
  try { reference.brake(b); }
  catch (const std::runtime_error&) { rejected = true; }
  require(rejected, "Brake incapable of remaining within joint position limits was accepted");
  require(same_state(reference.state(), before), "Position-unsafe brake changed reference history");
}
}  // namespace

int main() {
  try {
    recorded_near_stop_state_converges();
    mixed_scale_axes_stop_independently_and_hold();
    low_jerk_moving_endpoint_predicts_exactly();
    exact_and_roundoff_targets_use_continuous_braking_history();
    real_small_targets_are_still_tracked();
    infeasible_bounds_reject_without_mutating_history();
    std::cout << "Independent braking regressions passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
