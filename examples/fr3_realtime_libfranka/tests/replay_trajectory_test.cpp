#include "replay_trajectory.hpp"

#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace fr3::replay;
constexpr Joints kStart{{0.0, -0.7, 0.0, -2.3, 0.0, 1.6, 0.8}};

void check(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}
void near(double a, double b, double tolerance, const std::string& message) {
  if (!std::isfinite(a) || std::abs(a - b) > tolerance) {
    throw std::runtime_error(message + ": got " + std::to_string(a) + ", expected " + std::to_string(b));
  }
}
template <typename F> void rejects(F function, const std::string& message) {
  try { function(); }
  catch (const std::invalid_argument&) { return; }
  throw std::runtime_error(message);
}
std::vector<Waypoint> fixture() {
  std::vector<Waypoint> rows;
  for (std::size_t i = 0; i < 5; ++i) {
    auto q = kStart;
    q[0] += 0.05 * i; q[6] -= 0.01 * i;
    rows.push_back({0.5 * i, q, i < 2 ? 0.0 : 0.9375});
  }
  return rows;
}

std::string csv_fixture() {
  std::ostringstream text;
  text << kCsvHeader << '\n';
  for (const auto& row : fixture()) {
    text << row.time_s;
    for (double q : row.q) text << ',' << q;
    text << ',' << row.gripper_closed << '\n';
  }
  return text.str();
}

void csv_validation() {
  std::istringstream input(csv_fixture());
  const auto rows = read_csv(input);
  check(rows.size() == 5, "CSV did not preserve row count");
  near(rows[2].q[6], 0.78, 1e-12, "CSV applied a model joint-7 offset");
  auto reject_text = [](const std::string& text) {
    std::istringstream stream(text); read_csv(stream);
  };
  rejects([&] { reject_text(""); }, "Empty CSV was accepted");
  rejects([&] { reject_text("bad,header\n"); }, "Wrong header was accepted");
  rejects([&] { reject_text(std::string(kCsvHeader) + "\n0,0,-.7,0,-2.3,0,1.6,.8,0\n"); }, "Single row accepted");
  const auto text = csv_fixture();
  rejects([&] { reject_text(text + "\n"); }, "Blank extra row accepted");
  auto extra = text; extra.insert(extra.find('\n', extra.find('\n') + 1), ",7");
  rejects([&] { reject_text(extra); }, "Extra column accepted");
  auto trailing_comma = text; trailing_comma.insert(trailing_comma.find('\n', trailing_comma.find('\n') + 1), ",");
  rejects([&] { reject_text(trailing_comma); }, "Trailing comma accepted");
  auto nonfinite = text; nonfinite.replace(nonfinite.find("-0.7"), 4, "nan");
  rejects([&] { reject_text(nonfinite); }, "Nonfinite joint accepted");
  auto mixed = text; mixed.replace(mixed.find("-0.7"), 4, "-0.7junk");
  rejects([&] { reject_text(mixed); }, "Numeric trailing junk accepted");
}

void knot_and_continuity() {
  const auto rows = fixture();
  const Trajectory trajectory(rows);
  trajectory.validate(0.5);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto result = trajectory.sample(rows[i].time_s);
    for (std::size_t j = 0; j < 7; ++j) near(result.q[j], rows[i].q[j], 1e-12, "Knot interpolation");
  }
  for (std::size_t i = 1; i < trajectory.segments().size(); ++i) {
    const auto left = trajectory.segments()[i-1].sample(rows[i].time_s);
    const auto right = trajectory.segments()[i].sample(rows[i].time_s);
    for (std::size_t j = 0; j < 7; ++j) {
      near(left.q[j], right.q[j], 1e-12, "Position discontinuity");
      near(left.dq[j], right.dq[j], 1e-12, "Velocity discontinuity");
      near(left.ddq[j], right.ddq[j], 1e-11, "Acceleration discontinuity");
    }
  }
  for (const double t : {0.0, trajectory.duration_s()}) {
    const auto end = trajectory.sample(t);
    for (std::size_t j = 0; j < 7; ++j) {
      near(end.dq[j], 0.0, 1e-12, "Endpoint nonzero velocity");
      near(end.ddq[j], 0.0, 1e-11, "Endpoint nonzero acceleration");
    }
  }
}

void time_scaling_and_consumption() {
  const Trajectory trajectory(fixture());
  const auto full = trajectory.sample(0.2, 1.0);
  const auto half = trajectory.sample(0.2, 0.5);
  for (std::size_t j = 0; j < 7; ++j) {
    near(half.q[j], full.q[j], 1e-12, "Speed modified recorded geometry");
    near(half.dq[j], full.dq[j] * .5, 1e-12, "Velocity scaling");
    near(half.ddq[j], full.ddq[j] * .25, 1e-12, "Acceleration scaling");
    near(half.jerk[j], full.jerk[j] * .125, 1e-12, "Jerk scaling");
  }
  near(trajectory.sample(0.99).gripper_closed, 0.0, 0.0, "Future gripper state consumed early");
  near(trajectory.sample(1.0).gripper_closed, 0.9375, 0.0, "Gripper event missing at recorded row");
  check(trajectory.sample(0.99).row == 1, "Consumed row before boundary");
  check(trajectory.sample(1.0).row == 2, "Consumed row at boundary");
  check(trajectory.sample(100.0).row == 4, "Final row not clamped");
}

void synchronized_gripper_stop_knots() {
  auto rows = fixture();
  rows[2].gripper_closed = 0.5;  // exactly the exporter/runtime threshold
  const Trajectory trajectory(rows, true);
  const auto event = trajectory.sample(1.0, 0.5);
  for (std::size_t j = 0; j < 7; ++j) {
    near(event.dq[j], 0.0, 1e-12, "Gripper pause knot has nonzero velocity");
    near(event.ddq[j], 0.0, 1e-11, "Gripper pause knot has nonzero acceleration");
    const auto left = trajectory.segments()[1].sample(1.0, 0.5);
    near(left.dq[j], 0.0, 1e-12, "Approach to gripper pause has nonzero velocity");
    near(left.ddq[j], 0.0, 1e-11, "Approach to gripper pause has nonzero acceleration");
  }
  check(std::abs(trajectory.sample(0.5).dq[0]) > 0.01,
        "A non-event knot was stopped unnecessarily");
  for (std::size_t i = 1; i < trajectory.segments().size(); ++i) {
    const auto left = trajectory.segments()[i-1].sample(rows[i].time_s);
    const auto right = trajectory.segments()[i].sample(rows[i].time_s);
    for (std::size_t j = 0; j < 7; ++j) {
      near(left.dq[j], right.dq[j], 1e-12, "Synchronized spline velocity seam");
      near(left.ddq[j], right.ddq[j], 1e-11, "Synchronized spline acceleration seam");
    }
  }
}

void source_clock_waits_for_event_acknowledgements() {
  const double no_event = std::numeric_limits<double>::infinity();
  PlaybackClock clock(2.0, 0.5, 15.0);
  auto state = clock.step(0.001, 0.0);  // first row is also an event
  check(state.waiting, "Initial event was not awaited");
  for (int i = 0; i < 2000; ++i) state = clock.step(0.001, 0.0);
  near(state.source_time_s, 0.0, 0.0, "Source advanced while initial gripper was busy");
  check(!state.timed_out, "Two-second command incorrectly timed out");
  state = clock.step(0.001, 1.0);  // worker acked row0; next event t=1
  near(state.source_time_s, 0.0005, 1e-12, "Source did not resume at playback speed after ack");
  for (int i = 0; i < 2500; ++i) state = clock.step(0.001, 1.0);
  near(state.source_time_s, 1.0, 0.0, "Source passed an unacknowledged event");
  check(state.waiting, "Reached event not marked waiting");
  const auto paused_pose = Trajectory(fixture(), true).sample(state.source_time_s).q;
  for (int i = 0; i < 1000; ++i) state = clock.step(0.001, 1.0);
  const auto still_pose = Trajectory(fixture(), true).sample(state.source_time_s).q;
  for (std::size_t j = 0; j < 7; ++j) near(still_pose[j], paused_pose[j], 0.0, "Arm moved during gripper wait");
  state = clock.step(0.001, 2.0);  // next event at final recorded row
  check(!state.waiting, "Old wait was retained after ack");
  near(state.wait_elapsed_s, 0.0, 0.0, "Wait timer not reset after ack");
  for (int i = 0; i < 2500; ++i) state = clock.step(0.001, 2.0);
  near(state.source_time_s, 2.0, 0.0, "Final event was overshot");
  check(!state.source_complete, "Replay completed before final gripper ack");
  near(state.settle_elapsed_s, 0.0, 0.0, "Settle timer ran while gripper still busy");
  state = clock.step(0.001, no_event);
  check(state.source_complete, "Final event ack did not allow completion");
  check(state.settle_elapsed_s > 0.0, "Settle timer failed to begin");

  PlaybackClock timeout(1.0, 1.0, 0.01);
  for (int i = 0; i < 11; ++i) state = timeout.step(0.001, 0.0);
  check(state.timed_out && state.source_time_s == 0.0, "Unacknowledged gripper did not time out");
  PlaybackClock uninterrupted(1.0, 0.5, 15.0);
  uninterrupted.step(0.001, no_event);
  state = uninterrupted.step(0.2, no_event);
  near(state.source_time_s, 0.1, 1e-12, "No-wait mode did not follow recorded rate");
}

void malformed_waypoints() {
  auto rows = fixture();
  rows[1].time_s = 0.0;
  rejects([&] { Trajectory t(rows); }, "Duplicate time accepted");
  rows = fixture(); rows[0].time_s = 1.0;
  rejects([&] { Trajectory t(rows); }, "Nonzero start accepted");
  rows = fixture(); rows[2].q[5] = 0.0;
  rejects([&] { Trajectory t(rows); }, "Soft limit breach accepted");
  rows = fixture(); rows[2].gripper_closed = 1.5;
  rejects([&] { Trajectory t(rows); }, "Gripper out of range accepted");
  rows = fixture(); rows[2].q[0] = std::numeric_limits<double>::infinity();
  rejects([&] { Trajectory t(rows); }, "Infinity accepted");
}

void startup_uses_first_control_state() {
  const auto preflight_actual = kStart;
  const auto control_actual = preflight_actual;
  auto idle_desired = preflight_actual;
  idle_desired[0] += 0.03;  // A previous idle desired state is not a startup command.
  auto control_desired = control_actual;
  control_desired[0] += 5e-6;  // Normal drift larger than the old 1e-6 guard.
  auto target = control_actual;
  target[0] += 0.2;
  check(std::abs(control_desired[0] - idle_desired[0]) > 1e-6,
        "Startup regression fixture does not reproduce a desired-state reset");

  // Only the actual preflight pose is an input. The new motion's q_d is the
  // authoritative starting command even if readOnce's idle q_d was different.
  const auto alignment = make_start_alignment(
      preflight_actual, control_actual, control_desired, target, 12.0, true, 0.05);
  const auto first = alignment.sample(0.0);
  const auto last = alignment.sample(12.0);
  for (std::size_t j = 0; j < 7; ++j) {
    near(first.q[j], control_desired[j], 1e-12, "Startup did not use first control q_d");
    near(last.q[j], target[j], 1e-12, "Startup did not reach the episode target");
    near(first.dq[j], 0.0, 1e-12, "Startup initial velocity is not zero");
    near(first.ddq[j], 0.0, 1e-12, "Startup initial acceleration is not zero");
    near(last.dq[j], 0.0, 1e-12, "Startup final velocity is not zero");
    near(last.ddq[j], 0.0, 1e-12, "Startup final acceleration is not zero");
  }
  check(std::abs(first.q[0] - idle_desired[0]) > 0.02,
        "Startup incorrectly retained the old idle desired position");
}

void startup_rejects_actual_changes_and_invalid_targets() {
  auto moved_actual = kStart;
  moved_actual[0] += kStartupActualDriftTolerance + 0.001;
  rejects([&] {
    make_start_alignment(kStart, moved_actual, moved_actual, kStart, 12.0, true, 0.05);
  }, "Startup accepted a changed actual robot pose");

  rejects([&] {
    make_start_alignment(kStart, kStart, Joints{}, kStart, 12.0, true, 0.05);
  }, "Startup accepted an invalid all-zero desired position");
  auto distant_desired = kStart;
  distant_desired[0] += kStartupDesiredTrackingTolerance + 0.001;
  rejects([&] {
    make_start_alignment(kStart, kStart, distant_desired, kStart, 12.0, true, 0.05);
  }, "Startup accepted excessive desired-versus-actual error");

  auto distant_target = kStart;
  distant_target[0] += 0.051;
  rejects([&] {
    make_start_alignment(kStart, kStart, kStart, distant_target, 12.0, false, 0.05);
  }, "Startup moved to a distant target without --move-to-start");
  const auto permitted = make_start_alignment(
      kStart, kStart, kStart, distant_target, 12.0, true, 0.05);
  near(permitted.sample(12.0).q[0], distant_target[0], 1e-12,
       "Explicit --move-to-start did not permit the distant target");

  auto large_target = kStart;
  large_target[0] += 2.0;  // In joint limits, but 2 seconds exceeds the speed cap.
  rejects([&] {
    make_start_alignment(kStart, kStart, kStart, large_target, 2.0, true, 0.05);
  }, "Startup accepted excessive alignment dynamics");
  rejects([&] {
    make_start_alignment(kStart, kStart, kStart, kStart,
                         std::numeric_limits<double>::quiet_NaN(), true, 0.05);
  }, "Startup accepted a NaN duration");
  rejects([&] {
    make_start_alignment(kStart, kStart, kStart, kStart, 12.0, true,
                         std::numeric_limits<double>::quiet_NaN());
  }, "Startup accepted a NaN start tolerance");
}

void startup_analytic_dynamics_match_exact_extrema() {
  auto target = kStart;
  target[0] += 0.2;
  target[6] -= 0.1;
  constexpr double duration = 2.0;
  const auto alignment = make_start_alignment(
      kStart, kStart, kStart, target, duration, true, 0.05);
  const auto exact = validate_segments({alignment}, 1.0);
  near(exact.max_velocity, 1.875 * 0.2 / duration, 1e-11,
       "Startup analytic velocity cap differs from polynomial extrema");
  near(exact.max_acceleration, (10.0 / std::sqrt(3.0)) * 0.2 / (duration * duration),
       1e-11, "Startup analytic acceleration cap differs from polynomial extrema");
  near(exact.max_jerk, 60.0 * 0.2 / (duration * duration * duration), 1e-11,
       "Startup analytic jerk cap differs from polynomial extrema");
}

void exact_extrema_validation() {
  // Inputs lie on the same valid position; a very large interior derivative
  // forces the interpolant outside the joint limit, which knot checks miss.
  auto start = kStart;
  auto velocity = Joints{}; velocity[0] = 100.0;
  auto segment = QuinticSegment::make(0.0, 1.0, start, start, {}, velocity);
  rejects([&] { validate_segments({segment}, 0.01); }, "Interpolation overshoot accepted");
  auto end = kStart; end[0] += 0.2;
  segment = QuinticSegment::make(0.0, 0.02, start, end);
  rejects([&] { validate_segments({segment}, 1.0); }, "Unsafe dynamics accepted");
  validate_segments({segment}, 0.01);
  const Trajectory trajectory(fixture());
  rejects([&] { trajectory.validate(0.0); }, "Zero speed accepted");
  rejects([&] { trajectory.validate(1.1); }, "Speed-up accepted");
  rejects([&] { trajectory.validate(std::numeric_limits<double>::quiet_NaN()); }, "NaN speed accepted");
  const auto v = validate_segments({QuinticSegment::make(0.0, 1.0, start, end)}, 1.0);
  near(v.max_velocity, 1.875 * 0.2, 1e-10, "Exact quintic velocity maximum");
  near(v.max_acceleration, (10.0/std::sqrt(3.0)) * 0.2, 1e-10, "Exact quintic acceleration maximum");
  near(v.max_jerk, 60.0 * 0.2, 1e-10, "Exact quintic jerk maximum");
}
}  // namespace

int main() {
  try {
    csv_validation(); knot_and_continuity(); time_scaling_and_consumption();
    synchronized_gripper_stop_knots(); source_clock_waits_for_event_acknowledgements();
    malformed_waypoints(); startup_uses_first_control_state();
    startup_rejects_actual_changes_and_invalid_targets();
    startup_analytic_dynamics_match_exact_extrema(); exact_extrema_validation();
    std::cout << "All recorded trajectory replay tests passed\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "Replay test failed: " << exc.what() << '\n';
    return 1;
  }
}
