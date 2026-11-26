#include "joint_velocity_trajectory.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using fr3::JointPositions;
using fr3::JointVelocity;
using fr3::JointVelocityTrajectory;

constexpr JointPositions kHome{{0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785}};

void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void near(double actual, double expected, double tolerance, const std::string& message) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(message + ": expected " + std::to_string(expected) + ", got " +
                             std::to_string(actual));
  }
}

void positions_near(const JointPositions& actual, const JointPositions& expected, double tolerance,
                    const std::string& message) {
  for (std::size_t joint = 0; joint < actual.size(); ++joint) {
    near(actual[joint], expected[joint], tolerance, message + " joint " + std::to_string(joint));
  }
}

template <typename Function>
void rejects(Function function, const std::string& message) {
  bool threw = false;
  try {
    function();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, message);
}

std::vector<JointVelocity> constant_chunk(std::size_t count, float first_joint_velocity) {
  std::vector<JointVelocity> result(count);
  for (auto& row : result) {
    row[0] = first_joint_velocity;
  }
  return result;
}

void future_tail_does_not_affect_consumed_prefix() {
  auto forward = constant_chunk(16, 0.5F);
  auto reversal = forward;
  for (std::size_t row = 5; row < reversal.size(); ++row) {
    reversal[row][0] = -0.5F;
  }
  JointVelocityTrajectory first(0.15);
  JointVelocityTrajectory second(0.15);
  first.set_command(forward, fr3::kDefaultPolicyDt);
  second.set_command(reversal, fr3::kDefaultPolicyDt);
  positions_near(first.filtered_velocity(), JointPositions{}, 0.0,
                 "Accepting a chunk must not pre-filter its future");
  const auto first_target = first.step(5.0 * fr3::kDefaultPolicyDt, kHome);
  const auto second_target = second.step(5.0 * fr3::kDefaultPolicyDt, kHome);
  positions_near(first_target, second_target, 1e-12, "Unconsumed future changed position");
  positions_near(first.filtered_velocity(), second.filtered_velocity(), 1e-12,
                 "Unconsumed future changed EMA");
  near(second.filtered_velocity()[0], 0.5 * (1.0 - std::pow(0.85, 5)), 1e-12,
       "EMA must correspond to five consumed policy steps");
}

void replan_uses_consumed_ema_instead_of_old_tail() {
  auto chunk = constant_chunk(16, 0.5F);
  for (std::size_t row = 5; row < chunk.size(); ++row) {
    chunk[row][0] = -0.5F;
  }
  JointVelocityTrajectory trajectory(0.15);
  trajectory.set_command(chunk, fr3::kDefaultPolicyDt);
  const auto position = trajectory.step(5.0 * fr3::kDefaultPolicyDt, kHome);
  const auto consumed_ema = trajectory.filtered_velocity();
  trajectory.set_command(chunk, fr3::kDefaultPolicyDt);
  positions_near(trajectory.filtered_velocity(), consumed_ema, 0.0,
                 "Replanning changed EMA before consuming any new time");
  positions_near(trajectory.step(0.0, position), position, 0.0,
                 "A new chunk must not jump position immediately");
  const auto next = trajectory.step(fr3::kDefaultPolicyDt, position);
  check(next[0] > position[0], "Positive next prediction was turned into a backwards target");
  near(trajectory.filtered_velocity()[0], 0.5 * (1.0 - std::pow(0.85, 6)), 1e-12,
       "Replanned EMA inherited an unconsumed future row");
}

void position_advances_during_each_control_tick() {
  JointVelocityTrajectory trajectory(0.15);
  trajectory.set_command(constant_chunk(16, 0.5F), fr3::kDefaultPolicyDt);
  auto position = kHome;
  for (int tick = 0; tick < 60; ++tick) {
    const auto next = trajectory.step(0.001, position);
    check(next[0] > position[0], "Position held until a 15 Hz waypoint boundary");
    check(next[0] - position[0] <= 0.5 * 0.001 + 1e-12,
          "A control tick jumped by an entire policy-step displacement");
    position = next;
  }
}

void velocity_stays_continuous_across_steps_and_replans() {
  constexpr double alpha = 0.15;
  constexpr double tick_seconds = 0.001;
  constexpr double policy_dt = 0.01;
  auto chunk = constant_chunk(16, -0.5F);
  chunk[0][0] = 0.5F;
  JointVelocityTrajectory trajectory(alpha);
  trajectory.set_command(chunk, policy_dt);
  auto position = kHome;
  double previous_velocity = 0.0;
  const double max_change = -std::expm1(std::log1p(-alpha) * tick_seconds / policy_dt);
  for (int tick = 0; tick < 20; ++tick) {
    const auto next = trajectory.step(tick_seconds, position);
    const double velocity = trajectory.filtered_velocity()[0];
    check(std::abs(velocity - previous_velocity) <= max_change + 1e-12,
          "Reference velocity jumped at a policy-step boundary");
    check(std::abs(next[0] - position[0]) <= 0.5 * tick_seconds + 1e-12,
          "Position jumped at a policy-step boundary");
    position = next;
    previous_velocity = velocity;
  }
  trajectory.set_command(constant_chunk(16, 0.5F), policy_dt);
  near(trajectory.filtered_velocity()[0], previous_velocity, 0.0,
       "Replanning reset reference velocity");
  const auto next = trajectory.step(tick_seconds, position);
  check(std::abs(trajectory.filtered_velocity()[0] - previous_velocity) <= max_change + 1e-12,
        "Reference velocity jumped when replanning");
  check(std::abs(next[0] - position[0]) <= 0.5 * tick_seconds + 1e-12,
        "Position jumped when replanning");
}

void integration_starts_from_last_sent_command() {
  JointVelocityTrajectory trajectory(0.15);
  trajectory.set_command(constant_chunk(16, 0.5F), fr3::kDefaultPolicyDt);
  const auto advanced_reference = trajectory.step(0.2, kHome);
  check(advanced_reference[0] > kHome[0] + 0.001, "Test did not build a reference displacement");
  // Emulate a rate limiter that has sent none of the previous reference motion.
  const auto next = trajectory.step(0.001, kHome);
  check(next[0] > kHome[0] && next[0] - kHome[0] <= 0.5 * 0.001 + 1e-12,
        "An unsent position backlog was carried into the next target");
}

void tick_partition_does_not_change_motion() {
  std::vector<JointVelocity> chunk(16);
  for (std::size_t row = 0; row < chunk.size(); ++row) {
    for (std::size_t joint = 0; joint < fr3::kJointDof; ++joint) {
      chunk[row][joint] = static_cast<float>((static_cast<int>(row % 3) - 1) * 0.02 * (joint + 1));
    }
  }
  JointVelocityTrajectory regular(0.35);
  JointVelocityTrajectory irregular(0.35);
  regular.set_command(chunk, 0.05);
  irregular.set_command(chunk, 0.05);
  auto first_position = kHome;
  for (int tick = 0; tick < 373; ++tick) {
    first_position = regular.step(0.001, first_position);
  }
  auto second_position = kHome;
  for (double duration : {0.017, 0.043, 0.071, 0.002, 0.119, 0.121}) {
    second_position = irregular.step(duration, second_position);
  }
  positions_near(first_position, second_position, 1e-11,
                 "Different control tick partitions changed integrated position");
  positions_near(regular.filtered_velocity(), irregular.filtered_velocity(), 1e-12,
                 "Different control tick partitions changed EMA");
  check(regular.step_index() == irregular.step_index(),
        "Different partitions selected different rows");
}

void a_tick_crossing_a_row_boundary_uses_both_rows() {
  auto chunk = constant_chunk(2, -0.25F);
  chunk[0][0] = 0.5F;
  JointVelocityTrajectory trajectory(1.0);
  trajectory.set_command(chunk, 0.125);
  const auto next = trajectory.step(0.1875, kHome);
  near(next[0], kHome[0] + 0.5 * 0.125 - 0.25 * 0.0625, 1e-12,
       "Cross-boundary tick used only one row's velocity");
  check(trajectory.step_index() == 1, "Cross-boundary tick did not advance the row");
  near(trajectory.filtered_velocity()[0], -0.25, 0.0, "alpha=1 did not bypass EMA");
}

void nonpositive_or_nonfinite_time_does_not_advance_state() {
  JointVelocityTrajectory trajectory(0.15);
  trajectory.set_command(constant_chunk(16, 0.5F), fr3::kDefaultPolicyDt);
  auto position = trajectory.step(0.001, kHome);
  const auto previous_velocity = trajectory.filtered_velocity();
  const auto previous_index = trajectory.step_index();
  for (double duration :
       {0.0, -0.001, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
    positions_near(trajectory.step(duration, position), position, 0.0,
                   "Invalid elapsed time changed target");
    positions_near(trajectory.filtered_velocity(), previous_velocity, 0.0,
                   "Invalid elapsed time changed EMA");
    check(trajectory.step_index() == previous_index, "Invalid elapsed time advanced row");
  }
}

void exact_horizon_expires_and_holds() {
  JointVelocityTrajectory trajectory(1.0);
  trajectory.set_command(constant_chunk(2, 0.5F), 0.125);
  const auto final = trajectory.step(0.25, kHome);
  near(final[0], kHome[0] + 0.125, 1e-12, "Exact horizon displacement is wrong");
  check(!trajectory.active(), "Exact horizon did not expire");
  positions_near(trajectory.filtered_velocity(), JointPositions{}, 0.0,
                 "Expired horizon retained motion state");
  positions_near(trajectory.step(1.0, final), final, 0.0, "Expired horizon extrapolated motion");
}

void horizon_overshoot_integrates_only_valid_time() {
  JointVelocityTrajectory trajectory(1.0);
  trajectory.set_command(constant_chunk(2, 0.5F), 0.125);
  const auto final = trajectory.step(10.0, kHome);
  near(final[0], kHome[0] + 0.125, 1e-12, "Overshoot integrated beyond the horizon");
  check(!trajectory.active(), "Overshot horizon remained active");
  trajectory.set_command(constant_chunk(16, 0.5F), 0.125);
  positions_near(trajectory.filtered_velocity(), JointPositions{}, 0.0,
                 "New command after a gap inherited expired EMA");
}

void soft_joint_limits_are_preserved() {
  for (float direction : {-1.0F, 1.0F}) {
    JointVelocityTrajectory trajectory(1.0);
    std::vector<JointVelocity> chunk(16);
    for (auto& row : chunk) {
      row.fill(direction * fr3::kMaxJointVel);
    }
    auto position = direction > 0 ? fr3::kJointLimitsHigh : fr3::kJointLimitsLow;
    trajectory.set_command(chunk, fr3::kDefaultPolicyDt);
    const auto next = trajectory.step(0.1, position);
    positions_near(next, position, 0.0, "An outward command crossed a soft joint limit");
  }
}

void inactive_trajectory_holds() {
  JointVelocityTrajectory trajectory(0.15);
  check(!trajectory.active(), "A new trajectory was active without a command");
  positions_near(trajectory.step(1.0, kHome), kHome, 0.0, "A trajectory without a command moved");
}

void final_row_grasp_is_not_triggered_by_chunk_receipt() {
  JointVelocityTrajectory trajectory(1.0);
  std::vector<float> gripper_targets(16, 0.0F);
  gripper_targets.back() = 1.0F;
  std::vector<std::size_t> entered;
  bool closed = false;
  auto on_row = [&](std::size_t row) {
    entered.push_back(row);
    closed = gripper_targets.at(row) > 0.5F;
  };
  trajectory.set_command(constant_chunk(16, 0.0F), 0.125);
  check(entered.empty() && !closed, "Receiving a chunk triggered its future grasp");
  auto position = trajectory.step(0.0, kHome, on_row);
  check(entered.empty() && !closed, "Zero control time triggered a grasp row");
  position = trajectory.step(15.0 * 0.125, position, on_row);
  check(entered.size() == 15 && entered.back() == 14 && !closed,
        "A grasp in row 16 was triggered before that row started");
  trajectory.step(0.001, position, on_row);
  check(entered.size() == 16 && entered.back() == 15 && closed,
        "The grasp was not triggered when row 16 actually started");
}

void six_row_prefix_never_emits_unexecuted_gripper_rows() {
  JointVelocityTrajectory trajectory(0.15);
  std::vector<float> model_gripper_targets(16, 0.0F);
  model_gripper_targets[6] = 1.0F;
  model_gripper_targets[15] = 1.0F;
  std::vector<std::size_t> entered;
  bool closed = false;
  trajectory.set_command(constant_chunk(6, 0.0F), 0.125);
  const auto position = trajectory.step(10.0, kHome, [&](std::size_t row) {
    entered.push_back(row);
    closed = model_gripper_targets.at(row) > 0.5F;
  });
  check(entered == std::vector<std::size_t>({0, 1, 2, 3, 4, 5}) && !closed,
        "Six-row execution triggered a future model gripper prediction");
  trajectory.step(1.0, position, [&](std::size_t) { closed = true; });
  check(!closed, "Expired prefix emitted another gripper row");
}

void partial_rows_emit_once_and_exact_boundaries_do_not_look_ahead() {
  JointVelocityTrajectory trajectory(1.0);
  trajectory.set_command(constant_chunk(3, 0.1F), 0.125);
  std::vector<std::size_t> entered;
  auto on_row = [&](std::size_t row) { entered.push_back(row); };
  auto position = kHome;
  for (int tick = 0; tick < 4; ++tick) {
    position = trajectory.step(0.03125, position, on_row);
    check(entered == std::vector<std::size_t>({0}),
          "A partial row repeated its callback or an exact boundary emitted the next row");
  }
  position = trajectory.step(0.0, position, on_row);
  check(entered.size() == 1, "Zero control time at a boundary emitted a future row");
  trajectory.step(0.03125, position, on_row);
  check(entered == std::vector<std::size_t>({0, 1}),
        "Entering the next row did not emit exactly one callback");
}

void cross_boundary_callbacks_follow_each_consumed_row() {
  JointVelocityTrajectory trajectory(1.0);
  trajectory.set_command(constant_chunk(4, 0.1F), 0.125);
  std::vector<std::size_t> entered;
  auto on_row = [&](std::size_t row) { entered.push_back(row); };
  auto position = trajectory.step(0.3125, kHome, on_row);
  check(entered == std::vector<std::size_t>({0, 1, 2}),
        "A long control tick omitted or reordered consumed rows");
  position = trajectory.step(0.0625, position, on_row);
  check(entered.size() == 3, "Finishing an existing row repeated its callback");
  trajectory.step(0.001, position, on_row);
  check(entered == std::vector<std::size_t>({0, 1, 2, 3}),
        "The next positive interval did not emit its new row");
}

void replanning_discards_old_future_callbacks() {
  JointVelocityTrajectory trajectory(0.15);
  trajectory.set_command(constant_chunk(16, 0.1F), 0.125);
  std::vector<std::pair<int, std::size_t>> entered;
  auto position = trajectory.step(0.1875, kHome, [&](std::size_t row) {
    entered.emplace_back(1, row);
  });
  trajectory.set_command(constant_chunk(6, 0.0F), 0.125);
  check(entered == std::vector<std::pair<int, std::size_t>>({{1, 0}, {1, 1}}),
        "Receiving a replacement chunk emitted a callback");
  trajectory.step(1.0, position, [&](std::size_t row) { entered.emplace_back(2, row); });
  check(entered == std::vector<std::pair<int, std::size_t>>(
                       {{1, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5}}),
        "Replanning emitted an old future row or failed to start the new prefix at row zero");
}

void invalid_configuration_is_rejected() {
  for (double alpha : {0.0, -0.1, 1.1, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
    rejects([alpha] { JointVelocityTrajectory trajectory(alpha); }, "Invalid alpha was accepted");
  }
  JointVelocityTrajectory trajectory(0.15);
  rejects([&] { trajectory.set_command({}, fr3::kDefaultPolicyDt); },
          "An empty command was accepted");
  for (double duration : {0.0, -0.1, 1.1, std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()}) {
    rejects([&] { trajectory.set_command(constant_chunk(16, 0.5F), duration); },
            "Invalid policy dt was accepted");
  }
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests{
      {"future-tail independence", future_tail_does_not_affect_consumed_prefix},
      {"EMA replan regression", replan_uses_consumed_ema_instead_of_old_tail},
      {"continuous control-tick position", position_advances_during_each_control_tick},
      {"step and replan continuity", velocity_stays_continuous_across_steps_and_replans},
      {"last-sent position anchoring", integration_starts_from_last_sent_command},
      {"tick partition invariance", tick_partition_does_not_change_motion},
      {"row-boundary splitting and alpha=1", a_tick_crossing_a_row_boundary_uses_both_rows},
      {"invalid control time", nonpositive_or_nonfinite_time_does_not_advance_state},
      {"exact horizon and hold", exact_horizon_expires_and_holds},
      {"horizon overshoot", horizon_overshoot_integrates_only_valid_time},
      {"soft joint limits", soft_joint_limits_are_preserved},
      {"idle hold", inactive_trajectory_holds},
      {"row-aligned final grasp", final_row_grasp_is_not_triggered_by_chunk_receipt},
      {"six-row gripper prefix", six_row_prefix_never_emits_unexecuted_gripper_rows},
      {"partial-row callback boundaries", partial_rows_emit_once_and_exact_boundaries_do_not_look_ahead},
      {"cross-boundary row callbacks", cross_boundary_callbacks_follow_each_consumed_row},
      {"replan discards future callbacks", replanning_discards_old_future_callbacks},
      {"invalid configuration", invalid_configuration_is_rejected},
  };
  try {
    for (const auto& test : tests) {
      test.second();
      std::cout << "PASS: " << test.first << '\n';
    }
  } catch (const std::exception& exception) {
    std::cerr << "FAIL: " << exception.what() << '\n';
    return 1;
  }
  std::cout << "All " << tests.size() << " trajectory regression cases passed\n";
  return 0;
}
