#include "joint_position_trajectory.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected, const std::string& message) {
  check(std::abs(actual - expected) < 1e-9, message);
}

fr3::PositionTarget base() {
  return {{0.0, 0.1, 0.2, -2.2, 0.0, 2.0, 1.0}};
}

fr3::PositionTarget target(double first_joint) {
  auto result = base();
  result[0] = first_joint;
  return result;
}

template <typename Function>
void rejects(Function&& function, const std::string& message) {
  bool rejected = false;
  try { function(); } catch (const std::invalid_argument&) { rejected = true; }
  check(rejected, message);
}

void positions_are_absolute_and_interpolated() {
  fr3::JointPositionTrajectory trajectory;
  trajectory.set_command({target(0.1), target(0.2)}, 0.1, base());
  const auto half = trajectory.step(0.05, target(-0.5));
  close(half[0], 0.05, "Absolute position must interpolate from its origin, not integrate/rebase on last output");
  close(half[3], -2.2, "Negative hardware angle must remain a position, not be clamped as velocity");
  const auto first = trajectory.step(0.05, target(-0.5));
  close(first[0], 0.1, "First target belongs to t=policy_dt");
  check(trajectory.step_index() == 1, "Progress must report one elapsed row");
}

void final_target_is_preserved_after_rate_limited_motion() {
  fr3::JointPositionTrajectory trajectory;
  trajectory.set_command({target(0.1), target(0.2)}, 0.1, base());
  close(trajectory.step(0.2, base())[0], 0.2, "End target differs from received absolute endpoint");
  check(!trajectory.active() && trajectory.step_index() == 2, "Horizon did not expire");
  close(trajectory.step(0.01, target(0.01))[0], 0.2,
        "A limited output must keep tracking final absolute target after horizon completion");
  close(trajectory.requested_velocity()[0], 0.0, "Completed position horizon must not extrapolate velocity");
}

void delayed_prefix_is_skipped_without_dispatching_past_gripper_rows() {
  fr3::JointPositionTrajectory trajectory;
  trajectory.set_command({target(0.1), target(0.2), target(0.3)}, 0.1, base(), 0.15);
  check(trajectory.step_index() == 1, "Timestamp alignment did not skip the expired first row");
  std::vector<std::size_t> rows;
  const auto sample = trajectory.step(0.01, base(), [&](std::size_t row) { rows.push_back(row); });
  close(sample[0], 0.16, "Delayed trajectory does not sample at aligned time");
  check(rows == std::vector<std::size_t>{1}, "Expired gripper row must not execute after receipt");
  trajectory.step(0.14, base(), [&](std::size_t row) { rows.push_back(row); });
  check(rows == std::vector<std::size_t>({1, 2}), "Row side effects must dispatch exactly once per consumed row");
  trajectory.set_command({target(0.1)}, 0.1, base(), 0.2);
  rows.clear();
  close(trajectory.step(0.01, base(), [&](std::size_t row) { rows.push_back(row); })[0], 0.1,
        "Fully elapsed position plan must retain final endpoint");
  check(rows.empty(), "Fully elapsed plan must not dispatch past gripper rows");
}

void interpolation_does_not_depend_on_control_tick_partition() {
  fr3::JointPositionTrajectory one, many;
  one.set_command({target(0.1), target(0.2), target(0.3)}, 0.1, base());
  many.set_command({target(0.1), target(0.2), target(0.3)}, 0.1, base());
  const auto expected = one.step(0.237, base());
  auto actual = base();
  for (int i = 0; i < 237; ++i) actual = many.step(0.001, actual);
  close(actual[0], expected[0], "Sampling depends on tick partition");
  close(actual[0], 0.237, "Interpolation is not linear in hardware position");
}

void replacement_has_no_implicit_velocity_or_previous_ema() {
  fr3::JointPositionTrajectory trajectory;
  trajectory.set_command({target(0.2)}, 0.1, base());
  trajectory.step(0.05, base());
  trajectory.set_command({target(0.11)}, 0.1, target(0.10));
  close(trajectory.step(0.05, target(-0.5))[0], 0.105,
        "Replacement must use its explicit origin and target without stale filter/integration state");
}

void fused_replacement_keeps_clock_and_gripper_rows() {
  fr3::JointPositionTrajectory trajectory;
  std::vector<fr3::PositionTarget> first(50, target(.05));
  trajectory.set_blended_command(first, 1.0/15.0, base(), 100, 100.12, base(), {});
  auto current = base();
  for (int i = 0; i < 334; ++i) current = trajectory.step(.001, current);
  const auto before = trajectory.curve().sample(trajectory.elapsed());
  std::vector<fr3::PositionTarget> next(50, target(-.03));
  trajectory.set_blended_command(next, 1.0/15.0, base(), 100.333, 100.454, current, {});
  const auto at = trajectory.step(0, current);
  close(at[0], before.q[0], "Fused replacement changed current position");
  std::vector<std::size_t> rows;
  trajectory.step(.001,current,[&](std::size_t row){rows.push_back(row);});
  check(rows == std::vector<std::size_t>{1}, "Fusion retimed or dispatched expired gripper rows");
  trajectory.step(.300,current,[&](std::size_t row){rows.push_back(row);});
  check(rows == std::vector<std::size_t>({1,2,3,4,5,6}), "Gripper rows changed with overlap length");
  close(trajectory.curve().times[trajectory.curve().count-1],50.0/15.0,"Fusion changed horizon time");
  trajectory.set_hold_command(next,1.0/15.0,current,.12);
  close(trajectory.step(.001,current)[0],current[0],"Stop path continued old motion queue");
  close(trajectory.curve().blend_duration,0.,"Stop path must not use long overlap");
  std::vector<float> old_gripper(50,.2F), new_gripper(50,.9F);
  fr3::blend_position_gripper_rows(new_gripper,.1,.15,.45,old_gripper,.1,.40,0.F);
  close(new_gripper[1],.2F,"First unexpired gripper target must retain old queue");
  close(new_gripper[5],.9F,"Last overlapping gripper target must reach new queue");
  close(new_gripper[0],.9F,"Expired gripper row must retain its transport value without rescheduling");
}

void suffix_replacement_uses_new_goal_and_keeps_original_clock() {
  fr3::JointPositionTrajectory trajectory;
  const double dt = 1./15.;
  std::vector<fr3::PositionTarget> previous(50,target(.2));
  trajectory.set_blended_command(previous,dt,base(),100.,100.12,base(),{});
  auto sent = base();
  for (int tick=0; tick<334; ++tick) sent=trajectory.step(.001,sent);
  const auto old_goal = trajectory.curve().sample(trajectory.elapsed()).q;
  std::vector<fr3::PositionTarget> incoming(50,target(-.08));
  trajectory.set_suffix_command(incoming,dt,base(),100.333,100.454);
  close(trajectory.elapsed(),.121,"Suffix restarted elapsed time");
  check(trajectory.step_index()==1,"Suffix failed to skip its expired first row");
  close(trajectory.step(0,sent)[0],-.08,"Suffix must use the new aligned goal immediately");
  check(std::abs(old_goal[0] - trajectory.step(0,sent)[0])>.01,
        "Test must exercise a real goal change instead of an old-goal anchor");
  close(trajectory.curve().blend_duration,0.,"Suffix retained a legacy averaging interval");
  std::vector<std::size_t> rows;
  trajectory.step(.001,sent,[&](std::size_t row){rows.push_back(row);});
  check(rows==std::vector<std::size_t>{1},"Suffix dispatched an expired gripper row");
  trajectory.step(.300,sent,[&](std::size_t row){rows.push_back(row);});
  check(rows==std::vector<std::size_t>({1,2,3,4,5,6}),"Suffix row dispatch was retimed or duplicated");
  for (std::size_t point=1; point<trajectory.curve().count; ++point)
    close(trajectory.curve().positions[point][0],-.08,"Suffix target still contains an old-goal share");
  close(trajectory.curve().times[trajectory.curve().count-1],50./15.,"Suffix changed original horizon end");
}

void suffix_epoch_boundary_never_replays_the_expired_gripper_row() {
  const double epoch = 1794559573.5443139;
  const double dt = 1./15.;
  std::vector<fr3::PositionTarget> incoming(50,target(.1));
  fr3::JointPositionTrajectory trajectory;
  for (std::size_t expired : {1U,2U,7U,13U,29U,48U}) {
    trajectory.set_suffix_command(incoming,dt,base(),epoch,epoch+expired*dt);
    check(trajectory.step_index()==expired,"Epoch boundary selected the wrong first future row");
    std::vector<std::size_t> rows;
    trajectory.step(.001,base(),[&](std::size_t row){rows.push_back(row);});
    check(rows==std::vector<std::size_t>{expired},"Exact-boundary suffix replayed a past gripper command");
  }
}

void rejected_suffix_leaves_the_active_plan_intact() {
  fr3::JointPositionTrajectory trajectory;
  std::vector<fr3::PositionTarget> incoming(50,target(.1));
  trajectory.set_suffix_command(incoming,.1,base(),100.,100.15);
  trajectory.step(.017,base());
  const auto curve = trajectory.curve();
  const auto elapsed = trajectory.elapsed();
  const auto index = trajectory.step_index();
  const auto goal = trajectory.step(0,base());
  rejects([&] { trajectory.set_suffix_command(incoming,.1,base(),100.,104.95); },
          "A nearly expired suffix must be refused");
  auto bad=incoming;
  bad[3][0]=std::numeric_limits<double>::quiet_NaN();
  rejects([&] { trajectory.set_suffix_command(bad,.1,base(),100.,100.2); },
          "Nonfinite suffix must be refused before replacement");
  check(trajectory.elapsed()==elapsed && trajectory.step_index()==index,
        "Rejected suffix changed the active phase");
  check(trajectory.step(0,base())==goal,"Rejected suffix discarded the active goal");
  check(trajectory.curve().count==curve.count && trajectory.curve().positions==curve.positions &&
        trajectory.curve().times==curve.times,"Rejected suffix corrupted the active curve");
}

void malformed_and_out_of_range_values_are_handled() {
  fr3::JointPositionTrajectory trajectory;
  rejects([&]() { trajectory.set_command({}, 0.1, base()); }, "Empty position chunks must be rejected");
  rejects([&]() { trajectory.set_command({target(0.1)}, 0, base()); }, "Zero dt must be rejected");
  rejects([&]() { trajectory.set_command({target(0.1)}, 0.1, base(), -1); }, "Negative elapsed offset must be rejected");
  rejects([&]() { trajectory.set_command({target(std::numeric_limits<double>::quiet_NaN())}, 0.1, base()); },
          "Nonfinite position target must be rejected");
  trajectory.set_command({target(100.0)}, 0.1, base());
  close(trajectory.step(0.1, base())[0], fr3::kJointLimitsHigh[0], "Position targets must honor joint limits");
}

std::string position_payload() {
  msgpack::sbuffer buffer;
  msgpack::packer<msgpack::sbuffer> packer(buffer);
  const std::array<float, 7> q{{0.1F, 0.1F, 0.2F, -2.2F, 0.0F, 2.0F, 1.0F}};
  packer.pack_map(7);
  packer.pack(std::string("actions_shape")); packer.pack(std::array<std::size_t, 2>{{1, 7}});
  packer.pack(std::string("actions")); fr3::pack_bin(packer, q.data(), q.size());
  packer.pack(std::string("capture_ts")); packer.pack(123.0);
  packer.pack(std::string("policy_dt")); packer.pack(1.0 / 15.0);
  packer.pack(std::string("action_space")); packer.pack(std::string("joint_position"));
  packer.pack(std::string("trajectory_start_ts")); packer.pack(123.0);
  packer.pack(std::string("origin_joint_position")); packer.pack(base());
  return {buffer.data(), buffer.size()};
}

void protocol_requires_matching_explicit_position_mode() {
  const auto payload = position_payload();
  const auto chunk = fr3::unpack_action_chunk(payload.data(), payload.size());
  check(chunk.has_action_space && chunk.action_space == fr3::ActionSpace::kJointPosition,
        "Position action_space was not decoded");
  check(chunk.has_trajectory_start_ts && chunk.trajectory_start_ts == 123.0 &&
            chunk.has_origin_joint_position && chunk.origin_joint_position == base(),
        "Position trajectory timing/origin was not decoded");
  fr3::validate_action_space(chunk, fr3::ActionSpace::kJointPosition);
  rejects([&]() { fr3::validate_action_space(chunk, fr3::ActionSpace::kJointVelocity); },
          "Velocity server must reject position targets");
  const fr3::ActionChunk legacy;
  fr3::validate_action_space(legacy, fr3::ActionSpace::kJointVelocity);
  rejects([&]() { fr3::validate_action_space(legacy, fr3::ActionSpace::kJointPosition); },
          "Position server must reject legacy untyped velocity packets");
  rejects([]() { fr3::parse_action_space("cartesian"); }, "Unknown action spaces must be rejected");

  fr3::RobotStateMsg state;
  state.has_execution_status = true;
  state.has_action_space = true;
  state.action_space = fr3::ActionSpace::kJointPosition;
  const auto packed = fr3::pack_robot_state(state);
  const auto handle = msgpack::unpack(packed.data(), packed.size());
  const auto& status = fr3::require_key(handle.get(), "execution_status");
  check(fr3::require_key(status, "action_space").as<std::string>() == "joint_position",
        "Feedback must identify position mode before client dispatch");
}

}  // namespace

int main() {
  try {
    positions_are_absolute_and_interpolated();
    final_target_is_preserved_after_rate_limited_motion();
    delayed_prefix_is_skipped_without_dispatching_past_gripper_rows();
    interpolation_does_not_depend_on_control_tick_partition();
    replacement_has_no_implicit_velocity_or_previous_ema();
    fused_replacement_keeps_clock_and_gripper_rows();
    suffix_replacement_uses_new_goal_and_keeps_original_clock();
    suffix_epoch_boundary_never_replays_the_expired_gripper_row();
    rejected_suffix_leaves_the_active_plan_intact();
    malformed_and_out_of_range_values_are_handled();
    protocol_requires_matching_explicit_position_mode();
    std::cout << "Absolute position trajectory and protocol tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Position trajectory test failed: " << error.what() << '\n';
    return 1;
  }
}
