#include "common.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string action_payload(bool include_id, std::uint64_t id) {
  msgpack::sbuffer buffer;
  msgpack::packer<msgpack::sbuffer> packer(buffer);
  const std::array<float, fr3::kJointDof> velocity{{0.1F, 0, 0, 0, 0, 0, 0}};
  packer.pack_map(include_id ? 4 : 3);
  packer.pack(std::string("actions_shape"));
  packer.pack(std::array<std::size_t, 2>{{1, fr3::kJointDof}});
  packer.pack(std::string("actions"));
  fr3::pack_bin(packer, velocity.data(), velocity.size());
  packer.pack(std::string("capture_ts"));
  packer.pack(123.25);
  if (include_id) {
    packer.pack(std::string("action_id"));
    packer.pack(id);
  }
  return {buffer.data(), buffer.size()};
}

void legacy_action_and_state_remain_compatible() {
  const auto payload = action_payload(false, 0);
  const auto chunk = fr3::unpack_action_chunk(payload.data(), payload.size());
  check(chunk.action_id == 0, "Legacy actions must default to ID zero");
  check(chunk.rows == 1 && chunk.cols == 7 && chunk.action(0, 0) == 0.1F,
        "Adding IDs must not change legacy action decoding");

  fr3::RobotStateMsg state;
  state.capture_ts = 123.25;
  const auto packed = fr3::pack_robot_state(state);
  const auto handle = msgpack::unpack(packed.data(), packed.size());
  const auto& object = handle.get();
  check(object.type == msgpack::type::MAP && object.via.map.size == 5,
        "Readonly publisher must retain its five-field state schema");
  check(fr3::map_find(object, "execution_status") == nullptr,
        "A legacy state must not claim execution feedback");
  check(fr3::require_key(object, "joint_position").type == msgpack::type::BIN,
        "Legacy joint positions must remain binary");
}

void ids_preserve_full_integer_precision() {
  const auto id = std::numeric_limits<std::uint64_t>::max();
  const auto payload = action_payload(true, id);
  const auto chunk = fr3::unpack_action_chunk(payload.data(), payload.size());
  check(chunk.action_id == id, "Action IDs must retain all 64 bits");
}

void execution_feedback_is_structured_and_exact() {
  fr3::RobotStateMsg state;
  state.has_execution_status = true;
  state.action_id = std::numeric_limits<std::uint64_t>::max();
  state.action_seq = 7;
  state.completed_rows = 16;
  state.total_rows = 16;
  state.trajectory_active = false;
  state.control_error = true;
  state.commanded_joint_position = {{0.1F, 0.2F, 0.3F, -2.4F, 0.5F, 2.1F, 0.7F}};
  state.joint_velocity = {{0.01F, -0.02F, 0.03F, 0.04F, -0.05F, 0.06F, 0.07F}};

  const auto packed = fr3::pack_robot_state(state);
  const auto handle = msgpack::unpack(packed.data(), packed.size());
  const auto& object = handle.get();
  check(object.via.map.size == 6, "Feedback state must add exactly one top-level field");
  const auto& status = fr3::require_key(object, "execution_status");
  check(status.type == msgpack::type::MAP && status.via.map.size == 8,
        "Execution status must contain its eight documented fields");
  check(fr3::require_key(status, "action_id").as<std::uint64_t>() == state.action_id,
        "Feedback action ID lost integer precision");
  check(fr3::require_key(status, "action_seq").as<std::uint64_t>() == 7,
        "Feedback sequence differs from active command");
  check(fr3::require_key(status, "completed_rows").as<std::size_t>() == 16 &&
            fr3::require_key(status, "total_rows").as<std::size_t>() == 16,
        "Feedback row progress differs from trajectory");
  check(!fr3::require_key(status, "trajectory_active").as<bool>() &&
            fr3::require_key(status, "control_error").as<bool>(),
        "Trajectory and error status must remain independent");
  const auto& positions = fr3::require_key(status, "commanded_joint_position");
  const auto& velocities = fr3::require_key(status, "joint_velocity");
  check(positions.type == msgpack::type::ARRAY && positions.via.array.size == 7 &&
            velocities.type == msgpack::type::ARRAY && velocities.via.array.size == 7,
        "Feedback positions and velocities must use seven-element numeric arrays");
  for (std::size_t i = 0; i < fr3::kJointDof; ++i) {
    check(positions.via.array.ptr[i].as<float>() == state.commanded_joint_position[i] &&
              velocities.via.array.ptr[i].as<float>() == state.joint_velocity[i],
          "Feedback position or measured velocity changed in transport");
  }
}

}  // namespace

int main() {
  try {
    legacy_action_and_state_remain_compatible();
    ids_preserve_full_integer_precision();
    execution_feedback_is_structured_and_exact();
    std::cout << "Action feedback protocol tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Action feedback protocol test failed: " << error.what() << '\n';
    return 1;
  }
}
