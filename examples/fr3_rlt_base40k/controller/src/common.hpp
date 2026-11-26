#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <msgpack.hpp>

#include "position_curve.hpp"
#include "gripper_feedback.hpp"

namespace fr3 {

constexpr int kStatePubPort = 5555;
constexpr int kActionPullPort = 5556;

constexpr double kPolicyHz = 15.0;
constexpr double kDefaultPolicyDt = 1.0 / kPolicyHz;
constexpr double kActionChunkStaleSec = 0.5;
constexpr std::size_t kJointDof = 7;
constexpr std::size_t kActionDimJointVelocity = 7;
constexpr std::size_t kActionDimWithGripper = 8;
constexpr std::size_t kDefaultActionHorizon = 16;

enum class ActionSpace { kJointVelocity, kJointPosition };

inline const char* action_space_name(ActionSpace space) {
  return space == ActionSpace::kJointPosition ? "joint_position" : "joint_velocity";
}

inline ActionSpace parse_action_space(const std::string& name) {
  if (name == "joint_position") return ActionSpace::kJointPosition;
  if (name == "joint_velocity") return ActionSpace::kJointVelocity;
  throw std::invalid_argument("unknown action_space: " + name);
}

constexpr float kMaxJointVel = 1.5F;
constexpr float kGripperCloseThreshold = 0.5F;
constexpr double kGripperMaxWidth = 0.08;
constexpr double kGripperGraspWidth = 0.0;
constexpr double kGripperGraspSpeed = 0.1;
constexpr double kGripperGraspForce = 20.0;

constexpr std::array<double, kJointDof> kJointLimitsLow = {
    -2.85, -1.76, -2.85, -3.04, -2.85, 0.40, -2.85};
constexpr std::array<double, kJointDof> kJointLimitsHigh = {
    2.85, 1.76, 2.85, -0.15, 2.85, 3.65, 2.85};

// Non-real-time prediction of the *outgoing constrained reference*, sampled
// from one servo snapshot assuming no subsequent action-plan replacements.
// These samples are RTC feedback, not a replacement 1 kHz command trajectory.
// The anchor plus 63 future rows leave headroom for a 50-row RTC query taken
// after the prediction's seed timestamp.
struct PositionReference {
  static constexpr std::size_t kMaxKnots = 64;
  std::uint64_t action_id = 0;
  std::uint64_t action_seq = 0;
  double start_ts = 0.0;
  double policy_dt = kDefaultPolicyDt;
  std::size_t count = 0;
  std::array<double, kMaxKnots> times{};
  std::array<std::array<double, kJointDof>, kMaxKnots> positions{};
  std::array<float, kMaxKnots> gripper{};
  // Set only after the terminal reference has actually settled to zero v/a.
  bool tail_hold = false;

  double valid_until_ts() const {
    return count > 0 && count <= kMaxKnots ? start_ts + times[count - 1] : start_ts;
  }
};

struct RobotStateMsg {
  std::array<float, 3> eef_pos{};
  std::array<float, 4> eef_quat_xyzw{{0.0F, 0.0F, 0.0F, 1.0F}};
  float gripper_width = static_cast<float>(kGripperMaxWidth);
  std::array<float, kJointDof> joint_position{};
  double capture_ts = 0.0;
  // Optional execution feedback; readonly publishers retain the legacy schema.
  bool has_execution_status = false;
  std::uint64_t action_id = 0;
  std::uint64_t action_seq = 0;
  std::size_t completed_rows = 0;
  std::size_t total_rows = 0;
  bool trajectory_active = false;
  bool control_error = false;
  std::array<float, kJointDof> commanded_joint_position{};
  std::array<float, kJointDof> joint_velocity{};
  bool has_action_space = false;
  ActionSpace action_space = ActionSpace::kJointVelocity;
  bool has_position_plan = false;
  PositionCurve position_plan{};
  double position_plan_dt = kDefaultPolicyDt;
  std::array<float, 50> position_gripper_targets{};
  std::size_t position_gripper_count = 0;
  float position_gripper_origin = 0.0F;
  bool has_position_reference = false;
  PositionReference position_reference{};
  // Present even while an OTG prediction is pending; do not mistake that
  // transient gap for a legacy/native server and fall back to a fused target.
  std::string position_reference_backend;
  // Empty preserves older/readonly message schemas. New position servers
  // advertise the queue policy so a client cannot silently use a blend server
  // while expecting direct RTC suffix adoption.
  std::string position_queue_mode;
  double position_adoption_ts = 0.0;
  double position_adoption_age = 0.0;
  std::size_t position_first_row = 0;
  bool has_gripper_feedback = false;
  GripperFeedback gripper_feedback;
};

struct ActionChunk {
  std::vector<float> actions;
  std::size_t rows = 0;
  std::size_t cols = 0;
  double capture_ts = 0.0;
  double policy_dt = kDefaultPolicyDt;
  std::uint64_t action_id = 0;
  bool has_action_space = false;
  ActionSpace action_space = ActionSpace::kJointVelocity;
  // Position target row i belongs to start_ts + (i+1)*policy_dt. capture_ts
  // remains the observation timestamp for transport freshness checks.
  bool has_trajectory_start_ts = false;
  double trajectory_start_ts = 0.0;
  bool has_origin_joint_position = false;
  std::array<double, kJointDof> origin_joint_position{};
  bool stop_requested = false;

  float action(std::size_t row, std::size_t col) const {
    return actions.at(row * cols + col);
  }

  bool has_gripper_command() const {
    return cols >= kActionDimWithGripper;
  }
};

inline double wall_time_seconds() {
  using clock = std::chrono::system_clock;
  const auto now = clock::now().time_since_epoch();
  return std::chrono::duration<double>(now).count();
}

inline double steady_time_seconds() {
  using clock = std::chrono::steady_clock;
  const auto now = clock::now().time_since_epoch();
  return std::chrono::duration<double>(now).count();
}

inline float clamp_float(float value, float low, float high) {
  return std::min(std::max(value, low), high);
}

inline std::array<double, kJointDof> clamp_joint_position(std::array<double, kJointDof> q) {
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = std::min(std::max(q[i], kJointLimitsLow[i]), kJointLimitsHigh[i]);
  }
  return q;
}

inline std::array<float, kJointDof> clamp_joint_velocity_row(const float* action) {
  std::array<float, kJointDof> out{};
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = clamp_float(action[i], -kMaxJointVel, kMaxJointVel);
  }
  return out;
}

inline std::array<float, kActionDimWithGripper> clamp_action_droid(const float* action) {
  std::array<float, kActionDimWithGripper> out{};
  const auto joint_velocity = clamp_joint_velocity_row(action);
  for (std::size_t i = 0; i < joint_velocity.size(); ++i) {
    out[i] = joint_velocity[i];
  }
  out[7] = clamp_float(action[7], 0.0F, 1.0F);
  return out;
}

inline void validate_action_space(const ActionChunk& chunk, ActionSpace expected) {
  if (expected == ActionSpace::kJointPosition && !chunk.has_action_space) {
    throw std::invalid_argument("joint_position server requires explicit action_space");
  }
  if (chunk.action_space != expected) {
    throw std::invalid_argument(std::string("action_space mismatch: server=") +
                                action_space_name(expected) + ", packet=" +
                                action_space_name(chunk.action_space));
  }
}

inline const msgpack::object* map_find(const msgpack::object& obj, const std::string& key) {
  if (obj.type != msgpack::type::MAP) {
    throw std::runtime_error("msgpack object is not a map");
  }
  for (std::uint32_t i = 0; i < obj.via.map.size; ++i) {
    const auto& item = obj.via.map.ptr[i];
    if (item.key.type == msgpack::type::STR && item.key.as<std::string>() == key) {
      return &item.val;
    }
  }
  return nullptr;
}

inline const msgpack::object& require_key(const msgpack::object& obj, const std::string& key) {
  const msgpack::object* value = map_find(obj, key);
  if (value == nullptr) {
    throw std::runtime_error("missing msgpack key: " + key);
  }
  return *value;
}

inline std::pair<const char*, std::size_t> require_bin(const msgpack::object& obj,
                                                       const std::string& key) {
  const auto& value = require_key(obj, key);
  if (value.type == msgpack::type::BIN) {
    return {value.via.bin.ptr, value.via.bin.size};
  }
  if (value.type == msgpack::type::STR) {
    return {value.via.str.ptr, value.via.str.size};
  }
  throw std::runtime_error("msgpack key is not bin/str: " + key);
}

inline ActionChunk unpack_action_chunk(const char* data, std::size_t size) {
  msgpack::object_handle handle = msgpack::unpack(data, size);
  const msgpack::object& obj = handle.get();

  const auto& shape_obj = require_key(obj, "actions_shape");
  if (shape_obj.type != msgpack::type::ARRAY || shape_obj.via.array.size != 2) {
    throw std::runtime_error("actions_shape must be an array of length 2");
  }

  ActionChunk chunk;
  chunk.rows = shape_obj.via.array.ptr[0].as<std::size_t>();
  chunk.cols = shape_obj.via.array.ptr[1].as<std::size_t>();
  if (chunk.rows == 0 ||
      (chunk.cols != kActionDimJointVelocity && chunk.cols != kActionDimWithGripper)) {
    throw std::runtime_error("expected actions shape (N, 7) or (N, 8)");
  }

  const auto [actions_ptr, actions_bytes] = require_bin(obj, "actions");
  const std::size_t expected_bytes = chunk.rows * chunk.cols * sizeof(float);
  if (actions_bytes != expected_bytes) {
    throw std::runtime_error("actions byte size does not match actions_shape");
  }
  chunk.actions.resize(chunk.rows * chunk.cols);
  std::memcpy(chunk.actions.data(), actions_ptr, actions_bytes);

  chunk.capture_ts = require_key(obj, "capture_ts").as<double>();
  const msgpack::object* policy_dt = map_find(obj, "policy_dt");
  if (policy_dt != nullptr) {
    chunk.policy_dt = policy_dt->as<double>();
  }
  const msgpack::object* action_id = map_find(obj, "action_id");
  if (action_id != nullptr) {
    chunk.action_id = action_id->as<std::uint64_t>();
  }
  if (const auto* space = map_find(obj, "action_space")) {
    chunk.action_space = parse_action_space(space->as<std::string>());
    chunk.has_action_space = true;
  }
  if (const auto* start = map_find(obj, "trajectory_start_ts")) {
    chunk.trajectory_start_ts = start->as<double>();
    chunk.has_trajectory_start_ts = true;
  }
  if (const auto* stop = map_find(obj, "stop_requested")) {
    chunk.stop_requested = stop->as<bool>();
  }
  if (const auto* origin = map_find(obj, "origin_joint_position")) {
    if (origin->type != msgpack::type::ARRAY || origin->via.array.size != kJointDof) {
      throw std::invalid_argument("origin_joint_position must contain seven hardware radian values");
    }
    for (std::size_t i = 0; i < kJointDof; ++i) {
      chunk.origin_joint_position[i] = origin->via.array.ptr[i].as<double>();
      if (!std::isfinite(chunk.origin_joint_position[i])) {
        throw std::invalid_argument("origin_joint_position must be finite");
      }
    }
    chunk.has_origin_joint_position = true;
  }
  if (!std::isfinite(chunk.capture_ts) ||
      (chunk.has_trajectory_start_ts && !std::isfinite(chunk.trajectory_start_ts))) {
    throw std::invalid_argument("action timestamps must be finite");
  }
  for (float value : chunk.actions) {
    if (!std::isfinite(value)) throw std::invalid_argument("action values must be finite");
  }
  return chunk;
}

template <typename T>
inline void pack_bin(msgpack::packer<msgpack::sbuffer>& packer, const T* data, std::size_t count) {
  const auto bytes = static_cast<std::uint32_t>(sizeof(T) * count);
  packer.pack_bin(bytes);
  packer.pack_bin_body(reinterpret_cast<const char*>(data), bytes);
}

inline void validate_position_reference(const PositionReference& reference) {
  if (reference.count < 2 || reference.count > PositionReference::kMaxKnots ||
      !std::isfinite(reference.start_ts) || !std::isfinite(reference.policy_dt) ||
      !(reference.policy_dt > 0.0 && reference.policy_dt <= 1.0) ||
      std::abs(reference.times[0]) > 1e-10 || !std::isfinite(reference.valid_until_ts())) {
    throw std::invalid_argument("Invalid constrained position-reference clock or shape");
  }
  for (std::size_t row = 0; row < reference.count; ++row) {
    if (!std::isfinite(reference.times[row]) ||
        (row && !(reference.times[row] > reference.times[row - 1])) ||
        !std::isfinite(reference.gripper[row]) ||
        reference.gripper[row] < 0.F || reference.gripper[row] > 1.F) {
      throw std::invalid_argument("Invalid constrained position-reference time or gripper");
    }
    for (double q : reference.positions[row]) {
      if (!std::isfinite(q)) {
        throw std::invalid_argument("Constrained position-reference samples must be finite");
      }
    }
  }
}

inline std::string pack_robot_state(const RobotStateMsg& state) {
  if (!state.position_reference_backend.empty() && state.position_reference_backend != "native" &&
      state.position_reference_backend != "otg") {
    throw std::invalid_argument("Unknown position-reference backend");
  }
  if (!state.position_queue_mode.empty() && state.position_queue_mode != "rtc_suffix" &&
      state.position_queue_mode != "direct_suffix" && state.position_queue_mode != "blend") {
    throw std::invalid_argument("Unknown position queue mode");
  }
  if (state.has_position_reference) {
    validate_position_reference(state.position_reference);
    if (!state.has_execution_status ||
        state.position_reference.action_id != state.action_id ||
        state.position_reference.action_seq != state.action_seq) {
      throw std::invalid_argument("Constrained position-reference action ID/sequence does not match state");
    }
  }
  msgpack::sbuffer buffer;
  msgpack::packer<msgpack::sbuffer> packer(buffer);

  packer.pack_map(state.has_execution_status ? 6 : 5);
  packer.pack(std::string("eef_pos"));
  pack_bin(packer, state.eef_pos.data(), state.eef_pos.size());
  packer.pack(std::string("eef_quat_xyzw"));
  pack_bin(packer, state.eef_quat_xyzw.data(), state.eef_quat_xyzw.size());
  packer.pack(std::string("gripper_width"));
  packer.pack(state.gripper_width);
  packer.pack(std::string("joint_position"));
  pack_bin(packer, state.joint_position.data(), state.joint_position.size());
  packer.pack(std::string("capture_ts"));
  packer.pack(state.capture_ts);

  if (state.has_execution_status) {
    packer.pack(std::string("execution_status"));
    packer.pack_map(8 + static_cast<int>(state.has_action_space) + static_cast<int>(state.has_position_plan) +
                    static_cast<int>(state.has_position_reference) +
                    static_cast<int>(!state.position_reference_backend.empty()) +
                    static_cast<int>(!state.position_queue_mode.empty()) +
                    static_cast<int>(state.has_gripper_feedback));
    packer.pack(std::string("action_id"));
    packer.pack(state.action_id);
    packer.pack(std::string("action_seq"));
    packer.pack(state.action_seq);
    packer.pack(std::string("completed_rows"));
    packer.pack(state.completed_rows);
    packer.pack(std::string("total_rows"));
    packer.pack(state.total_rows);
    packer.pack(std::string("trajectory_active"));
    packer.pack(state.trajectory_active);
    packer.pack(std::string("control_error"));
    packer.pack(state.control_error);
    packer.pack(std::string("commanded_joint_position"));
    packer.pack(state.commanded_joint_position);
    packer.pack(std::string("joint_velocity"));
    packer.pack(state.joint_velocity);
    if (state.has_action_space) {
      packer.pack(std::string("action_space"));
      packer.pack(std::string(action_space_name(state.action_space)));
    }
    if (!state.position_reference_backend.empty()) {
      packer.pack(std::string("position_reference_backend"));
      packer.pack(state.position_reference_backend);
    }
    if (!state.position_queue_mode.empty()) {
      packer.pack(std::string("position_queue_mode"));
      packer.pack(state.position_queue_mode);
    }
    if (state.has_gripper_feedback) {
      const auto& g = state.gripper_feedback;
      packer.pack(std::string("gripper_feedback")); packer.pack_map(11);
      packer.pack(std::string("version")); packer.pack(std::string("gripper_feedback_v1"));
      packer.pack(std::string("available")); packer.pack(g.available);
      packer.pack(std::string("valid")); packer.pack(g.valid);
      packer.pack(std::string("fresh")); packer.pack(g.fresh);
      packer.pack(std::string("state_ts")); packer.pack(g.state_ts);
      packer.pack(std::string("age_sec")); packer.pack(g.age_sec);
      packer.pack(std::string("device_time_ms")); packer.pack(g.device_time_ms);
      packer.pack(std::string("is_grasped")); packer.pack(g.is_grasped);
      packer.pack(std::string("command_pending")); packer.pack(g.command_pending);
      packer.pack(std::string("close_latched")); packer.pack(g.close_latched);
      packer.pack(std::string("fault_latched")); packer.pack(g.fault_latched);
    }
    if (state.has_position_plan) {
      packer.pack(std::string("position_plan"));
      packer.pack_map(10);
      packer.pack(std::string("version")); packer.pack(std::string("time_aligned_queue_v1"));
      packer.pack(std::string("action_id")); packer.pack(state.action_id);
      packer.pack(std::string("start_ts")); packer.pack(state.position_plan.start_ts);
      packer.pack(std::string("policy_dt")); packer.pack(state.position_plan_dt);
      packer.pack(std::string("blend_duration")); packer.pack(state.position_plan.blend_duration);
      packer.pack(std::string("times"));
      packer.pack_array(static_cast<std::uint32_t>(state.position_plan.count));
      for (std::size_t i = 0; i < state.position_plan.count; ++i) packer.pack(state.position_plan.times[i]);
      packer.pack(std::string("positions"));
      packer.pack_array(static_cast<std::uint32_t>(state.position_plan.count));
      for (std::size_t i = 0; i < state.position_plan.count; ++i) packer.pack(state.position_plan.positions[i]);
      packer.pack(std::string("velocities"));
      packer.pack_array(static_cast<std::uint32_t>(state.position_plan.count));
      for (std::size_t i = 0; i < state.position_plan.count; ++i) packer.pack(state.position_plan.velocities[i]);
      packer.pack(std::string("gripper_targets"));
      packer.pack_array(static_cast<std::uint32_t>(state.position_gripper_count));
      for (std::size_t i = 0; i < state.position_gripper_count; ++i) packer.pack(state.position_gripper_targets[i]);
      packer.pack(std::string("gripper_origin")); packer.pack(state.position_gripper_origin);
    }
    if (state.has_position_reference) {
      const auto& reference = state.position_reference;
      packer.pack(std::string("position_reference"));
      packer.pack_map(11);
      packer.pack(std::string("version")); packer.pack(std::string("constrained_reference_v1"));
      packer.pack(std::string("prediction_kind")); packer.pack(std::string("no_future_replans"));
      packer.pack(std::string("action_id")); packer.pack(reference.action_id);
      packer.pack(std::string("action_seq")); packer.pack(reference.action_seq);
      packer.pack(std::string("start_ts")); packer.pack(reference.start_ts);
      packer.pack(std::string("policy_dt")); packer.pack(reference.policy_dt);
      packer.pack(std::string("times"));
      packer.pack_array(static_cast<std::uint32_t>(reference.count));
      for (std::size_t i = 0; i < reference.count; ++i) packer.pack(reference.times[i]);
      packer.pack(std::string("positions"));
      packer.pack_array(static_cast<std::uint32_t>(reference.count));
      for (std::size_t i = 0; i < reference.count; ++i) packer.pack(reference.positions[i]);
      packer.pack(std::string("gripper"));
      packer.pack_array(static_cast<std::uint32_t>(reference.count));
      for (std::size_t i = 0; i < reference.count; ++i) packer.pack(reference.gripper[i]);
      packer.pack(std::string("tail_hold")); packer.pack(reference.tail_hold);
      packer.pack(std::string("valid_until_ts")); packer.pack(reference.valid_until_ts());
    }
  }

  return std::string(buffer.data(), buffer.size());
}

inline std::array<float, 4> rotation_to_quat_xyzw(const std::array<double, 16>& transform) {
  const double r00 = transform[0];
  const double r01 = transform[4];
  const double r02 = transform[8];
  const double r10 = transform[1];
  const double r11 = transform[5];
  const double r12 = transform[9];
  const double r20 = transform[2];
  const double r21 = transform[6];
  const double r22 = transform[10];

  std::array<double, 4> q{};
  const double trace = r00 + r11 + r22;
  if (trace > 0.0) {
    const double s = std::sqrt(trace + 1.0) * 2.0;
    q = {(r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s};
  } else if (r00 > r11 && r00 > r22) {
    const double s = std::sqrt(1.0 + r00 - r11 - r22) * 2.0;
    q = {0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s};
  } else if (r11 > r22) {
    const double s = std::sqrt(1.0 + r11 - r00 - r22) * 2.0;
    q = {(r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s};
  } else {
    const double s = std::sqrt(1.0 + r22 - r00 - r11) * 2.0;
    q = {(r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s};
  }

  const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (norm < 1e-12) {
    return {0.0F, 0.0F, 0.0F, 1.0F};
  }
  return {static_cast<float>(q[0] / norm), static_cast<float>(q[1] / norm),
          static_cast<float>(q[2] / norm), static_cast<float>(q[3] / norm)};
}

inline std::array<double, kJointDof> integrate_joint_velocity(
    const ActionChunk& chunk,
    const std::array<double, kJointDof>& q_start) {
  std::array<double, kJointDof> q = q_start;
  for (std::size_t row = 0; row < chunk.rows; ++row) {
    const auto velocity = clamp_joint_velocity_row(&chunk.actions[row * chunk.cols]);
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] += static_cast<double>(velocity[i]) * chunk.policy_dt;
    }
    q = clamp_joint_position(q);
  }
  return q;
}

inline std::vector<std::array<double, kJointDof>> integrate_joint_velocity_waypoints(
    const ActionChunk& chunk,
    const std::array<double, kJointDof>& q_start) {
  std::array<double, kJointDof> q = q_start;
  std::vector<std::array<double, kJointDof>> waypoints;
  waypoints.reserve(chunk.rows);
  for (std::size_t row = 0; row < chunk.rows; ++row) {
    const auto velocity = clamp_joint_velocity_row(&chunk.actions[row * chunk.cols]);
    for (std::size_t i = 0; i < q.size(); ++i) {
      q[i] += static_cast<double>(velocity[i]) * chunk.policy_dt;
    }
    q = clamp_joint_position(q);
    waypoints.push_back(q);
  }
  return waypoints;
}

}  // namespace fr3
