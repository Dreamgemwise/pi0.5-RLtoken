#include "common.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

fr3::RobotStateMsg predicted_state() {
  fr3::RobotStateMsg state;
  state.has_execution_status = true;
  state.has_action_space = true;
  state.action_space = fr3::ActionSpace::kJointPosition;
  state.position_reference_backend = "otg";
  state.has_position_reference = true;
  state.action_id = std::numeric_limits<std::uint64_t>::max();
  state.action_seq = std::numeric_limits<std::uint64_t>::max() - 1;
  auto& prediction = state.position_reference;
  prediction.action_id = state.action_id;
  prediction.action_seq = state.action_seq;
  prediction.start_ts = 1794461528.7716732;
  state.capture_ts = prediction.start_ts + .2;
  prediction.count = prediction.kMaxKnots;
  prediction.tail_hold = false;
  const std::array<double, 7> initial{{.1, .2, .3, -2.2, .1, 2.2, 1.1}};
  for (std::size_t i = 0; i < prediction.count; ++i) {
    prediction.times[i] = i * prediction.policy_dt;
    prediction.positions[i] = initial;
    prediction.positions[i][0] += .04 * prediction.times[i];
    prediction.gripper[i] = static_cast<float>(.1 * prediction.times[i]);
  }
  return state;
}

void complete_prediction_roundtrip() {
  const auto state = predicted_state();
  const auto bytes = fr3::pack_robot_state(state);
  std::size_t offset = 0;
  const auto handle = msgpack::unpack(bytes.data(), bytes.size(), offset);
  require(offset == bytes.size(), "Unexpected trailing MessagePack data");
  const auto& status = fr3::require_key(handle.get(), "execution_status");
  require(status.via.map.size == 11, "Backend and prediction changed status map shape");
  require(fr3::require_key(status, "position_reference_backend").as<std::string>() == "otg", "Backend marker lost");
  const auto& reference = fr3::require_key(status, "position_reference");
  require(reference.via.map.size == 11, "Position reference field count is incorrect");
  require(fr3::require_key(reference, "version").as<std::string>() == "constrained_reference_v1", "Reference version lost");
  require(fr3::require_key(reference, "prediction_kind").as<std::string>() == "no_future_replans", "Prediction semantics lost");
  require(fr3::require_key(reference, "action_id").as<std::uint64_t>() == state.action_id, "64-bit action ID rounded");
  require(fr3::require_key(reference, "action_seq").as<std::uint64_t>() == state.action_seq, "64-bit action sequence rounded");
  const auto& q = fr3::require_key(reference, "positions");
  const auto& times = fr3::require_key(reference, "times");
  const auto& grip = fr3::require_key(reference, "gripper");
  require(q.via.array.size == 64 && times.via.array.size == 64 && grip.via.array.size == 64, "Prediction dimensions changed");
  for (std::size_t i = 0; i < state.position_reference.count; ++i) {
    require(times.via.array.ptr[i].as<double>() == state.position_reference.times[i], "Reference sample clock changed");
    require(q.via.array.ptr[i].via.array.size == 7, "Reference joint width changed");
    for (std::size_t j = 0; j < 7; ++j)
      require(q.via.array.ptr[i].via.array.ptr[j].as<double>() == state.position_reference.positions[i][j], "Reference double sample rounded");
    require(grip.via.array.ptr[i].as<float>() == state.position_reference.gripper[i], "Gripper schedule changed");
  }
  require(fr3::require_key(reference, "valid_until_ts").as<double>() == state.position_reference.valid_until_ts(), "Prediction endpoint clock changed");
  require(!fr3::require_key(reference, "tail_hold").as<bool>(), "Unsettled reference must not imply tail hold");
}

void pending_prediction_retains_backend_and_legacy_schema_remains_valid() {
  auto state = predicted_state();
  state.has_position_reference = false;
  const auto bytes = fr3::pack_robot_state(state);
  const auto handle = msgpack::unpack(bytes.data(), bytes.size());
  const auto& status = fr3::require_key(handle.get(), "execution_status");
  require(fr3::map_find(status, "position_reference") == nullptr, "Pending predictions must be omitted");
  require(fr3::require_key(status, "position_reference_backend").as<std::string>() == "otg", "Pending state must still advertise OTG");
  fr3::RobotStateMsg legacy;
  const auto legacy_bytes = fr3::pack_robot_state(legacy);
  const auto legacy_handle = msgpack::unpack(legacy_bytes.data(), legacy_bytes.size());
  require(legacy_handle.get().via.map.size == 5, "Readonly legacy state schema changed");
}

void queue_mode_is_explicit_without_breaking_legacy_feedback() {
  for (const auto* mode : {"rtc_suffix", "direct_suffix", "blend"}) {
    auto state = predicted_state();
    state.position_queue_mode = mode;
    const auto bytes = fr3::pack_robot_state(state);
    std::size_t offset = 0;
    const auto handle = msgpack::unpack(bytes.data(), bytes.size(), offset);
    require(offset == bytes.size(), "Queue mode broke MessagePack map length");
    const auto& status = fr3::require_key(handle.get(), "execution_status");
    require(status.via.map.size == 12, "Explicit queue mode must add exactly one status field");
    require(fr3::require_key(status, "position_queue_mode").as<std::string>() == mode,
            "Client cannot identify queue adoption policy");
    require(fr3::require_key(status, "action_id").as<std::uint64_t>() == state.action_id,
            "Queue mode changed coherent action ID");
  }
  auto malformed = predicted_state();
  malformed.position_queue_mode = "auto";
  bool rejected = false;
  try { (void)fr3::pack_robot_state(malformed); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "Unknown queue policy was advertised to the client");
}

void malformed_predictions_are_never_packed() {
  for (int corruption = 0; corruption < 10; ++corruption) {
    auto state = predicted_state();
    auto& p = state.position_reference;
    switch (corruption) {
      case 0: ++p.action_seq; break;
      case 1: --p.action_id; break;
      case 2: p.count = 1; break;
      case 3: p.count = 65; break;
      case 4: p.start_ts = std::numeric_limits<double>::quiet_NaN(); break;
      case 5: p.times[1] = p.times[0]; break;
      case 6: p.times[0] = .01; break;
      case 7: p.positions[3][5] = std::numeric_limits<double>::infinity(); break;
      case 8: p.gripper[2] = 1.1F; break;
      case 9: state.position_reference_backend = "raw_proposal"; break;
    }
    bool rejected = false;
    try { (void)fr3::pack_robot_state(state); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Malformed prediction was serialized");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    complete_prediction_roundtrip();
    pending_prediction_retains_backend_and_legacy_schema_remains_valid();
    queue_mode_is_explicit_without_breaking_legacy_feedback();
    malformed_predictions_are_never_packed();
    if (argc == 2) {
      const auto bytes = fr3::pack_robot_state(predicted_state());
      std::ofstream fixture(argv[1], std::ios::binary);
      fixture.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      require(static_cast<bool>(fixture), "Cannot write optional cross-language fixture");
    }
    std::cout << "Constrained position-reference feedback tests passed\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
