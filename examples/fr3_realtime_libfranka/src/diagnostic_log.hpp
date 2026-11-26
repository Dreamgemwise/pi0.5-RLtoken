#pragma once

// Optional diagnostics. Fixed-size snapshots cross the existing state mutex;
// all formatting, file writes, and flushes occur outside the servo callback.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>

#include <franka/robot_state.h>

#include "common.hpp"

namespace fr3 {

struct ControlDiagnosticSnapshot {
  double capture_ts = 0.0;
  double period_sec = 0.0;
  double robot_time_sec = 0.0;
  std::uint64_t control_tick = 0;
  std::uint64_t action_seq = 0;
  double action_capture_ts = 0.0;
  double action_accepted_ts = 0.0;
  bool position_rtc_suffix = false;
  bool position_direct_suffix = false;
  double position_adoption_ts = 0.0;
  double position_adoption_age = 0.0;
  std::size_t position_first_row = 0;
  double policy_dt = 0.0;
  std::size_t row_before = 0;
  std::size_t row_after = 0;
  bool trajectory_active = false;
  int robot_mode = 0;
  bool current_errors = false;
  bool last_motion_errors = false;
  bool cartesian_reflex = false;
  bool joint_reflex = false;
  double command_success_rate = 0.0;
  std::array<double, 7> q{}, dq{}, q_d{}, dq_d{}, ddq_d{};
  std::array<double, 7> previous_sent_q{}, target_q{}, sent_q{}, filtered_velocity{};
  std::array<double, 6> wrench{}, cartesian_collision{};
  std::array<double, 7> tau_ext{}, joint_collision{};
  std::array<double, 16> O_T_EE{};
  bool constrained_reference = false;
  double reference_calculation_us = 0.0, reference_calculation_max_us = 0.0;
  std::array<double,7> reference_discrete_velocity{}, reference_discrete_acceleration{};
};

struct GripperDiagnosticSnapshot {
  double width = kGripperMaxWidth;
  double state_ts = 0.0;
  bool state_valid = false;
  bool is_grasped = false;
  bool available = false;
  bool close_latched = false;
  bool pending = false;
  bool desired_closed = false;
  double state_age = -1.;
  std::uint64_t device_time_ms = 0;
  bool feedback_fresh = false, feedback_fault_latched = false;
};

class DiagnosticLog {
 public:
  explicit DiagnosticLog(const std::string& path, ActionSpace action_space = ActionSpace::kJointVelocity)
      : path_(path) {
    if (!enabled()) {
      return;
    }
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
      std::filesystem::create_directories(parent);
    }
    open(telemetry_, path);
    open(actions_, path + ".actions.csv");
    open(events_, path + ".events.jsonl");
    telemetry_ << "capture_ts_unix,write_ts_unix,control_tick,period_sec,robot_time_sec,action_seq,"
                  "action_capture_ts_unix,action_accepted_ts_unix,action_age_sec,policy_dt_sec,"
                  "row_before,row_after,trajectory_active,robot_mode,current_errors,last_motion_errors,"
                  "cartesian_reflex,joint_reflex,control_command_success_rate";
    header_array<7>(telemetry_, "q");
    header_array<7>(telemetry_, "dq");
    header_array<7>(telemetry_, "q_d");
    header_array<7>(telemetry_, "dq_d");
    header_array<7>(telemetry_, "ddq_d");
    header_array<7>(telemetry_, "previous_sent_q");
    header_array<7>(telemetry_, "target_q_before_rate_limit");
    header_array<7>(telemetry_, "sent_q");
    header_array<7>(telemetry_, "filtered_velocity");
    header_array<6>(telemetry_, "O_F_ext_hat_K");
    header_array<7>(telemetry_, "tau_ext_hat_filtered");
    header_array<6>(telemetry_, "cartesian_collision");
    header_array<7>(telemetry_, "joint_collision");
    header_array<16>(telemetry_, "O_T_EE");
    telemetry_ << ",gripper_available,gripper_width_m,gripper_state_ts_unix,gripper_state_age_sec,"
                  "gripper_state_valid,gripper_is_grasped,gripper_close_latched,gripper_pending,"
                  "gripper_desired_closed,constrained_reference,reference_calculation_us,reference_calculation_max_us";
    header_array<7>(telemetry_, "reference_discrete_velocity");
    header_array<7>(telemetry_, "reference_discrete_acceleration");
    telemetry_ << ",gripper_device_time_ms,gripper_feedback_fresh,gripper_feedback_fault_latched,"
                  "position_queue_mode,position_adoption_ts_unix,position_adoption_age_sec,position_first_row\n";
    actions_ << "accepted_ts_unix,capture_ts_unix,action_seq,rows,cols,policy_dt_sec,row";
    header_array<7>(actions_, action_space == ActionSpace::kJointPosition ? "raw_joint_position" : "raw_velocity");
    header_array<7>(actions_, action_space == ActionSpace::kJointPosition ? "clamped_joint_position" : "clamped_velocity");
    actions_ << ",has_gripper,raw_gripper,scheduled_gripper_for_row\n";
    telemetry_.flush();
    actions_.flush();
    event("info", "diagnostics_open", "100 Hz sampled control telemetry; all accepted action rows; no servo disk I/O");
    if (!telemetry_ || !actions_ || !events_) {
      throw std::runtime_error("cannot write diagnostic log headers before robot connection: " + path);
    }
  }

  bool enabled() const { return !path_.empty(); }
  const std::string& path() const { return path_; }

  // Called only by the non-real-time publisher thread, after releasing state_mutex_.
  void write_sample(const ControlDiagnosticSnapshot& s, const GripperDiagnosticSnapshot& g) {
    if (!enabled() || s.control_tick == last_tick_) {
      return;
    }
    last_tick_ = s.control_tick;
    const double now = wall_time_seconds();
    telemetry_ << s.capture_ts << ',' << now << ',' << s.control_tick << ',' << s.period_sec
               << ',' << s.robot_time_sec << ',' << s.action_seq << ',' << s.action_capture_ts
               << ',' << s.action_accepted_ts << ','
               << (s.action_seq ? s.capture_ts - s.action_capture_ts : -1.0) << ',' << s.policy_dt
               << ',' << s.row_before << ',' << s.row_after << ',' << s.trajectory_active
               << ',' << s.robot_mode << ',' << s.current_errors << ',' << s.last_motion_errors
               << ',' << s.cartesian_reflex << ',' << s.joint_reflex << ',' << s.command_success_rate;
    values(telemetry_, s.q); values(telemetry_, s.dq); values(telemetry_, s.q_d);
    values(telemetry_, s.dq_d); values(telemetry_, s.ddq_d);
    values(telemetry_, s.previous_sent_q); values(telemetry_, s.target_q); values(telemetry_, s.sent_q);
    values(telemetry_, s.filtered_velocity); values(telemetry_, s.wrench); values(telemetry_, s.tau_ext);
    values(telemetry_, s.cartesian_collision); values(telemetry_, s.joint_collision); values(telemetry_, s.O_T_EE);
    telemetry_ << ',' << g.available << ',' << g.width << ',' << g.state_ts << ','
               << g.state_age << ',' << g.state_valid
               << ',' << g.is_grasped << ',' << g.close_latched << ',' << g.pending
               << ',' << g.desired_closed << ',' << s.constrained_reference << ','
               << s.reference_calculation_us << ',' << s.reference_calculation_max_us;
    values(telemetry_,s.reference_discrete_velocity);
    values(telemetry_,s.reference_discrete_acceleration);
    telemetry_ << ',' << g.device_time_ms << ',' << g.feedback_fresh << ',' << g.feedback_fault_latched
               << ',' << (s.position_direct_suffix ? "direct_suffix" : s.position_rtc_suffix ? "rtc_suffix" : "blend") << ',' << s.position_adoption_ts
               << ',' << s.position_adoption_age << ',' << s.position_first_row << '\n';
    if (++sample_count_ % 100 == 0) {
      telemetry_.flush();
    }
    if (!telemetry_ && !write_error_reported_) {
      write_error_reported_ = true;
      std::cerr << "Diagnostic telemetry write failed: " << path_ << "\n";
      event("error", "telemetry_write_failed", path_);
    }
  }

  // Called only by the action receiver thread, never under action_mutex_.
  void write_actions(const ActionChunk& chunk, std::uint64_t seq, double accepted_ts) {
    if (!enabled()) {
      return;
    }
    for (std::size_t row = 0; row < chunk.rows; ++row) {
      actions_ << accepted_ts << ',' << chunk.capture_ts << ',' << seq << ',' << chunk.rows
               << ',' << chunk.cols << ',' << chunk.policy_dt << ',' << row;
      for (std::size_t i = 0; i < kJointDof; ++i) {
        actions_ << ',' << chunk.action(row, i);
      }
      if (chunk.action_space == ActionSpace::kJointPosition) {
        std::array<double, kJointDof> position{};
        for (std::size_t i = 0; i < kJointDof; ++i) position[i] = chunk.action(row, i);
        values(actions_, clamp_joint_position(position));
      } else {
        values(actions_, clamp_joint_velocity_row(&chunk.actions[row * chunk.cols]));
      }
      actions_ << ',' << chunk.has_gripper_command() << ',';
      if (chunk.has_gripper_command()) {
        actions_ << chunk.action(row, 7);
      }
      actions_ << ',';
      if (chunk.has_gripper_command()) {
        actions_ << clamp_float(chunk.action(row, 7), 0.0F, 1.0F);
      }
      actions_ << '\n';
    }
    actions_.flush();
    if (!actions_ && !action_write_error_reported_) {
      action_write_error_reported_ = true;
      std::cerr << "Diagnostic action log write failed: " << path_ << ".actions.csv\n";
      event("error", "action_log_write_failed", path_ + ".actions.csv");
    }
  }

  // Non-real-time events may originate from the action and gripper threads.
  void event(const char* level, const char* name, const std::string& message) {
    if (!enabled()) {
      return;
    }
    std::lock_guard<std::mutex> lock(event_mutex_);
    events_ << "{\"ts_unix\":" << wall_time_seconds() << ",\"level\":" << quote(level)
            << ",\"event\":" << quote(name) << ",\"message\":" << quote(message) << "}\n";
    events_.flush();
  }

  void save_native_log(const std::string& csv) {
    if (!enabled()) {
      return;
    }
    std::ofstream output(path_ + ".native.csv");
    output << csv;
    output.flush();
    event(output ? "info" : "error", "native_exception_log", path_ + ".native.csv");
  }

  void flush() {
    if (enabled()) {
      telemetry_.flush();
      actions_.flush();
      std::lock_guard<std::mutex> lock(event_mutex_);
      events_.flush();
    }
  }

 private:
  static void open(std::ofstream& stream, const std::string& path) {
    stream.open(path);
    if (!stream) {
      throw std::runtime_error("cannot open diagnostic log before robot connection: " + path);
    }
    stream << std::setprecision(17);
  }
  template <std::size_t N>
  static void header_array(std::ostream& stream, const char* prefix) {
    for (std::size_t i = 0; i < N; ++i) {
      stream << ',' << prefix << '_' << i;
    }
  }
  template <typename T, std::size_t N>
  static void values(std::ostream& stream, const std::array<T, N>& values) {
    for (const auto value : values) {
      stream << ',' << value;
    }
  }
  static std::string quote(const std::string& value) {
    std::ostringstream output;
    output << '"';
    for (const unsigned char c : value) {
      switch (c) {
        case '"': output << "\\\""; break;
        case '\\': output << "\\\\"; break;
        case '\n': output << "\\n"; break;
        case '\r': output << "\\r"; break;
        case '\t': output << "\\t"; break;
        default:
          if (c < 0x20) {
            output << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
          } else {
            output << c;
          }
      }
    }
    output << '"';
    return output.str();
  }

  std::string path_;
  std::ofstream telemetry_, actions_, events_;
  std::mutex event_mutex_;
  std::uint64_t last_tick_ = 0;
  std::uint64_t sample_count_ = 0;
  bool write_error_reported_ = false;
  bool action_write_error_reported_ = false;
};

}  // namespace fr3
