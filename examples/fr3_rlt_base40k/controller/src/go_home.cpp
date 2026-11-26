#include "common.hpp"
#include "gripper_reset.hpp"

#include <atomic>
#include <cstdlib>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <franka/control_types.h>
#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
  g_stop.store(true);
}

constexpr std::array<double, 7> kHomeJoints{{0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785}};

struct Args {
  std::string robot_ip = "172.16.0.2";
  double time_to_go = 8.0;
  bool no_gripper = false;
  bool ignore_realtime_check = false;
  bool dry_run = false;
  std::string target_joints_file;
  std::string diagnostic_log;
  std::array<double, 7> target_joints = kHomeJoints;
  franka::ControllerMode controller_mode = franka::ControllerMode::kCartesianImpedance;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--robot-ip 172.16.0.2] [--time-to-go 8.0]\n"
            << "       [--no-gripper] [--ignore-realtime-check]\n"
            << "       [--controller-mode cartesian|joint]\n";
  std::cerr << "       [--target-joints-file <file-with-7-raw-radian-values>] [--dry-run]\n"
            << "       [--diagnostic-log <csv-file>]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    auto require_value = [&](const std::string& option) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + option);
      }
      return argv[++i];
    };
    if (key == "--robot-ip") {
      args.robot_ip = require_value(key);
    } else if (key == "--time-to-go") {
      args.time_to_go = std::stod(require_value(key));
    } else if (key == "--no-gripper") {
      args.no_gripper = true;
    } else if (key == "--target-joints-file") {
      args.target_joints_file = require_value(key);
    } else if (key == "--diagnostic-log") {
      args.diagnostic_log = require_value(key);
    } else if (key == "--dry-run") {
      args.dry_run = true;
    } else if (key == "--ignore-realtime-check") {
      args.ignore_realtime_check = true;
    } else if (key == "--controller-mode") {
      const std::string mode = require_value(key);
      if (mode == "joint") {
        args.controller_mode = franka::ControllerMode::kJointImpedance;
      } else if (mode == "cartesian") {
        args.controller_mode = franka::ControllerMode::kCartesianImpedance;
      } else {
        throw std::runtime_error("unknown controller mode: " + mode);
      }
    } else if (key == "--help" || key == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + key);
    }
  }
  if (!std::isfinite(args.time_to_go) || args.time_to_go <= 0.0) {
    throw std::runtime_error("--time-to-go must be finite and positive");
  }
  if (!args.target_joints_file.empty()) {
    std::ifstream target(args.target_joints_file);
    for (std::size_t i = 0; i < args.target_joints.size(); ++i) {
      if (!(target >> args.target_joints[i]) || !std::isfinite(args.target_joints[i]) ||
          args.target_joints[i] < fr3::kJointLimitsLow[i] ||
          args.target_joints[i] > fr3::kJointLimitsHigh[i]) {
        throw std::runtime_error("Invalid joint target file or joint outside soft limits");
      }
    }
    std::string extra;
    if (target >> extra) {
      throw std::runtime_error("Joint target file must contain exactly seven numbers");
    }
  }
  return args;
}

const char* robot_mode_name(franka::RobotMode mode) {
  switch (mode) {
    case franka::RobotMode::kIdle: return "idle";
    case franka::RobotMode::kMove: return "move";
    case franka::RobotMode::kGuiding: return "guiding";
    case franka::RobotMode::kReflex: return "reflex";
    case franka::RobotMode::kUserStopped: return "user_stopped";
    case franka::RobotMode::kAutomaticErrorRecovery: return "automatic_error_recovery";
    default: return "other";
  }
}

void print_state_summary(const char* label, const franka::RobotState& state) {
  std::cout << label << ": robot_time_s=" << state.time.toSec()
            << ", mode=" << robot_mode_name(state.robot_mode)
            << ", command_success_rate=" << state.control_command_success_rate
            << ", current_errors=" << static_cast<std::string>(state.current_errors)
            << ", last_motion_errors=" << static_cast<std::string>(state.last_motion_errors)
            << ", q_rad=[";
  for (std::size_t i = 0; i < state.q.size(); ++i) {
    std::cout << (i == 0 ? "" : ", ") << state.q[i];
  }
  std::cout << "]\n";
}

// Allocate the complete sample buffer before entering robot.control. The callback
// copies fixed-size values only; file writes and error-string formatting happen
// after control has returned, including on the exception path.
class HomeDiagnostics {
 public:
  HomeDiagnostics(const std::string& path, double duration) : path_(path), output_(path) {
    if (!output_) {
      throw std::runtime_error("Cannot open diagnostic log: " + path);
    }
    const auto capacity = static_cast<std::size_t>(std::ceil(std::min(duration, 600.0) * 100.0)) + 2;
    samples_.resize(capacity);
    output_ << "sample,capture_ts,elapsed_s,robot_time_s,robot_mode,control_command_success_rate";
    for (const auto& group : {"q", "dq", "q_d", "dq_d", "ddq_d", "q_command"}) {
      for (std::size_t i = 0; i < 7; ++i) output_ << ',' << group << '_' << i;
    }
    for (std::size_t i = 0; i < 6; ++i) output_ << ",O_F_ext_hat_K_" << i;
    for (std::size_t i = 0; i < 7; ++i) output_ << ",tau_ext_hat_filtered_" << i;
    for (std::size_t i = 0; i < 6; ++i) output_ << ",cartesian_collision_" << i;
    for (std::size_t i = 0; i < 16; ++i) output_ << ",O_T_EE_" << i;
    output_ << ",current_errors,last_motion_errors\n";
    output_.flush();
    if (!output_) throw std::runtime_error("Cannot write diagnostic header: " + path);
  }

  void capture(const franka::RobotState& state, const std::array<double, 7>& command,
               double elapsed, bool final_sample) {
    if (!first_state_) first_state_ = state;
    last_state_ = state;
    if (elapsed < next_sample_s_ && !final_sample) return;
    next_sample_s_ = elapsed + 0.01;
    if (count_ >= samples_.size()) {
      ++dropped_;
      return;
    }
    auto& sample = samples_[count_++];
    sample.capture_ts = fr3::wall_time_seconds();
    sample.elapsed_s = elapsed;
    sample.robot_time_s = state.time.toSec();
    sample.mode = state.robot_mode;
    sample.success_rate = state.control_command_success_rate;
    sample.q = state.q;
    sample.dq = state.dq;
    sample.q_d = state.q_d;
    sample.dq_d = state.dq_d;
    sample.ddq_d = state.ddq_d;
    sample.command = command;
    sample.wrench = state.O_F_ext_hat_K;
    sample.tau_ext = state.tau_ext_hat_filtered;
    sample.collision = state.cartesian_collision;
    sample.pose = state.O_T_EE;
    sample.current_errors = state.current_errors;
    sample.last_errors = state.last_motion_errors;
  }

  void finish() noexcept {
    if (finished_) return;
    finished_ = true;
    try {
      if (first_state_) print_state_summary("First control state", *first_state_);
      if (last_state_) print_state_summary("Last control state", *last_state_);
      output_ << std::setprecision(17);
      for (std::size_t index = 0; index < count_; ++index) {
        const auto& s = samples_[index];
        output_ << index << ',' << s.capture_ts << ',' << s.elapsed_s << ',' << s.robot_time_s
                << ',' << robot_mode_name(s.mode) << ',' << s.success_rate;
        for (const auto& values : {s.q, s.dq, s.q_d, s.dq_d, s.ddq_d, s.command}) write_array(values);
        write_array(s.wrench);
        write_array(s.tau_ext);
        write_array(s.collision);
        write_array(s.pose);
        output_ << ',' << csv_quote(static_cast<std::string>(s.current_errors)) << ','
                << csv_quote(static_cast<std::string>(s.last_errors)) << '\n';
      }
      output_.flush();
      if (!output_) {
        std::cerr << "Diagnostic write failed: " << path_ << '\n';
      } else {
        std::cout << "Home diagnostic saved: " << path_ << ", samples=" << count_
                  << ", buffer_dropped=" << dropped_ << '\n';
      }
    } catch (const std::exception& exc) {
      std::cerr << "Diagnostic finalization failed: " << exc.what() << '\n';
    }
  }

  void save_native_log(const franka::ControlException& exc) noexcept {
    try {
      std::ofstream native(path_ + ".native.csv");
      native << franka::logToCSV(exc.log);
      native.flush();
      if (!native) throw std::runtime_error("Cannot write native control log");
      std::cout << "Native libfranka exception log: " << path_ << ".native.csv, records="
                << exc.log.size() << '\n';
      if (!exc.log.empty()) print_state_summary("Native final state", exc.log.back().state);
    } catch (const std::exception& error) {
      std::cerr << "Native exception log failed: " << error.what() << '\n';
    }
  }

  ~HomeDiagnostics() { finish(); }

 private:
  struct Sample {
    double capture_ts{}, elapsed_s{}, robot_time_s{}, success_rate{};
    franka::RobotMode mode = franka::RobotMode::kOther;
    std::array<double, 7> q{}, dq{}, q_d{}, dq_d{}, ddq_d{}, command{}, tau_ext{};
    std::array<double, 6> wrench{}, collision{};
    std::array<double, 16> pose{};
    franka::Errors current_errors{}, last_errors{};
  };

  static std::string csv_quote(const std::string& value) {
    std::string out = "\"";
    for (char c : value) {
      if (c == '"') out += '"';
      out += c;
    }
    return out + '"';
  }

  template <std::size_t N>
  void write_array(const std::array<double, N>& values) {
    for (double value : values) output_ << ',' << value;
  }

  std::string path_;
  std::ofstream output_;
  std::vector<Sample> samples_;
  std::optional<franka::RobotState> first_state_, last_state_;
  std::size_t count_ = 0, dropped_ = 0;
  double next_sample_s_ = 0.0;
  bool finished_ = false;
};

void set_collision_behavior(franka::Robot& robot) {
  const std::array<double, 7> lower_torque{{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}};
  const std::array<double, 7> upper_torque{{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}};
  const std::array<double, 6> lower_force{{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}};
  const std::array<double, 6> upper_force{{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}};
  robot.setCollisionBehavior(lower_torque, upper_torque, lower_force, upper_force);
}

double smoothstep5(double t) {
  t = std::min(std::max(t, 0.0), 1.0);
  return 10.0 * std::pow(t, 3) - 15.0 * std::pow(t, 4) + 6.0 * std::pow(t, 5);
}

void open_gripper(const Args& args) {
  if (args.no_gripper) {
    std::cout << "Gripper: skipped (--no-gripper); current gripper state retained\n";
    return;
  }
  std::cout << "Gripper: connecting; requested open width_m=" << fr3::kGripperMaxWidth
            << ", speed_m_s=" << fr3::kGripperGraspSpeed << "; waiting before arm motion\n";
  franka::Gripper gripper(args.robot_ip);
  const auto state = fr3::replay::open_gripper_for_reset(gripper, [] { return g_stop.load(); });
  std::cout << "Gripper: open completed, width_m=" << state.width << ", success=1\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  std::cout << std::unitbuf;

  const char* stage = "parse_arguments";
  bool initialized = false;
  std::size_t control_callbacks = 0;
  double elapsed = 0.0;
  std::unique_ptr<HomeDiagnostics> diagnostics;

  try {
    const Args args = parse_args(argc, argv);
    std::cout << "Target source: "
              << (args.target_joints_file.empty() ? "standard home" : args.target_joints_file)
              << "\nTarget raw joints (rad):" << std::setprecision(10);
    for (double value : args.target_joints) {
      std::cout << " " << value;
    }
    std::cout << "\nMotion duration: " << args.time_to_go << "s\n"
              << "Controller: "
              << (args.controller_mode == franka::ControllerMode::kCartesianImpedance ? "cartesian" : "joint")
              << ", realtime_check=" << (args.ignore_realtime_check ? "ignore" : "enforce")
              << ", gripper=" << (args.no_gripper ? "untouched" : "open") << '\n';
    stage = "initialize_diagnostic_log";
    if (!args.diagnostic_log.empty()) {
      diagnostics = std::make_unique<HomeDiagnostics>(args.diagnostic_log, args.time_to_go);
      std::cout << "Home diagnostic: " << args.diagnostic_log
                << ", sample_hz<=100, writes deferred until control returns\n";
    }
    if (args.dry_run) {
      std::cout << "Preview only: no robot or gripper connection opened\n";
      return 0;
    }
    stage = "connect_robot";
    std::cout << "Stage connect_robot: connecting to Franka " << args.robot_ip << " with C++ libfranka\n";
    franka::Robot robot(args.robot_ip, args.ignore_realtime_check ? franka::RealtimeConfig::kIgnore
                                                                  : franka::RealtimeConfig::kEnforce);
    std::cout << "Stage connect_robot: completed\n";
    stage = "set_collision_behavior";
    std::cout << "Stage set_collision_behavior: begin (existing thresholds retained)\n";
    set_collision_behavior(robot);
    std::cout << "Stage set_collision_behavior: completed\n";
    stage = "gripper";
    open_gripper(args);
    if (g_stop.load()) throw std::runtime_error("Interrupted before home motion");

    std::array<double, 7> q_start{};
    stage = "robot_control";
    std::cout << "Stage robot_control: moving to "
              << (args.target_joints_file.empty() ? "standard home" : "file target")
              << " over " << args.time_to_go << "s\n";

    robot.control(
        [&](const franka::RobotState& state, franka::Duration period) -> franka::JointPositions {
          ++control_callbacks;
          if (!initialized) {
            q_start = state.q_d;
            initialized = true;
          }

          elapsed += period.toSec();
          const double tau = std::min(1.0, elapsed / args.time_to_go);
          const double blend = smoothstep5(tau);

          std::array<double, 7> q_cmd{};
          for (std::size_t i = 0; i < 7; ++i) {
            q_cmd[i] = q_start[i] + blend * (args.target_joints[i] - q_start[i]);
          }

          franka::JointPositions command(q_cmd);
          const bool finished = g_stop.load() || tau >= 1.0;
          if (diagnostics) diagnostics->capture(state, q_cmd, elapsed, finished);
          if (finished) {
            return franka::MotionFinished(command);
          }
          return command;
        },
        args.controller_mode);
    stage = "completed";
    std::cout << "Motion finished: reason=" << (g_stop.load() ? "signal" : "target_time_reached")
              << ", elapsed_s=" << elapsed << ", control_callbacks=" << control_callbacks << '\n';
    if (diagnostics) diagnostics->finish();
  } catch (const std::exception& exc) {
    const char* type = "std::exception";
    if (dynamic_cast<const franka::ControlException*>(&exc)) type = "franka::ControlException";
    else if (dynamic_cast<const franka::NetworkException*>(&exc)) type = "franka::NetworkException";
    else if (dynamic_cast<const franka::CommandException*>(&exc)) type = "franka::CommandException";
    else if (dynamic_cast<const franka::RealtimeException*>(&exc)) type = "franka::RealtimeException";
    else if (dynamic_cast<const franka::ProtocolException*>(&exc)) type = "franka::ProtocolException";
    else if (dynamic_cast<const franka::IncompatibleVersionException*>(&exc)) type = "franka::IncompatibleVersionException";
    else if (dynamic_cast<const franka::InvalidOperationException*>(&exc)) type = "franka::InvalidOperationException";
    std::cerr << "go_home failed: stage=" << stage << ", exception=" << type
              << ", control_callbacks=" << control_callbacks << ", elapsed_s=" << elapsed
              << ", message=" << exc.what() << '\n';
    if (diagnostics) {
      if (const auto* control = dynamic_cast<const franka::ControlException*>(&exc)) {
        diagnostics->save_native_log(*control);
      }
      diagnostics->finish();
    }
    if (std::string(stage) == "parse_arguments") usage(argv[0]);
    return 1;
  }

  return 0;
}
