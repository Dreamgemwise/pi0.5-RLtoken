#include "common.hpp"
#include "diagnostic_log.hpp"
#include "gripper_command_queue.hpp"
#include "joint_velocity_trajectory.hpp"
#include "joint_position_trajectory.hpp"
#include "joint_position_limiter.hpp"
#include "joint_position_reference.hpp"
#include "position_reference_prediction.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <csignal>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <franka/control_types.h>
#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/lowpass_filter.h>
#include <franka/rate_limiting.h>
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <zmq.hpp>

namespace {

std::atomic<bool> g_stop{false};
const char* g_failure_phase = "parse_arguments";

void handle_signal(int) {
  g_stop.store(true);
}

struct Args {
  std::string robot_ip;
  std::string bind = "0.0.0.0";
  bool no_gripper = false;
  bool check_config = false;
  bool ignore_realtime_check = false;
  double dynamics_factor = 0.05;
  std::optional<double> position_acceleration_factor;
  std::optional<double> position_jerk_factor;
  double ema_alpha = 0.1;
  std::size_t position_overlap_steps = 0;
  std::size_t position_min_overlap_steps = 4;
  // Legacy direct C++ invocations retain their explicit blend comparison.
  // The position deployment launcher selects rtc_suffix by default.
  std::string position_queue_mode = "blend";
  std::string position_reference_mode = "otg";
  double position_lookahead_sec = 0.08;
  double gripper_state_timeout = 0.25;
  fr3::ActionSpace action_space = fr3::ActionSpace::kJointVelocity;
  std::string diagnostic_log;
  franka::ControllerMode controller_mode = franka::ControllerMode::kCartesianImpedance;

  double acceleration_factor() const { return position_acceleration_factor.value_or(dynamics_factor); }
  double jerk_factor() const { return position_jerk_factor.value_or(dynamics_factor); }
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " --robot-ip 172.16.0.2 [--bind 0.0.0.0] [--no-gripper]\n"
            << "       [--ignore-realtime-check] [--controller-mode cartesian|joint]\n"
            << "       [--dynamics-factor 0.05] [--ema-alpha 0.35]\n"
            << "       [--position-acceleration-factor <inherit dynamics-factor>]\n"
            << "       [--position-jerk-factor <inherit dynamics-factor>]\n"
            << "       [--action-space joint_velocity|joint_position]\n"
            << "       [--position-overlap-steps 0] [--position-min-overlap-steps 4]\n"
            << "       [--position-queue-mode rtc_suffix|direct_suffix|blend]\n"
            << "       [--position-reference-mode otg|native] [--position-lookahead-sec 0.08]\n"
            << "       [--gripper-state-timeout 0.25]\n"
            << "       [--check-config (validate and print settings without connecting)]\n"
            << "       [--diagnostic-log <control.csv>]\n";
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
    } else if (key == "--bind") {
      args.bind = require_value(key);
    } else if (key == "--no-gripper") {
      args.no_gripper = true;
    } else if (key == "--check-config") {
      args.check_config = true;
    } else if (key == "--ignore-realtime-check") {
      args.ignore_realtime_check = true;
    } else if (key == "--dynamics-factor") {
      args.dynamics_factor = std::stod(require_value(key));
    } else if (key == "--position-acceleration-factor") {
      args.position_acceleration_factor = std::stod(require_value(key));
    } else if (key == "--position-jerk-factor") {
      args.position_jerk_factor = std::stod(require_value(key));
    } else if (key == "--diagnostic-log") {
      args.diagnostic_log = require_value(key);
    } else if (key == "--ema-alpha") {
      args.ema_alpha = std::stod(require_value(key));
    } else if (key == "--position-reference-mode") {
      args.position_reference_mode = require_value(key);
    } else if (key == "--position-queue-mode") {
      args.position_queue_mode = require_value(key);
    } else if (key == "--position-lookahead-sec") {
      args.position_lookahead_sec = std::stod(require_value(key));
    } else if (key == "--gripper-state-timeout") {
      args.gripper_state_timeout = std::stod(require_value(key));
    } else if (key == "--action-space") {
      args.action_space = fr3::parse_action_space(require_value(key));
    } else if (key == "--position-overlap-steps" || key == "--position-min-overlap-steps") {
      const int steps = std::stoi(require_value(key));
      if (steps < 0 || steps > 50) throw std::runtime_error("Position overlap must be in [0,50]");
      if (key == "--position-overlap-steps") args.position_overlap_steps = static_cast<std::size_t>(steps);
      else args.position_min_overlap_steps = static_cast<std::size_t>(steps);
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

  if (args.robot_ip.empty()) {
    throw std::runtime_error("--robot-ip is required");
  }
  if (!std::isfinite(args.dynamics_factor) || args.dynamics_factor <= 0.0 || args.dynamics_factor > 1.0) {
    throw std::runtime_error("--dynamics-factor must be in (0, 1]");
  }
  for (const auto& factor : {args.position_acceleration_factor,args.position_jerk_factor}) {
    if (factor && (!std::isfinite(*factor) || *factor <= 0. || *factor > 1.)) {
      throw std::runtime_error("Position acceleration/jerk factors must be in (0,1]");
    }
  }
  if (args.action_space != fr3::ActionSpace::kJointPosition &&
      (args.position_acceleration_factor || args.position_jerk_factor)) {
    throw std::runtime_error("Independent position acceleration/jerk factors require --action-space joint_position");
  }
  if (!std::isfinite(args.ema_alpha) || args.ema_alpha <= 0.0 || args.ema_alpha > 1.0) {
    throw std::runtime_error("--ema-alpha must be in (0, 1]");
  }
  if (args.position_min_overlap_steps < 2 || args.position_overlap_steps == 1) {
    throw std::runtime_error("Position min overlap must be >=2, explicit overlap 0 or >=2");
  }
  if (args.position_reference_mode != "otg" && args.position_reference_mode != "native") {
    throw std::runtime_error("Position reference mode must be otg or native");
  }
  if (args.position_queue_mode != "rtc_suffix" && args.position_queue_mode != "direct_suffix" &&
      args.position_queue_mode != "blend") {
    throw std::runtime_error("Position queue mode must be rtc_suffix, direct_suffix or blend");
  }
  if (args.position_queue_mode != "blend") {
    if (args.action_space != fr3::ActionSpace::kJointPosition || args.position_reference_mode != "otg" ||
        args.controller_mode != franka::ControllerMode::kJointImpedance) {
      throw std::runtime_error(args.position_queue_mode + " requires joint_position, OTG and joint impedance");
    }
  }
  if (!std::isfinite(args.position_lookahead_sec) || args.position_lookahead_sec < 0 ||
      args.position_lookahead_sec > 0.5) {
    throw std::runtime_error("Position lookahead must be in [0,0.5] seconds");
  }
  if (!std::isfinite(args.gripper_state_timeout) || args.gripper_state_timeout <= 0. || args.gripper_state_timeout > 1.) {
    throw std::runtime_error("Gripper state timeout must be in (0,1] seconds");
  }
  return args;
}

void set_collision_behavior(franka::Robot& robot) {
  const std::array<double, 7> lower_torque{{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}};
  const std::array<double, 7> upper_torque{{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}};
  const std::array<double, 6> lower_force{{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}};
  const std::array<double, 6> upper_force{{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}};
  robot.setCollisionBehavior(lower_torque, upper_torque, lower_force, upper_force);
}

struct ActionCommand {
  std::vector<std::array<float, fr3::kJointDof>> joint_velocities;
  std::vector<fr3::PositionTarget> joint_positions;
  std::size_t position_rows = 0;
  std::vector<float> gripper_commands;
  double policy_dt = fr3::kDefaultPolicyDt;
  std::uint64_t seq = 0;
  std::uint64_t action_id = 0;
  double capture_ts = 0.0;
  double accepted_ts = 0.0;
  double trajectory_start_ts = 0.0;
  bool has_origin_joint_position = false;
  fr3::PositionTarget origin_joint_position{};
  bool stop_requested = false;
};

using ReferenceSeed = fr3::ReferenceSeed;

class RobotServer {
 public:
  explicit RobotServer(const Args& args)
      : args_(args),
        diagnostics_(args.diagnostic_log, args.action_space),
        ctx_(1),
        state_pub_(ctx_, zmq::socket_type::pub),
        action_pull_(ctx_, zmq::socket_type::pull),
        robot_(args.robot_ip,
               args.ignore_realtime_check ? franka::RealtimeConfig::kIgnore
                                          : franka::RealtimeConfig::kEnforce),
        trajectory_(args.ema_alpha),
        position_reference_(fr3::JointPositionReference::Config{args.position_lookahead_sec}) {
    std::cout << "Connecting to Franka " << args.robot_ip << " with C++ libfranka\n";
    g_failure_phase = "configure_collision_behavior";
    diagnostics_.event("info", "phase", "robot_connected; configuring collision behavior");
    set_collision_behavior(robot_);
    diagnostics_.event("info", "phase", "collision_behavior_configured; binding state/action sockets");

    g_failure_phase = "bind_state_action_sockets";
    state_pub_.bind("tcp://" + args.bind + ":" + std::to_string(fr3::kStatePubPort));
    action_pull_.bind("tcp://" + args.bind + ":" + std::to_string(fr3::kActionPullPort));
    action_pull_.set(zmq::sockopt::rcvtimeo, 50);

    if (!args.no_gripper) {
      diagnostics_.event("info", "phase", "connecting_gripper");
      try {
        gripper_ = std::make_unique<franka::Gripper>(args.robot_ip);
      } catch (const std::exception& exc) {
        std::cerr << "Gripper unavailable: " << exc.what() << "\n";
        diagnostics_.event("error", "gripper_connect_failed", exc.what());
      }
    }

    std::cout << "ZMQ bound: PUB state tcp://" << args.bind << ":" << fr3::kStatePubPort
              << ", PULL action tcp://" << args.bind << ":" << fr3::kActionPullPort << "\n";
    pending_action_.joint_velocities.reserve(fr3::kDefaultActionHorizon);
    if (args_.action_space == fr3::ActionSpace::kJointPosition) {
      if (args_.position_queue_mode != "blend") {
        std::cout << "Trajectory: queue_mode=" << args_.position_queue_mode
                  << "; discard expired targets by original timestamps; "
                     "direct new suffix, no old/new averaging; OTG q/v/a preserved\n";
      } else {
        std::cout << "Trajectory: queue_mode=blend; Piper-style time-aligned old/new queue overlap, linear interpolation, final-target hold; "
                << "overlap_steps=" << args_.position_overlap_steps << " (0=remaining overlap), min_overlap_steps="
                << args_.position_min_overlap_steps << ", dynamics_factor=" << args_.dynamics_factor << "\n";
      }
      std::cout << "Position reference: backend=" << args_.position_reference_mode
                << ", lookahead=" << args_.position_lookahead_sec
                << "s; coherent outgoing history, FCI low-pass disabled; "
                   "fixed 15Hz target clock, no per-row arrival wait\n";
      std::ostringstream factors;
      factors << "velocity_factor=" << args_.dynamics_factor
              << "; acceleration_factor=" << args_.acceleration_factor()
              << "; jerk_factor=" << args_.jerk_factor();
      std::cout << "Position derivative bounds: " << factors.str() << "\n";
      diagnostics_.event("info","position_derivative_factors",factors.str());
      if (using_otg()) {
        std::cout << "RTC feedback: constrained_reference_v1; independent 10Hz prediction, "
                     "live state remains 100Hz; no-future-replans forecast\n";
      }
    } else {
      std::cout << "Trajectory: control-time EMA, continuous velocity integration, ema_alpha="
                << args_.ema_alpha << ", dynamics_factor=" << args_.dynamics_factor << "\n";
    }
    std::cout << "Action space: " << fr3::action_space_name(args_.action_space) << "\n";
    std::cout << "Internal controller: " << (args_.controller_mode == franka::ControllerMode::kJointImpedance
        ? "joint" : "cartesian") << " impedance\n";
    diagnostics_.event("info", "action_space", fr3::action_space_name(args_.action_space));
    std::cout << "Gripper: execute current action row, dispatched outside servo; first-close latch enabled\n";
    std::cout << "Gripper feedback: concurrent SDK TCP command / UDP state, advancing device clock; timeout="
              << args_.gripper_state_timeout << "s; stale position execution brakes and latches\n";
    if (diagnostics_.enabled()) {
      std::cout << "Diagnostics: " << diagnostics_.path()
                << " (100 Hz sampled state; .actions.csv; .events.jsonl; .native.csv on ControlException)\n";
    }
    diagnostics_.event("info", "phase", "ready_to_start_control");
  }

  int run() {
    int result = 0;
    g_failure_phase = "start_control";
    diagnostics_.event("info", "phase", "starting_control_and_worker_threads");
    std::thread pub_thread;
    std::thread action_thread;
    std::thread gripper_thread;
    std::thread gripper_dispatch_thread;
    std::thread reference_thread;

    // Keep both worker creation and exception-log formatting within the outer
    // catch, so any standard exception still reaches the common join path.
    try {
      try {
        pub_thread =
            launch_worker("state_publisher", [this]() { state_pub_loop(); });
        action_thread =
            launch_worker("action_receiver", [this]() { action_pull_loop(); });
        if (using_otg()) {
          reference_thread = launch_worker("reference_prediction", [this]() { reference_prediction_loop(); });
        }
        if (gripper_) {
          gripper_thread = launch_worker("gripper_state",
                                         [this]() { gripper_state_loop(); });
          gripper_dispatch_thread = launch_worker("gripper_dispatch",
                                                  [this]() { gripper_dispatch_loop(); });
        }
        robot_.control(
            [this](const franka::RobotState &state,
                   franka::Duration period) -> franka::JointPositions {
              if (!have_hold_q_) {
                hold_q_ = args_.action_space == fr3::ActionSpace::kJointPosition ? state.q_d : state.q;
                if (args_.action_space == fr3::ActionSpace::kJointPosition) {
                  position_limiter_.reset(state.q_d, state.dq_d, state.ddq_d);
                  if (using_otg()) position_reference_.reset(state.q_d, state.dq_d, state.ddq_d);
                }
                have_hold_q_ = true;
              }
              adopt_pending_action();
              if (args_.action_space == fr3::ActionSpace::kJointPosition &&
                  gripper_feedback_guard_.update(static_cast<bool>(gripper_), active_action_seq_ != 0,
                      cached_gripper_feedback())) {
                position_stopping_ = true;
                gripper_cancel_through_seq_.store(active_action_seq_);
              }
              if (using_otg() && period.toMSec() > 1) {
                // Do not invent a command history across a missing FCI cycle.
                // Surface the unsupported extrapolation explicitly.
                throw std::runtime_error("OTG control period exceeded 1ms; stopping rather than using a stale reference history");
              }
              const auto previous_sent = hold_q_;
              const auto row_before = trajectory_step_index();
              const auto on_row = [this](std::size_t row) {
                if (!g_stop.load() && !position_stopping_ && gripper_ && row < active_gripper_commands_.size()) {
                  const fr3::GripperRowCommand intent{
                      active_action_seq_, active_action_id_, row, active_gripper_commands_[row]};
                  if (!gripper_commands_.try_push(intent)) {
                    // Fixed-size queue only: never block the servo or overwrite
                    // a due command. Report the failure after control exits.
                    gripper_queue_overflow_.store(true);
                    worker_failed_.store(true);
                    g_stop.store(true);
                  }
                }
              };
              const auto target = args_.action_space == fr3::ActionSpace::kJointPosition
                  ? position_trajectory_.step(period.toSec(), hold_q_, on_row)
                  : trajectory_.step(period.toSec(), hold_q_, on_row);
              if (args_.action_space != fr3::ActionSpace::kJointPosition || period.toSec() > 0.0) {
                const auto calculation_begin = std::chrono::steady_clock::now();
                hold_q_ = rate_limit_joint_positions(target, hold_q_, state);
                reference_calculation_us_ = std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-calculation_begin).count();
                reference_calculation_max_us_ = std::max(reference_calculation_max_us_,reference_calculation_us_);
              }
              // Publish the ID and progress from the same control tick as
              // the rate-limited command, rather than the preceding chunk.
              update_cached_state(state);
              if (diagnostics_.enabled()) {
                update_diagnostic_snapshot(state, period, previous_sent, target,
                                           row_before);
              }
              franka::JointPositions command(hold_q_);
              if (g_stop.load()) {
                return franka::MotionFinished(command);
              }
              return command;
            },
            args_.controller_mode, false,
            args_.action_space == fr3::ActionSpace::kJointPosition
                ? franka::kMaxCutoffFrequency : franka::kDefaultCutoffFrequency);
      } catch (const franka::ControlException &exc) {
        g_stop.store(true);
        result = 1;
        std::cerr << "libfranka control exception [phase=control, "
                     "type=ControlException]: "
                  << exc.what() << "\n";
        diagnostics_.event("error", "control_exception", exc.what());
        if (diagnostics_.enabled()) {
          diagnostics_.save_native_log(franka::logToCSV(exc.log));
          diagnostics_.event("info", "native_exception_log_records",
                             std::to_string(exc.log.size()));
        }
        if (!exc.log.empty()) {
          std::ostringstream details;
          const auto &last = exc.log.back().state;
          details << "robot_mode=" << last.robot_mode
                  << ", current_errors=" << last.current_errors
                  << ", last_motion_errors=" << last.last_motion_errors
                  << ", control_command_success_rate="
                  << last.control_command_success_rate;
          std::cerr << "Last native state: " << details.str() << "\n";
          diagnostics_.event("error", "last_native_state", details.str());
        }
      } catch (const franka::Exception &exc) {
        g_stop.store(true);
        result = 1;
        std::cerr << "libfranka control exception [phase=control]: "
                  << exc.what() << "\n";
        diagnostics_.event("error", "control_exception", exc.what());
      }
    } catch (const std::exception &exc) {
      g_stop.store(true);
      result = 1;
      std::cerr << "robot_server exception [phase=control_or_logging]: "
                << exc.what() << "\n";
      try {
        diagnostics_.event("error", "control_or_logging_exception", exc.what());
      } catch (...) {
        std::cerr
            << "Cannot write diagnostic exception event; stopping workers\n";
      }
    }

    g_stop.store(true);
    if (pub_thread.joinable()) {
      pub_thread.join();
    }
    if (action_thread.joinable()) {
      action_thread.join();
    }
    if (reference_thread.joinable()) {
      reference_thread.join();
    }
    if (gripper_dispatch_thread.joinable()) {
      gripper_dispatch_thread.join();
    }
    // No command can be started after the dispatcher has exited. Wait for the
    // existing command before destroying its gripper, mutexes, or log sink.
    if (gripper_command_thread_.joinable()) {
      gripper_command_thread_.join();
    }
    if (gripper_thread.joinable()) {
      gripper_thread.join();
    }
    if (worker_failed_.load()) {
      result = 1;
    }
    if (gripper_queue_overflow_.load()) {
      std::cerr << "Gripper row dispatch queue overflow; controller stopped\n";
      diagnostics_.event("error", "gripper_queue_overflow", "controller stopped without overwriting due gripper rows");
    }
    if (diagnostics_.enabled() && have_state_) {
      diagnostics_.write_sample(latest_diagnostic_,
                                gripper_diagnostic_snapshot());
    }
    diagnostics_.event("info", "server_exit",
                       "exit_code=" + std::to_string(result));
    diagnostics_.flush();
    return result;
  }

private:
  bool using_otg() const {
    return args_.action_space == fr3::ActionSpace::kJointPosition &&
        args_.position_reference_mode == "otg";
  }

  const fr3::PositionTarget& position_reference_q() const {
    return using_otg() ? position_reference_.position() : position_limiter_.position();
  }

  const fr3::PositionTarget& position_reference_dq() const {
    return using_otg() ? position_reference_.velocity() : position_limiter_.velocity();
  }

  std::size_t trajectory_step_index() const {
    return args_.action_space == fr3::ActionSpace::kJointPosition
        ? position_trajectory_.step_index() : trajectory_.step_index();
  }

  bool trajectory_active() const {
    return args_.action_space == fr3::ActionSpace::kJointPosition
        ? position_trajectory_.active() : trajectory_.active();
  }

  template <typename Function>
  std::thread launch_worker(const char *name, Function function) {
    return std::thread([this, name, function = std::move(function)]() {
      try {
        function();
      } catch (const std::exception &exc) {
        worker_failed_.store(true);
        g_stop.store(true);
        std::cerr << "Worker failed [" << name << "]: " << exc.what() << "\n";
        try {
          diagnostics_.event("error", name, exc.what());
        } catch (...) {
          std::cerr << "Cannot write worker exception event\n";
        }
      } catch (...) {
        worker_failed_.store(true);
        g_stop.store(true);
        std::cerr << "Worker failed [" << name << "]: unknown exception\n";
      }
    });
  }

  fr3::GripperFeedback cached_gripper_feedback() const {
    auto result = gripper_feedback_cache_.snapshot(args_.gripper_state_timeout);
    result.available = static_cast<bool>(gripper_);
    result.fault_latched = gripper_feedback_guard_.fault_latched();
    std::lock_guard<std::mutex> lock(gripper_cmd_mutex_);
    result.command_pending = gripper_pending_;
    result.close_latched = gripper_close_latched_;
    return result;
  }

  float cached_gripper_width() const {
    return static_cast<float>(std::clamp(cached_gripper_feedback().width,0.,fr3::kGripperMaxWidth));
  }

  void update_cached_state(const franka::RobotState &robot_state) {
    fr3::RobotStateMsg msg;
    msg.capture_ts = fr3::wall_time_seconds();
    msg.eef_pos = {static_cast<float>(robot_state.O_T_EE[12]),
                   static_cast<float>(robot_state.O_T_EE[13]),
                   static_cast<float>(robot_state.O_T_EE[14])};
    msg.eef_quat_xyzw = fr3::rotation_to_quat_xyzw(robot_state.O_T_EE);
    msg.has_gripper_feedback = true;
    msg.gripper_feedback = cached_gripper_feedback();
    msg.gripper_width = static_cast<float>(std::clamp(msg.gripper_feedback.width,0.,fr3::kGripperMaxWidth));
    msg.has_execution_status = true;
    msg.action_id = active_action_id_;
    msg.action_seq = active_action_seq_;
    msg.completed_rows = trajectory_step_index();
    msg.total_rows = active_action_rows_;
    msg.trajectory_active = trajectory_active();
    msg.has_action_space = true;
    msg.action_space = args_.action_space;
    msg.control_error = static_cast<bool>(robot_state.current_errors);
    if (args_.action_space == fr3::ActionSpace::kJointPosition) {
      msg.position_reference_backend = args_.position_reference_mode;
      msg.position_queue_mode = args_.position_queue_mode;
      msg.position_adoption_ts = active_position_adoption_ts_;
      msg.position_adoption_age = active_position_adoption_ts_ > 0.
          ? active_position_adoption_ts_ - active_action_capture_ts_ : 0.;
      msg.position_first_row = active_position_first_row_;
      msg.has_position_plan = true;
      msg.position_plan = position_trajectory_.curve();
      msg.position_plan.start_ts = msg.capture_ts - position_trajectory_.elapsed();
      msg.position_plan_dt = active_policy_dt_;
      msg.position_gripper_count = std::min(active_gripper_commands_.size(), msg.position_gripper_targets.size());
      std::copy_n(active_gripper_commands_.begin(), msg.position_gripper_count, msg.position_gripper_targets.begin());
      msg.position_gripper_origin = active_position_gripper_origin_;
      if (position_stopping_) {
        msg.position_plan.start_ts = msg.capture_ts;
        msg.position_plan.count = 2;
        msg.position_plan.times[0] = 0.0;
        msg.position_plan.times[1] = 50.0 * active_policy_dt_;
        msg.position_plan.positions[0] = position_reference_q();
        msg.position_plan.positions[1] = position_reference_q();
      }
    }
    for (std::size_t i = 0; i < fr3::kJointDof; ++i) {
      msg.joint_position[i] = static_cast<float>(robot_state.q[i]);
      msg.commanded_joint_position[i] = static_cast<float>(hold_q_[i]);
      msg.joint_velocity[i] = static_cast<float>(robot_state.dq[i]);
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    latest_state_ = msg;
    if (using_otg()) {
      ReferenceSeed seed;
      seed.valid = true;
      seed.capture_ts = msg.capture_ts;
      seed.action_id = msg.action_id;
      seed.action_seq = msg.action_seq;
      seed.phase = position_trajectory_.elapsed();
      seed.policy_dt = active_policy_dt_;
      seed.stopping = position_stopping_;
      seed.curve = position_trajectory_.curve();
      seed.reference = position_reference_.state();
      seed.gripper_count = msg.position_gripper_count;
      seed.gripper = msg.position_gripper_targets;
      seed.gripper_origin = active_position_gripper_origin_;
      if (seed.curve.count == 0) {
        seed.phase = 0.0;
        seed.curve.count = 2;
        seed.curve.times[0] = 0.0;
        seed.curve.times[1] = 64.0 * seed.policy_dt;
        seed.curve.positions[0] = seed.reference.position;
        seed.curve.positions[1] = seed.reference.position;
      }
      latest_reference_seed_ = seed;
    }
    have_state_ = true;
  }

  // This method only copies fixed-size values; no formatting or file I/O.
  void update_diagnostic_snapshot(const franka::RobotState& state, franka::Duration period,
                                  const std::array<double, 7>& previous_sent,
                                  const std::array<double, 7>& target, std::size_t row_before) {
    fr3::ControlDiagnosticSnapshot snapshot;
    snapshot.capture_ts = fr3::wall_time_seconds();
    snapshot.period_sec = period.toSec();
    snapshot.robot_time_sec = state.time.toSec();
    snapshot.control_tick = ++control_tick_;
    snapshot.action_seq = active_action_seq_;
    snapshot.action_capture_ts = active_action_capture_ts_;
    snapshot.action_accepted_ts = active_action_accepted_ts_;
    snapshot.position_rtc_suffix = args_.position_queue_mode == "rtc_suffix";
    snapshot.position_direct_suffix = args_.position_queue_mode == "direct_suffix";
    snapshot.position_adoption_ts = active_position_adoption_ts_;
    snapshot.position_adoption_age = active_position_adoption_ts_ > 0.
        ? active_position_adoption_ts_ - active_action_capture_ts_ : 0.;
    snapshot.position_first_row = active_position_first_row_;
    snapshot.policy_dt = active_policy_dt_;
    snapshot.row_before = row_before;
    snapshot.row_after = trajectory_step_index();
    snapshot.trajectory_active = trajectory_active();
    snapshot.robot_mode = static_cast<int>(state.robot_mode);
    snapshot.current_errors = static_cast<bool>(state.current_errors);
    snapshot.last_motion_errors = static_cast<bool>(state.last_motion_errors);
    snapshot.cartesian_reflex = state.current_errors.cartesian_reflex;
    snapshot.joint_reflex = state.current_errors.joint_reflex;
    snapshot.command_success_rate = state.control_command_success_rate;
    snapshot.q = state.q;
    snapshot.dq = state.dq;
    snapshot.q_d = state.q_d;
    snapshot.dq_d = state.dq_d;
    snapshot.ddq_d = state.ddq_d;
    snapshot.previous_sent_q = previous_sent;
    snapshot.target_q = target;
    snapshot.sent_q = hold_q_;
    snapshot.filtered_velocity = args_.action_space == fr3::ActionSpace::kJointPosition
        ? position_trajectory_.requested_velocity() : trajectory_.filtered_velocity();
    snapshot.wrench = state.O_F_ext_hat_K;
    snapshot.tau_ext = state.tau_ext_hat_filtered;
    snapshot.cartesian_collision = state.cartesian_collision;
    snapshot.joint_collision = state.joint_collision;
    snapshot.O_T_EE = state.O_T_EE;
    snapshot.constrained_reference = using_otg();
    snapshot.reference_calculation_us = reference_calculation_us_;
    snapshot.reference_calculation_max_us = reference_calculation_max_us_;
    if (using_otg()) {
      snapshot.reference_discrete_velocity = position_reference_.discrete_velocity();
      snapshot.reference_discrete_acceleration = position_reference_.discrete_acceleration();
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    latest_diagnostic_ = snapshot;
  }

  fr3::GripperDiagnosticSnapshot gripper_diagnostic_snapshot() {
    fr3::GripperDiagnosticSnapshot snapshot;
    const auto feedback = cached_gripper_feedback();
    snapshot.available = feedback.available;
    snapshot.width = feedback.width; snapshot.state_ts = feedback.state_ts;
    snapshot.state_age = feedback.age_sec; snapshot.state_valid = feedback.valid;
    snapshot.is_grasped = feedback.is_grasped; snapshot.device_time_ms = feedback.device_time_ms;
    snapshot.feedback_fresh = feedback.fresh; snapshot.feedback_fault_latched = feedback.fault_latched;
    snapshot.close_latched = feedback.close_latched; snapshot.pending = feedback.command_pending;
    std::lock_guard<std::mutex> lock(gripper_cmd_mutex_);
    snapshot.desired_closed = gripper_closed_;
    return snapshot;
  }

  void state_pub_loop() {
    constexpr auto period = std::chrono::milliseconds(10);
    std::uint64_t logged_position_seq = 0;
    bool logged_gripper_fault = false;
    while (!g_stop.load()) {
      const auto t0 = std::chrono::steady_clock::now();
      fr3::RobotStateMsg state;
      bool have_state = false;
      fr3::ControlDiagnosticSnapshot diagnostic;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state = latest_state_;
        have_state = have_state_;
        if (using_otg() && have_reference_prediction_ &&
            reference_prediction_.action_id == state.action_id &&
            reference_prediction_.action_seq == state.action_seq &&
            reference_prediction_stopping_ == latest_reference_seed_.stopping &&
            state.capture_ts >= reference_prediction_.start_ts &&
            state.capture_ts - reference_prediction_.start_ts <= 0.25) {
          state.has_position_reference = true;
          state.position_reference = reference_prediction_;
        }
        if (diagnostics_.enabled()) {
          diagnostic = latest_diagnostic_;
        }
      }

      if (have_state) {
        if (state.gripper_feedback.fault_latched && !logged_gripper_fault) {
          logged_gripper_fault = true;
          diagnostics_.event("error","gripper_feedback_stop_latched",
              "position execution braking; restart server after fixing gripper state; age_sec="+
              std::to_string(state.gripper_feedback.age_sec));
        }
        if (state.has_position_plan && state.action_seq != logged_position_seq) {
          logged_position_seq = state.action_seq;
          std::ostringstream details;
          details << "action_seq=" << state.action_seq << "; action_id=" << state.action_id
                  << "; queue_mode=" << state.position_queue_mode
                  << "; knots=" << state.position_plan.count
                  << "; overlap_sec=" << state.position_plan.blend_duration
                  << "; curve_start_ts=" << std::setprecision(17) << state.position_plan.start_ts
                  << "; adoption_ts=" << state.position_adoption_ts
                  << "; adoption_age_ms=" << state.position_adoption_age * 1000.
                  << "; first_row=" << state.position_first_row;
          diagnostics_.event("info", "position_plan_adopted", details.str());
        }
        if (diagnostics_.enabled()) {
          diagnostics_.write_sample(diagnostic, gripper_diagnostic_snapshot());
        }
        const std::string payload = fr3::pack_robot_state(state);
        zmq::message_t message(payload.size());
        std::memcpy(message.data(), payload.data(), payload.size());
        state_pub_.send(message, zmq::send_flags::none);
      }

      const auto elapsed = std::chrono::steady_clock::now() - t0;
      if (elapsed < period) {
        std::this_thread::sleep_for(period - elapsed);
      }
    }
  }

  fr3::JointPositionReference::Limits position_limits(const fr3::PositionTarget& q) {
    fr3::JointPositionReference::Limits limits;
    // These SDK methods use the robot's initialized model locally, without
    // network requests. The same provider is used by control and prediction.
    limits.upper_velocity = robot_.getUpperJointVelocityLimits(q);
    limits.lower_velocity = robot_.getLowerJointVelocityLimits(q);
    limits.max_acceleration = franka::kMaxJointAcceleration;
    limits.max_jerk = franka::kMaxJointJerk;
    limits.lower_position = fr3::kJointLimitsLow;
    limits.upper_position = fr3::kJointLimitsHigh;
    for (std::size_t j=0;j<7;++j) {
      limits.upper_velocity[j] *= args_.dynamics_factor;
      limits.lower_velocity[j] *= args_.dynamics_factor;
      limits.max_acceleration[j] *= args_.acceleration_factor();
      limits.max_jerk[j] *= args_.jerk_factor();
    }
    return limits;
  }

  void reference_prediction_loop() {
    constexpr auto period = std::chrono::milliseconds(100);
    std::uint64_t last_failed_seq = UINT64_MAX;
    bool failure_logged = false;
    while (!g_stop.load()) {
      const auto begin = std::chrono::steady_clock::now();
      ReferenceSeed seed;
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        seed = latest_reference_seed_;
      }
      if (seed.valid) {
        try {
          fr3::PositionReference prediction;
          if (!fr3::predict_position_reference(seed,
                  fr3::JointPositionReference::Config{args_.position_lookahead_sec},
                  [this](const fr3::PositionTarget& q) { return position_limits(q); },
                  []() { return g_stop.load(); }, prediction)) return;
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            // A prediction belongs only to the plan from which it was seeded.
            if (latest_reference_seed_.action_id == seed.action_id &&
                latest_reference_seed_.action_seq == seed.action_seq &&
                latest_reference_seed_.stopping == seed.stopping) {
              reference_prediction_ = prediction;
              reference_prediction_stopping_ = seed.stopping;
              have_reference_prediction_ = true;
            }
          }
          if (failure_logged) diagnostics_.event("info","reference_prediction_recovered","constrained reference available");
          failure_logged = false;
          if (diagnostics_.enabled()) {
            std::ostringstream details;
            details << std::setprecision(17) << "action_seq=" << seed.action_seq
                    << "; action_id=" << seed.action_id << "; seed_ts=" << seed.capture_ts
                    << "; calculation_ms=" << std::chrono::duration<double,std::milli>(
                        std::chrono::steady_clock::now()-begin).count()
                    << "; tail_hold=" << prediction.tail_hold << "; no_future_replans=1";
            diagnostics_.event("info","reference_prediction_generated",details.str());
          }
        } catch (const std::exception& exc) {
          // A hypothetical future can be infeasible even while the current
          // sample is valid. Publish no false/raw prefix and let the client
          // bounded wait/stop handle this explicitly.
          {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (latest_reference_seed_.action_seq == seed.action_seq) have_reference_prediction_ = false;
          }
          if (!failure_logged || last_failed_seq != seed.action_seq) {
            diagnostics_.event("error","reference_prediction_failed",exc.what());
            last_failed_seq = seed.action_seq;
            failure_logged = true;
          }
        }
      }
      const auto duration = std::chrono::steady_clock::now()-begin;
      if (duration < period) std::this_thread::sleep_for(period-duration);
    }
  }

  void action_pull_loop() {
    while (!g_stop.load()) {
      zmq::message_t message;
      const auto result = action_pull_.recv(message, zmq::recv_flags::none);
      if (g_stop.load()) {
        break;
      }
      if (!result) {
        continue;
      }

      try {
        const auto chunk = fr3::unpack_action_chunk(static_cast<const char*>(message.data()),
                                                    message.size());
        fr3::validate_action_space(chunk, args_.action_space);
        const double age = fr3::wall_time_seconds() - chunk.capture_ts;
        if (age > fr3::kActionChunkStaleSec) {
          std::cerr << "Drop stale chunk: age=" << age << "s\n";
          diagnostics_.event("warning", "drop_stale_chunk", "age_sec=" + std::to_string(age));
          continue;
        }
        if (!std::isfinite(chunk.policy_dt) || chunk.policy_dt <= 0.0 || chunk.policy_dt > 1.0) {
          std::cerr << "Drop chunk with invalid policy_dt=" << chunk.policy_dt << "s\n";
          diagnostics_.event("warning", "drop_invalid_policy_dt", std::to_string(chunk.policy_dt));
          continue;
        }
        if (args_.action_space == fr3::ActionSpace::kJointPosition && !chunk.stop_requested && gripper_) {
          const auto feedback = cached_gripper_feedback();
          if (!feedback.fresh || feedback.fault_latched) {
            diagnostics_.event("error","drop_gripper_feedback_unavailable",
                "position proposal rejected; age_sec="+std::to_string(feedback.age_sec));
            continue;
          }
        }

        ActionCommand command;
        command.action_id = chunk.action_id;
        command.position_rows = chunk.rows;
        command.stop_requested = chunk.stop_requested;
        command.joint_velocities.reserve(chunk.rows);
        command.policy_dt = chunk.policy_dt;
        command.capture_ts = chunk.capture_ts;
        command.accepted_ts = fr3::wall_time_seconds();
        command.trajectory_start_ts = chunk.has_trajectory_start_ts
            ? chunk.trajectory_start_ts : chunk.capture_ts;
        command.has_origin_joint_position = chunk.has_origin_joint_position;
        command.origin_joint_position = chunk.origin_joint_position;
        if (args_.action_space == fr3::ActionSpace::kJointPosition) {
          if (chunk.rows > 50) throw std::invalid_argument("Position plans support at most 50 policy rows");
          if (command.trajectory_start_ts > command.accepted_ts + 0.1) {
            throw std::invalid_argument("position trajectory start is in the future; check clocks");
          }
          if (command.accepted_ts - command.trajectory_start_ts >= chunk.rows * chunk.policy_dt) {
            diagnostics_.event("warning", "drop_expired_position_horizon", "all target rows expired before receipt");
            continue;
          }
          command.joint_positions.reserve(chunk.rows);
        }
        if (chunk.has_gripper_command()) {
          command.gripper_commands.reserve(chunk.rows);
          for (std::size_t row = 0; row < chunk.rows; ++row) {
            command.gripper_commands.push_back(fr3::clamp_float(chunk.action(row, 7), 0.0F, 1.0F));
          }
        }

        double max_velocity_norm = 0.0;
        for (std::size_t row = 0; row < chunk.rows; ++row) {
          if (args_.action_space == fr3::ActionSpace::kJointPosition) {
            fr3::PositionTarget position{};
            for (std::size_t i = 0; i < fr3::kJointDof; ++i) position[i] = chunk.action(row, i);
            command.joint_positions.push_back(fr3::clamp_joint_position(position));
            continue;
          }
          const auto velocity = fr3::clamp_joint_velocity_row(&chunk.actions[row * chunk.cols]);
          double velocity_norm = 0.0;
          for (double value : velocity) {
            velocity_norm += value * value;
          }
          max_velocity_norm = std::max(max_velocity_norm, std::sqrt(velocity_norm));
          command.joint_velocities.push_back(velocity);
        }

        {
          std::lock_guard<std::mutex> lock(action_mutex_);
          command.seq = ++pending_action_seq_;
          pending_action_ = command;
          have_pending_action_ = true;
        }

        diagnostics_.write_actions(chunk, command.seq, command.accepted_ts);
        std::cout << "chunk accepted: seq=" << command.seq << ", capture_ts=" << std::setprecision(17)
                  << chunk.capture_ts << ", N=" << chunk.rows << ", age=" << age * 1000.0
                  << "ms, policy_dt=" << chunk.policy_dt
                  << "s, action_space=" << fr3::action_space_name(args_.action_space);
        if (args_.action_space == fr3::ActionSpace::kJointVelocity) {
          std::cout << ", max|dq/dt|=" << max_velocity_norm << "rad/s";
        } else {
          std::cout << ", trajectory_age=" << (command.accepted_ts - command.trajectory_start_ts) * 1000.0
                    << "ms; targets in rad";
        }
        std::cout << "\n";
      } catch (const std::exception& exc) {
        std::cerr << "Bad action chunk, drop: " << exc.what() << "\n";
        diagnostics_.event("error", "bad_action_chunk", exc.what());
      }
    }
  }

  void adopt_pending_action() {
    ActionCommand incoming;
    bool have_incoming = false;
    {
      std::lock_guard<std::mutex> lock(action_mutex_);
      if (have_pending_action_ && pending_action_.seq != active_action_seq_) {
        incoming = std::move(pending_action_);
        have_pending_action_ = false;
        have_incoming = true;
      }
    }

    if (!have_incoming || (args_.action_space == fr3::ActionSpace::kJointPosition
                              ? incoming.joint_positions.empty() : incoming.joint_velocities.empty())) {
      return;
    }

    if (args_.action_space == fr3::ActionSpace::kJointPosition) {
      if (!incoming.stop_requested && gripper_) {
        const auto feedback = cached_gripper_feedback();
        if (!feedback.fresh || feedback.fault_latched) return;
      }
      const double adoption_ts = fr3::wall_time_seconds();
      // Refuse expired/future plans without discarding the current trajectory.
      if (adoption_ts < incoming.trajectory_start_ts ||
          adoption_ts - incoming.trajectory_start_ts >= (incoming.joint_positions.size() - 1) * incoming.policy_dt) return;
      const auto origin = incoming.has_origin_joint_position ? incoming.origin_joint_position : hold_q_;
      const double old_elapsed = position_trajectory_.elapsed();
      const float current_gripper = fr3::clamp_float(
          1.0F - cached_gripper_width() / static_cast<float>(fr3::kGripperMaxWidth), 0.0F, 1.0F);
      position_stopping_ = incoming.stop_requested;
      if (incoming.stop_requested) {
        // Exiting inference cancels the old queue immediately. Braking keeps
        // the limiter's existing velocity/acceleration history, never resets it.
        gripper_cancel_through_seq_.store(incoming.seq);
        incoming.gripper_commands.clear();
        position_trajectory_.set_hold_command(std::move(incoming.joint_positions), incoming.policy_dt,
            position_reference_q(), adoption_ts - incoming.trajectory_start_ts);
      } else if (args_.position_queue_mode != "blend") {
        // Replacing the goal curve must not reset position_reference_: its
        // continuous q/v/a and actual outgoing differences survive adoption.
        position_trajectory_.set_suffix_command(std::move(incoming.joint_positions), incoming.policy_dt,
            origin, incoming.trajectory_start_ts, adoption_ts);
        // The gripper uses the same original row clock, without cross-fading
        // old commands. The existing first-close latch remains downstream.
      } else {
        position_trajectory_.set_blended_command(std::move(incoming.joint_positions), incoming.policy_dt,
            origin, incoming.trajectory_start_ts, adoption_ts, position_reference_q(),
            position_reference_dq(), args_.position_overlap_steps, args_.position_min_overlap_steps);
        fr3::blend_position_gripper_rows(incoming.gripper_commands, incoming.policy_dt,
            position_trajectory_.elapsed(), position_trajectory_.curve().blend_duration,
            active_gripper_commands_, active_policy_dt_, old_elapsed,
            active_action_seq_ ? active_position_gripper_origin_ : current_gripper);
      }
      active_position_adoption_ts_ = adoption_ts;
      active_position_first_row_ = position_trajectory_.step_index();
      active_position_gripper_origin_ = current_gripper;
    }
    active_action_seq_ = incoming.seq;
    active_action_id_ = incoming.action_id;
    active_action_rows_ = args_.action_space == fr3::ActionSpace::kJointPosition
        ? incoming.position_rows : incoming.joint_velocities.size();
    active_action_capture_ts_ = incoming.capture_ts;
    active_action_accepted_ts_ = incoming.accepted_ts;
    active_policy_dt_ = incoming.policy_dt;
    active_gripper_commands_ = std::move(incoming.gripper_commands);
    if (args_.action_space != fr3::ActionSpace::kJointPosition) {
      trajectory_.set_command(std::move(incoming.joint_velocities), incoming.policy_dt);
    }
  }

  void gripper_dispatch_loop() {
    while (!g_stop.load()) {
      fr3::GripperRowCommand intent;
      while (!g_stop.load() && gripper_commands_.try_pop(intent)) {
        if (intent.action_seq <= gripper_cancel_through_seq_.load()) continue;
        if (g_stop.load()) {
          break;
        }
        diagnostics_.event("info", "gripper_row_dispatch",
                           "action_seq=" + std::to_string(intent.action_seq) +
                           "; action_id=" + std::to_string(intent.action_id) +
                           "; row_index=" + std::to_string(intent.row) +
                           "; step=" + std::to_string(intent.row + 1) +
                           "; command=" + std::to_string(intent.command));
        if (g_stop.load()) {
          break;
        }
        request_gripper(intent.command, intent.action_seq);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  std::array<double, fr3::kJointDof> rate_limit_joint_positions(
      const std::array<double, fr3::kJointDof>& target,
      const std::array<double, fr3::kJointDof>& last_command,
      const franka::RobotState& state) {
    if (using_otg()) {
      const auto limits = position_limits(position_reference_.position());
      if (position_stopping_) return position_reference_.brake(limits);
      auto curve = position_trajectory_.curve();
      if (curve.count == 0) {
        curve.count = 2;
        curve.times[1] = 64.0*active_policy_dt_;
        curve.positions[0] = target;
        curve.positions[1] = target;
      }
      return position_reference_.step(curve,position_trajectory_.elapsed(),limits);
    }
    auto upper_velocity = robot_.getUpperJointVelocityLimits(last_command);
    auto lower_velocity = robot_.getLowerJointVelocityLimits(last_command);
    auto max_acceleration = franka::kMaxJointAcceleration;
    auto max_jerk = franka::kMaxJointJerk;
    for (std::size_t i = 0; i < fr3::kJointDof; ++i) {
      upper_velocity[i] *= args_.dynamics_factor;
      lower_velocity[i] *= args_.dynamics_factor;
      max_acceleration[i] *= args_.action_space == fr3::ActionSpace::kJointPosition
          ? args_.acceleration_factor() : args_.dynamics_factor;
      max_jerk[i] *= args_.action_space == fr3::ActionSpace::kJointPosition
          ? args_.jerk_factor() : args_.dynamics_factor;
    }
    if (args_.action_space == fr3::ActionSpace::kJointPosition) {
      if (position_stopping_) {
        return position_limiter_.brake(upper_velocity, lower_velocity, max_acceleration, max_jerk);
      }
      return position_limiter_.update(fr3::clamp_joint_position(target), upper_velocity, lower_velocity,
                                      max_acceleration, max_jerk);
    }
    return franka::limitRate(upper_velocity, lower_velocity, max_acceleration, max_jerk,
                             target, last_command, state.dq_d, state.ddq_d);
  }

  void request_gripper(float command, std::uint64_t source_seq) {
    if (!gripper_) {
      diagnostics_.event("warning", "gripper_request_ignored", "gripper unavailable");
      return;
    }
    const bool want_close = command > fr3::kGripperCloseThreshold;
    const char* ignored_reason = nullptr;
    {
      std::lock_guard<std::mutex> lock(gripper_cmd_mutex_);
      if (source_seq <= gripper_cancel_through_seq_.load()) {
        ignored_reason = "cancelled by position stop";
      } else if (gripper_close_latched_ && !want_close) {
        ignored_reason = "open suppressed by close latch";
      } else if (gripper_pending_ || want_close == gripper_closed_) {
        ignored_reason = gripper_pending_ ? "another command pending" : "desired state unchanged";
      } else {
        gripper_pending_ = true;
        gripper_closed_ = want_close;
        // Once a close is accepted, suppress opening until this server restarts.
        if (want_close) {
          gripper_close_latched_ = true;
        }
      }
    }
    if (ignored_reason) {
      diagnostics_.event("info", "gripper_request_ignored",
                         "command=" + std::to_string(command) + "; " + ignored_reason);
      return;
    }
    diagnostics_.event("info", "gripper_command_started",
                       "command=" + std::to_string(command) + (want_close ? "; grasp" : "; open"));

    // A completed command may still have a joinable thread. Reap it only
    // after releasing gripper_cmd_mutex_, which the old command uses at exit.
    if (gripper_command_thread_.joinable()) {
      gripper_command_thread_.join();
    }
    gripper_command_thread_ = launch_worker("gripper_command", [this, want_close]() {
      try {
        // libfranka 0.21.1 uses separately locked TCP commands and UDP state.
        // Do not hold an application I/O mutex across blocking grasp/move:
        // readOnce must continue refreshing the measured width concurrently.
        bool success;
        if (want_close) {
          success = gripper_->grasp(fr3::kGripperGraspWidth, fr3::kGripperGraspSpeed,
                                    fr3::kGripperGraspForce, 0.08, 0.08);
        } else {
          success = gripper_->move(fr3::kGripperMaxWidth, fr3::kGripperGraspSpeed);
        }
        diagnostics_.event(success ? "info" : "warning", "gripper_command_finished",
                           std::string(want_close ? "grasp" : "open") + "; success=" + (success ? "true" : "false"));
      } catch (const std::exception& exc) {
        std::cerr << "Gripper command failed: " << exc.what() << "\n";
        diagnostics_.event("error", "gripper_command_failed", exc.what());
      }
      std::lock_guard<std::mutex> lock(gripper_cmd_mutex_);
      gripper_pending_ = false;
    });
  }

  void gripper_state_loop() {
    bool read_failed = false;
    constexpr auto period = std::chrono::milliseconds(50);
    while (!g_stop.load()) {
      const auto t0 = std::chrono::steady_clock::now();
      try {
        const auto state = gripper_->readOnce();
        if (!gripper_feedback_cache_.update(state.width,state.is_grasped,state.time.toMSec(),
              fr3::wall_time_seconds(),fr3::steady_time_seconds())) {
          if (!read_failed) diagnostics_.event("warning","gripper_state_not_advancing",
              "invalid/duplicate/backwards device packet; receipt freshness not refreshed");
          read_failed = true;
        } else {
          if (read_failed) diagnostics_.event("info", "gripper_state_read_recovered", "fresh gripper feedback available");
          read_failed = false;
        }
      } catch (const std::exception& exc) {
        gripper_feedback_cache_.invalidate();
        if (!read_failed) {
          diagnostics_.event("error", "gripper_state_read_failed", exc.what());
          read_failed = true;
        }
      }

      const auto elapsed = std::chrono::steady_clock::now() - t0;
      if (elapsed < period) {
        std::this_thread::sleep_for(period - elapsed);
      }
    }
  }

  Args args_;
  fr3::DiagnosticLog diagnostics_;
  zmq::context_t ctx_;
  zmq::socket_t state_pub_;
  zmq::socket_t action_pull_;
  franka::Robot robot_;
  std::unique_ptr<franka::Gripper> gripper_;

  mutable std::mutex state_mutex_;
  fr3::RobotStateMsg latest_state_;
  bool have_state_ = false;
  fr3::ControlDiagnosticSnapshot latest_diagnostic_;
  std::uint64_t control_tick_ = 0;

  std::mutex action_mutex_;
  ActionCommand pending_action_;
  std::uint64_t pending_action_seq_ = 0;
  bool have_pending_action_ = false;

  std::uint64_t active_action_seq_ = 0;
  std::uint64_t active_action_id_ = 0;
  std::size_t active_action_rows_ = 0;
  double active_action_capture_ts_ = 0.0;
  double active_action_accepted_ts_ = 0.0;
  double active_policy_dt_ = fr3::kDefaultPolicyDt;
  fr3::JointVelocityTrajectory trajectory_;
  fr3::JointPositionTrajectory position_trajectory_;
  fr3::JointPositionLimiter position_limiter_;
  fr3::JointPositionReference position_reference_;
  double active_position_adoption_ts_ = 0.0;
  std::size_t active_position_first_row_ = 0;
  ReferenceSeed latest_reference_seed_;
  fr3::PositionReference reference_prediction_;
  bool have_reference_prediction_ = false;
  bool reference_prediction_stopping_ = false;
  double reference_calculation_us_ = 0.0, reference_calculation_max_us_ = 0.0;
  float active_position_gripper_origin_ = 0.0F;
  bool position_stopping_ = false;
  std::atomic<std::uint64_t> gripper_cancel_through_seq_{0};
  std::vector<float> active_gripper_commands_;
  fr3::GripperCommandQueue gripper_commands_;
  std::atomic<bool> gripper_queue_overflow_{false};
  std::array<double, fr3::kJointDof> hold_q_{};
  bool have_hold_q_ = false;

  fr3::GripperFeedbackCache gripper_feedback_cache_;
  fr3::GripperFeedbackGuard gripper_feedback_guard_;
  mutable std::mutex gripper_cmd_mutex_;
  bool gripper_pending_ = false;
  bool gripper_closed_ = false;
  bool gripper_close_latched_ = false;
  std::thread gripper_command_thread_;
  std::atomic<bool> worker_failed_{false};
};

}  // namespace

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  try {
    const Args args = parse_args(argc, argv);
    if (args.check_config) {
      std::cout << "{\"action_space\":\"" << fr3::action_space_name(args.action_space)
                << "\",\"controller_mode\":\"" << (args.controller_mode == franka::ControllerMode::kJointImpedance ? "joint" : "cartesian")
                << "\",\"position_reference_mode\":\"" << args.position_reference_mode
                << "\",\"position_queue_mode\":\"" << args.position_queue_mode
                << "\",\"dynamics_factor\":" << args.dynamics_factor
                << ",\"position_acceleration_factor\":" << args.acceleration_factor()
                << ",\"position_jerk_factor\":" << args.jerk_factor()
                << ",\"lookahead_sec\":" << args.position_lookahead_sec
                << ",\"gripper_state_timeout\":" << args.gripper_state_timeout
                << ",\"robot_connection_created\":false}\n";
      return 0;
    }
    g_failure_phase = "open_diagnostics_then_connect_robot";
    std::cout << "Phase: construct/connect robot server @ " << args.robot_ip << "\n";
    return RobotServer(args).run();
  } catch (const std::exception& exc) {
    std::cerr << "robot_server failed [phase=" << g_failure_phase << "]: " << exc.what() << "\n";
    usage(argv[0]);
    return 1;
  }
  return 0;
}
