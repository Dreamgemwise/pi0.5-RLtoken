#include "replay_trajectory.hpp"
#include "gripper_reset.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <franka/control_types.h>
#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/gripper_state.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

namespace {
using fr3::replay::Joints;
using fr3::replay::JointSample;
using fr3::replay::QuinticSegment;
using fr3::replay::Trajectory;
std::atomic<bool> g_stop{false};
void handle_signal(int) { g_stop.store(true); }

double wall_time() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct Args {
  std::string trajectory, robot_ip = "172.16.0.2", diagnostic_log;
  double speed = 0.5, time_to_start = 12.0, max_start_error = 0.05;
  double gripper_timeout = 15.0;
  bool move_to_start = false, dry_run = false, ignore_realtime_check = false;
  bool wait_for_gripper = true;
  bool reset_open_gripper = true;
  std::string gripper_mode = "lock";
  franka::ControllerMode controller_mode = franka::ControllerMode::kCartesianImpedance;
};

void usage(const char* program) {
  std::cerr << "Usage: " << program << " --trajectory <CSV> [--dry-run]\n"
            << "  [--robot-ip 172.16.0.2] [--speed 0.5] [--time-to-start 12]\n"
            << "  [--max-start-error 0.05] [--move-to-start]\n"
            << "  [--gripper-mode hold|lock|dataset] [--controller-mode cartesian|joint]\n"
            << "  [--no-wait-for-gripper] [--gripper-timeout 15]\n"
            << "  [--keep-gripper-on-reset] (default: open before arm alignment)\n"
            << "  [--diagnostic-log <CSV>] [--ignore-realtime-check]\n"
            << "Default lock preserves the first grasp; dataset permits recorded releases.\n"
            << "Without --move-to-start, current joints must already match the first row\n"
            << "within max-start-error. A smooth alignment precedes the recording timeline.\n";
  std::cerr << "By default, recorded time pauses at gripper changes until the command completes.\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  auto number = [](const std::string& text) {
    std::size_t consumed = 0;
    const double result = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(result)) throw std::invalid_argument("Invalid numeric argument: " + text);
    return result;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string key(argv[i]);
    auto value = [&]() {
      if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + key);
      return std::string(argv[++i]);
    };
    if (key == "--trajectory") args.trajectory = value();
    else if (key == "--robot-ip") args.robot_ip = value();
    else if (key == "--speed") args.speed = number(value());
    else if (key == "--time-to-start") args.time_to_start = number(value());
    else if (key == "--max-start-error") args.max_start_error = number(value());
    else if (key == "--gripper-timeout") args.gripper_timeout = number(value());
    else if (key == "--gripper-mode") args.gripper_mode = value();
    else if (key == "--diagnostic-log") args.diagnostic_log = value();
    else if (key == "--move-to-start") args.move_to_start = true;
    else if (key == "--dry-run") args.dry_run = true;
    else if (key == "--ignore-realtime-check") args.ignore_realtime_check = true;
    else if (key == "--no-wait-for-gripper") args.wait_for_gripper = false;
    else if (key == "--keep-gripper-on-reset") args.reset_open_gripper = false;
    else if (key == "--controller-mode") {
      const auto mode = value();
      if (mode == "cartesian") args.controller_mode = franka::ControllerMode::kCartesianImpedance;
      else if (mode == "joint") args.controller_mode = franka::ControllerMode::kJointImpedance;
      else throw std::invalid_argument("Unknown controller mode: " + mode);
    } else if (key == "--help" || key == "-h") { usage(argv[0]); std::exit(0); }
    else throw std::invalid_argument("Unknown argument: " + key);
  }
  if (args.trajectory.empty()) throw std::invalid_argument("--trajectory is required");
  if (!std::isfinite(args.speed) || args.speed <= 0.0 || args.speed > 1.0) {
    throw std::invalid_argument("--speed must be finite and in (0,1]");
  }
  if (!std::isfinite(args.time_to_start) || args.time_to_start < 2.0) {
    throw std::invalid_argument("--time-to-start must be finite and at least 2 seconds");
  }
  if (!std::isfinite(args.max_start_error) || args.max_start_error <= 0.0 || args.max_start_error > 0.2) {
    throw std::invalid_argument("--max-start-error must be finite and in (0,0.2] radians");
  }
  if (args.gripper_mode != "hold" && args.gripper_mode != "lock" && args.gripper_mode != "dataset") {
    throw std::invalid_argument("--gripper-mode must be hold, lock, or dataset");
  }
  if (args.gripper_timeout <= 0.0 || args.gripper_timeout > 60.0) {
    throw std::invalid_argument("--gripper-timeout must be in (0,60] seconds");
  }
  return args;
}

double max_difference(const Joints& a, const Joints& b) {
  double result = 0.0;
  for (std::size_t j = 0; j < 7; ++j) result = std::max(result, std::abs(a[j] - b[j]));
  return result;
}

const char* mode_name(franka::RobotMode mode) {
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

std::string quote_csv(const std::string& value) {
  std::string out = "\"";
  for (char c : value) { if (c == '"') out += '"'; out += c; }
  return out + '"';
}

void open_before_arm_reset(const Args& args) {
  if (!args.reset_open_gripper) {
    std::cout << "Reset gripper: explicitly retained (--keep-gripper-on-reset)\n";
    return;
  }
  std::ofstream journal;
  if (!args.diagnostic_log.empty()) {
    journal.open(args.diagnostic_log + ".reset_gripper.csv");
    if (!journal) throw std::runtime_error("Cannot open reset gripper journal");
    journal << "capture_ts,event,success,width_m,is_grasped\n";
  }
  if (g_stop.load()) throw std::runtime_error("Interrupted before gripper reset");
  franka::Gripper reset_gripper(args.robot_ip);
  std::cout << "Reset gripper: opening to 0.08 m; waiting before moving arm\n";
  if (journal) { journal << std::setprecision(17) << wall_time() << ",reset_open_start,,,\n"; journal.flush(); }
  try {
    const auto state = fr3::replay::open_gripper_for_reset(reset_gripper, [] { return g_stop.load(); });
    if (journal) {
      journal << std::setprecision(17) << wall_time() << ",reset_open_finished,1,"
              << state.width << ',' << state.is_grasped << '\n';
      journal.flush();
    }
    std::cout << "Reset gripper: open completed, width_m=" << state.width
              << ", is_grasped=" << state.is_grasped << "; new episode grasp lock starts cleared\n";
  } catch (...) {
    if (journal) { journal << std::setprecision(17) << wall_time() << ",reset_open_failed,0,,\n"; journal.flush(); }
    throw;
  }
}

// The worker owns its event list. The RT loop publishes only the consumed source
// time using atomics. Gripper networking, file I/O, and waiting never run in RT.
class GripperReplay {
 public:
  GripperReplay(const Args& args, const std::vector<fr3::replay::Waypoint>& rows)
      : mode_(args.gripper_mode), gripper_(args.robot_ip) {
    if (!args.diagnostic_log.empty()) {
      events_.open(args.diagnostic_log + ".gripper.csv");
      if (!events_) throw std::runtime_error("Cannot open gripper event log");
      events_ << "capture_ts,source_time_s,event_time_s,requested_closed,event,width_m,is_grasped,success\n";
    }
    const auto initial = gripper_.readOnce();
    width_.store(initial.width); grasped_.store(initial.is_grasped);
    last_closed_ = initial.is_grasped || initial.width < 0.04;
    latched_ = mode_ == "lock" && initial.is_grasped && !args.reset_open_gripper;
    bool previous = !(rows.front().gripper_closed >= 0.5);
    for (const auto& row : rows) {
      const bool closed = row.gripper_closed >= 0.5;
      if (commands_.empty() || closed != previous) commands_.push_back({row.time_s, closed});
      previous = closed;
    }
    std::cout << "Gripper: mode=" << mode_ << ", current_width_m=" << initial.width
              << ", is_grasped=" << initial.is_grasped << ", initial_close_latched=" << latched_.load()
              << ", recorded_state_events=" << commands_.size() << '\n';
    worker_ = std::thread([this] { run(); });
  }

  void publish(double source_time_s) noexcept {
    time_.store(source_time_s, std::memory_order_release);
    started_.store(true, std::memory_order_release);
  }

  bool failed() const { return failed_.load(std::memory_order_acquire); }
  double width() const { return width_.load(std::memory_order_relaxed); }
  bool grasped() const { return grasped_.load(std::memory_order_relaxed); }
  double next_event_time() const {
    auto index = completed_events_.load(std::memory_order_acquire);
    // Locked releases have no physical work to await. The worker still journals
    // them once their recorded timestamp is consumed.
    if (mode_ == "lock" && latched_.load(std::memory_order_acquire)) {
      while (index < commands_.size() && !commands_[index].closed) ++index;
    }
    return index < commands_.size() ? commands_[index].time_s : std::numeric_limits<double>::infinity();
  }
  bool all_events_completed() const {
    return completed_events_.load(std::memory_order_acquire) == commands_.size();
  }

  void finish(bool drain) noexcept {
    if (!worker_.joinable()) return;
    if (drain && !g_stop.load()) drain_.store(true);
    else cancel();
    auto last_stop = std::chrono::steady_clock::now();
    while (!done_.load()) {
      if (g_stop.load()) cancel();
      // A worker may have passed its last cancel check just before the first
      // stop(). Re-issue stop while cancelling so a late dispatch is stopped as
      // well. Networking remains outside the RT callback.
      if (cancel_.load() && std::chrono::steady_clock::now() - last_stop >= std::chrono::milliseconds(25)) {
        stop_command();
        last_stop = std::chrono::steady_clock::now();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    worker_.join();
    if (events_) events_.flush();
  }

  const std::string& error() const { return error_; }  // only after finish/join
  ~GripperReplay() { finish(false); }

 private:
  struct Event { double time_s; bool closed; };

  void cancel() noexcept {
    if (cancel_.exchange(true)) return;
    stop_command();
  }

  void stop_command() noexcept {
    try { if (started_.load()) gripper_.stop(); }
    catch (const std::exception& exc) { std::cerr << "Gripper stop failed: " << exc.what() << '\n'; }
  }

  void journal(const Event& event, const char* name, bool success) {
    if (events_) {
      events_ << std::setprecision(17) << wall_time() << ',' << time_.load() << ',' << event.time_s
              << ',' << event.closed << ',' << name << ',' << width_.load() << ','
              << grasped_.load() << ',' << success << '\n';
      events_.flush();
    }
  }

  void run() noexcept {
    try {
      std::size_t index = 0;
      while (!cancel_.load() && !g_stop.load()) {
        if (started_.load(std::memory_order_acquire) && index < commands_.size() &&
            commands_[index].time_s <= time_.load(std::memory_order_acquire) + 1e-10) {
          const Event event = commands_[index++];
          if (mode_ == "lock" && latched_.load() && !event.closed) {
            journal(event, "release_suppressed_by_lock", true);
            completed_events_.store(index, std::memory_order_release);
            continue;
          }
          if (event.closed && mode_ == "lock") latched_ = true;
          if (event.closed == last_closed_) {
            journal(event, "state_unchanged", true);
            completed_events_.store(index, std::memory_order_release);
            continue;
          }
          if (cancel_.load() || g_stop.load()) break;
          journal(event, "command_start", true);
          const bool success = event.closed ? gripper_.grasp(0.0, 0.1, 20.0, 0.08, 0.08)
                                            : gripper_.move(0.08, 0.1);
          if (cancel_.load() || g_stop.load()) break;
          const auto measured = gripper_.readOnce();
          width_.store(measured.width); grasped_.store(measured.is_grasped);
          last_closed_ = event.closed;
          journal(event, "command_finished", success);
          std::cout << "Gripper event: recorded_t=" << event.time_s << ", current_source_t="
                    << time_.load() << ", closed=" << event.closed << ", success=" << success
                    << ", width_m=" << measured.width << '\n';
          if (!success) throw std::runtime_error("Recorded gripper command returned false");
          completed_events_.store(index, std::memory_order_release);
          continue;
        }
        if (drain_.load() && (index == commands_.size() ||
            commands_[index].time_s > time_.load() + 1e-10)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    } catch (const std::exception& exc) {
      error_ = exc.what();
      failed_.store(true, std::memory_order_release);
      std::cerr << "Gripper replay failed: " << error_ << '\n';
    }
    done_.store(true);
  }

  std::string mode_, error_;
  franka::Gripper gripper_;
  std::vector<Event> commands_;
  std::ofstream events_;
  std::atomic<double> time_{0.0}, width_{0.0};
  std::atomic<std::size_t> completed_events_{0};
  std::atomic<bool> started_{false}, cancel_{false}, drain_{false}, done_{false}, failed_{false}, grasped_{false};
  bool last_closed_ = false;
  std::atomic<bool> latched_{false};
  std::thread worker_;
};

class Diagnostics {
 public:
  Diagnostics(const std::string& path, double duration) : path_(path), output_(path) {
    if (!output_) throw std::runtime_error("Cannot open replay diagnostics: " + path);
    samples_.resize(static_cast<std::size_t>(std::ceil(duration * 100.0)) + 20);
    output_ << "sample,capture_ts,elapsed_s,source_time_s,source_row,phase,robot_time_s,robot_mode,control_command_success_rate";
    for (const auto* group : {"q", "dq", "q_d", "dq_d", "ddq_d", "q_command", "dq_reference", "ddq_reference"}) {
      for (std::size_t j = 0; j < 7; ++j) output_ << ',' << group << '_' << j;
    }
    for (std::size_t i = 0; i < 6; ++i) output_ << ",O_F_ext_hat_K_" << i;
    for (std::size_t i = 0; i < 7; ++i) output_ << ",tau_ext_hat_filtered_" << i;
    for (std::size_t i = 0; i < 16; ++i) output_ << ",O_T_EE_" << i;
    output_ << ",gripper_reference_closed,gripper_width_m,gripper_is_grasped,current_errors,last_motion_errors\n";
    output_.flush();
    if (!output_) throw std::runtime_error("Cannot write replay diagnostic header");
  }

  void capture(const franka::RobotState& state, const JointSample& command, double elapsed,
               double source, int phase, const GripperReplay* gripper, bool final) noexcept {
    if (elapsed < next_s_ && !final) return;
    next_s_ = elapsed + 0.01;
    if (count_ == samples_.size()) { ++dropped_; return; }
    auto& s = samples_[count_++];
    s.capture_ts = wall_time(); s.elapsed_s = elapsed; s.source_time_s = source;
    s.row = command.row; s.phase = phase; s.robot_time_s = state.time.toSec();
    s.mode = state.robot_mode; s.success_rate = state.control_command_success_rate;
    s.q = state.q; s.dq = state.dq; s.q_d = state.q_d; s.dq_d = state.dq_d; s.ddq_d = state.ddq_d;
    s.command = command.q; s.dq_reference = command.dq; s.ddq_reference = command.ddq;
    s.wrench = state.O_F_ext_hat_K; s.tau_ext = state.tau_ext_hat_filtered; s.pose = state.O_T_EE;
    s.gripper_reference = command.gripper_closed;
    s.gripper_width = gripper ? gripper->width() : std::numeric_limits<double>::quiet_NaN();
    s.grasped = gripper ? gripper->grasped() : false;
    s.current_errors = state.current_errors; s.last_errors = state.last_motion_errors;
  }

  void finish() noexcept {
    if (finished_) return;
    finished_ = true;
    try {
      output_ << std::setprecision(17);
      double max_tracking = 0.0;
      for (std::size_t i = 0; i < count_; ++i) {
        const auto& s = samples_[i];
        max_tracking = std::max(max_tracking, max_difference(s.q, s.command));
        output_ << i << ',' << s.capture_ts << ',' << s.elapsed_s << ',' << s.source_time_s << ','
                << s.row << ',' << s.phase << ',' << s.robot_time_s << ',' << mode_name(s.mode) << ',' << s.success_rate;
        for (const auto& values : {s.q, s.dq, s.q_d, s.dq_d, s.ddq_d, s.command, s.dq_reference, s.ddq_reference}) array(values);
        array(s.wrench); array(s.tau_ext); array(s.pose);
        output_ << ',' << s.gripper_reference << ',' << s.gripper_width << ',' << s.grasped << ','
                << quote_csv(static_cast<std::string>(s.current_errors)) << ','
                << quote_csv(static_cast<std::string>(s.last_errors)) << '\n';
      }
      output_.flush();
      if (!output_) std::cerr << "Replay diagnostic write failed: " << path_ << '\n';
      else std::cout << "Replay diagnostics saved: " << path_ << ", samples=" << count_
                     << ", dropped=" << dropped_ << ", max|q-q_command|_rad=" << max_tracking << '\n';
    } catch (const std::exception& exc) { std::cerr << "Replay diagnostic finalization failed: " << exc.what() << '\n'; }
  }

  void native_log(const franka::ControlException& error) noexcept {
    try {
      std::ofstream output(path_ + ".native.csv");
      output << franka::logToCSV(error.log);
      std::cerr << "Native exception diagnostics: " << path_ << ".native.csv\n";
    } catch (const std::exception& exc) { std::cerr << "Native exception log failed: " << exc.what() << '\n'; }
  }
  ~Diagnostics() { finish(); }

 private:
  struct Sample {
    double capture_ts{}, elapsed_s{}, source_time_s{}, robot_time_s{}, success_rate{};
    std::size_t row{}; int phase{}; franka::RobotMode mode = franka::RobotMode::kOther;
    Joints q{}, dq{}, q_d{}, dq_d{}, ddq_d{}, command{}, dq_reference{}, ddq_reference{}, tau_ext{};
    std::array<double, 6> wrench{}; std::array<double, 16> pose{};
    double gripper_reference{}, gripper_width{}; bool grasped{};
    franka::Errors current_errors{}, last_errors{};
  };
  template <std::size_t N> void array(const std::array<double, N>& values) {
    for (double value : values) output_ << ',' << value;
  }
  std::string path_; std::ofstream output_; std::vector<Sample> samples_;
  std::size_t count_ = 0, dropped_ = 0; double next_s_ = 0.0; bool finished_ = false;
};

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_signal); std::signal(SIGTERM, handle_signal);
  std::cout << std::unitbuf;
  const char* stage = "parse_arguments";
  std::unique_ptr<Diagnostics> diagnostics;
  std::unique_ptr<GripperReplay> gripper;
  double elapsed = 0.0;
  std::size_t callbacks = 0;
  struct StartupSnapshot {
    bool captured = false;
    bool printed = false;
    Joints preflight_actual{}, preflight_desired{}, control_actual{}, control_desired{};
  } startup;
  auto print_startup = [&] {
    if (!startup.captured || startup.printed) return;
    startup.printed = true;
    std::cout << std::setprecision(17)
              << "Startup state: max_actual_drift_rad="
              << max_difference(startup.preflight_actual, startup.control_actual)
              << ", max_desired_reset_rad="
              << max_difference(startup.preflight_desired, startup.control_desired)
              << ", max_desired_actual_error_rad="
              << max_difference(startup.control_actual, startup.control_desired) << '\n';
    for (const auto& group : {
        std::pair<const char*, const Joints&>{"preflight_q", startup.preflight_actual},
        {"preflight_q_d", startup.preflight_desired}, {"first_control_q", startup.control_actual},
        {"first_control_q_d", startup.control_desired}}) {
      std::cout << group.first << "=[";
      for (std::size_t j = 0; j < 7; ++j) std::cout << (j ? "," : "") << group.second[j];
      std::cout << "]\n";
    }
  };
  try {
    const auto args = parse_args(argc, argv);
    stage = "load_validate_trajectory";
    const bool synchronized_gripper = args.wait_for_gripper && args.gripper_mode != "hold";
    const Trajectory trajectory(fr3::replay::read_csv(args.trajectory), synchronized_gripper);
    const auto validation = trajectory.validate(args.speed);
    constexpr double settle_s = 1.0;
    const double nominal_total_s = args.time_to_start + trajectory.duration_s() / args.speed + settle_s;
    std::size_t gripper_event_count = 1;
    for (std::size_t i = 1; i < trajectory.rows().size(); ++i) {
      if ((trajectory.rows()[i].gripper_closed >= 0.5) != (trajectory.rows()[i-1].gripper_closed >= 0.5)) {
        ++gripper_event_count;
      }
    }
    const double max_total_s = nominal_total_s + (synchronized_gripper ? gripper_event_count * args.gripper_timeout : 0.0);
    if (max_total_s > 3600.0) throw std::invalid_argument("Replay plus alignment/wait budget may not exceed 3600 seconds");
    std::cout << "Trajectory: " << args.trajectory << "\nRows: " << trajectory.rows().size()
              << ", recorded_duration_s=" << trajectory.duration_s() << ", speed=" << args.speed
              << ", replay_duration_s=" << trajectory.duration_s() / args.speed
              << ", smooth_alignment_s=" << args.time_to_start << ", final_settle_s=" << settle_s << '\n'
              << "Gripper synchronization=" << (synchronized_gripper ? "pause_at_recorded_changes" : "disabled")
              << ", event_count=" << gripper_event_count << ", per_event_timeout_s=" << args.gripper_timeout
              << ", nominal_total_s=" << nominal_total_s << ", diagnostic_budget_s=" << max_total_s << '\n'
              << "Coordinates: raw hardware radians, NO model joint-7 offset; C2 quintic interpolation\n"
              << "Validated max|dq|=" << validation.max_velocity << " rad/s, max|ddq|="
              << validation.max_acceleration << " rad/s^2, max|jerk|=" << validation.max_jerk << " rad/s^3\n"
              << "Controller=" << (args.controller_mode == franka::ControllerMode::kCartesianImpedance ? "cartesian" : "joint")
              << ", libfranka_rate_limit=true, lowpass=default, realtime_check="
              << (args.ignore_realtime_check ? "ignore" : "enforce")
              << ", gripper_mode=" << args.gripper_mode
              << ", reset_gripper=" << (args.reset_open_gripper ? "open_before_alignment" : "retain") << '\n';
    if (args.dry_run) {
      std::cout << "Dry run completed: no robot or gripper connection opened; current pose not checked.\n";
      return 0;
    }
    stage = "connect_robot";
    franka::Robot robot(args.robot_ip, args.ignore_realtime_check ? franka::RealtimeConfig::kIgnore
                                                               : franka::RealtimeConfig::kEnforce);
    stage = "check_start_pose";
    auto initial = robot.readOnce();
    std::cout << "Initial robot mode=" << mode_name(initial.robot_mode) << ", current_errors="
              << static_cast<std::string>(initial.current_errors) << '\n';
    if (initial.robot_mode != franka::RobotMode::kIdle || initial.current_errors) {
      throw std::runtime_error("Robot must be idle without current errors before replay");
    }
    fr3::replay::validate_joints(initial.q);
    startup.preflight_actual = initial.q;
    startup.preflight_desired = initial.q_d;
    const auto& first_q = trajectory.rows().front().q;
    const double start_error = max_difference(initial.q, first_q);
    std::cout << "Current-to-recorded-start max joint error=" << start_error
              << " rad, tolerance=" << args.max_start_error
              << ", move_to_start=" << args.move_to_start << '\n';
    if (!args.move_to_start && start_error > args.max_start_error) {
      throw std::runtime_error("Current pose does not match episode start; use the episode's start pose or explicitly --move-to-start");
    }
    // Validate the alignment before gripper connection or robot.control. No
    // collision thresholds are changed and no automatic recovery is performed.
    fr3::replay::make_start_alignment(initial.q, initial.q, initial.q, first_q,
                                    args.time_to_start, args.move_to_start, args.max_start_error);
    if (!args.diagnostic_log.empty()) diagnostics = std::make_unique<Diagnostics>(args.diagnostic_log, max_total_s);
    stage = "open_gripper_before_reset";
    open_before_arm_reset(args);
    if (g_stop.load()) throw std::runtime_error("Interrupted before arm reset");
    // Releasing a held object can change the measured idle pose. This refreshed
    // state is the reference for first-callback drift checks and alignment.
    initial = robot.readOnce();
    if (initial.robot_mode != franka::RobotMode::kIdle || initial.current_errors) {
      throw std::runtime_error("Robot must remain idle without errors after opening gripper");
    }
    fr3::replay::make_start_alignment(initial.q, initial.q, initial.q, first_q,
                                    args.time_to_start, args.move_to_start, args.max_start_error);
    startup.preflight_actual = initial.q;
    startup.preflight_desired = initial.q_d;
    stage = "initialize_gripper";
    if (args.gripper_mode != "hold") gripper = std::make_unique<GripperReplay>(args, trajectory.rows());
    else std::cout << "Gripper: hold mode; retaining post-reset state during playback\n";

    if (g_stop.load()) throw std::runtime_error("Interrupted before arm reset");

    stage = "control_replay";
    QuinticSegment alignment;
    bool initialized = false, gripper_failed = false, gripper_timed_out = false;
    fr3::replay::PlaybackClock playback_clock(trajectory.duration_s(), args.speed, args.gripper_timeout);
    double source_time = 0.0, settle_elapsed = 0.0;
    std::cout << "Startup: first control q_d seeds alignment; actual drift tolerance="
              << fr3::replay::kStartupActualDriftTolerance << " rad, desired/actual tolerance="
              << fr3::replay::kStartupDesiredTrackingTolerance << " rad.\n"
              << "Starting alignment, then recorded timeline. Phase: -1=startup, 0=align, 1=replay, 2=settle, 3=gripper_wait, 4=stop.\n";
    robot.control([&](const franka::RobotState& state, franka::Duration period) -> franka::JointPositions {
      ++callbacks;
      if (!initialized) {
        stage = "validate_first_control_state";
        startup.captured = true;
        startup.control_actual = state.q;
        startup.control_desired = state.q_d;
        JointSample startup_sample;
        startup_sample.q = state.q_d;
        startup_sample.gripper_closed = trajectory.rows().front().gripper_closed;
        if (diagnostics) diagnostics->capture(state, startup_sample, 0.0, 0.0, -1, gripper.get(), true);
        // On invalid startup, throw so libfranka cancels the motion. Sending
        // MotionFinished in the very first callback enters its finish handshake
        // before a normal position command has been accepted.
        alignment = fr3::replay::make_start_alignment(
            initial.q, state.q, state.q_d, first_q, args.time_to_start,
            args.move_to_start, args.max_start_error);
        initialized = true;
        stage = "control_replay";
        // Establish a normal first hold command, even if a stop was requested
        // during setup. Stop handling runs from the next control callback.
        return franka::JointPositions(state.q_d);
      }
      elapsed += period.toSec();
      int phase = 0;
      JointSample command;
      if (elapsed < args.time_to_start) command = alignment.sample(elapsed);
      else {
        const double next_event = synchronized_gripper ? gripper->next_event_time()
                                                       : std::numeric_limits<double>::infinity();
        const auto clock = playback_clock.step(period.toSec(), next_event);
        source_time = clock.source_time_s;
        settle_elapsed = clock.settle_elapsed_s;
        gripper_timed_out = clock.timed_out;
        phase = clock.waiting ? 3 : (clock.source_complete ? 2 : 1);
        command = trajectory.sample(source_time, args.speed);
        if (gripper) gripper->publish(source_time);
      }
      command.gripper_closed = trajectory.sample(source_time, args.speed).gripper_closed;
      gripper_failed = gripper && gripper->failed();
      const bool interrupted = g_stop.load() || gripper_failed || gripper_timed_out;
      if (interrupted) { phase = 4; command.q = state.q_d; command.dq = {}; command.ddq = {}; }
      const bool finished = interrupted || settle_elapsed >= settle_s;
      if (diagnostics) diagnostics->capture(state, command, elapsed, source_time, phase, gripper.get(), finished);
      const franka::JointPositions output(command.q);
      return finished ? franka::MotionFinished(output) : output;
    }, args.controller_mode, true);
    if (gripper) gripper->finish(!g_stop.load() && !gripper_failed && !gripper_timed_out);
    print_startup();
    if (diagnostics) diagnostics->finish();
    if (gripper_timed_out) throw std::runtime_error("Timed out waiting for recorded gripper event; replay stopped");
    if (gripper && gripper->failed()) throw std::runtime_error("Gripper failure stopped replay: " + gripper->error());
    std::cout << "Replay finished: reason=" << (g_stop.load() ? "signal" : "timeline_completed")
              << ", elapsed_s=" << elapsed << ", callbacks=" << callbacks << '\n';
    return g_stop.load() ? 130 : 0;
  } catch (const std::exception& exc) {
    if (gripper) gripper->finish(false);
    print_startup();
    std::cerr << "Replay failed: stage=" << stage << ", elapsed_s=" << elapsed
              << ", callbacks=" << callbacks << ", error=" << exc.what() << '\n';
    if (diagnostics) {
      if (const auto* control = dynamic_cast<const franka::ControlException*>(&exc)) diagnostics->native_log(*control);
      diagnostics->finish();
    }
    if (std::string(stage) == "parse_arguments") usage(argv[0]);
    return 1;
  }
}
