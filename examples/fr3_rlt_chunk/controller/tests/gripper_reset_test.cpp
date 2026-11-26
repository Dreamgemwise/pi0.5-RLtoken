#include "gripper_reset.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace std::chrono_literals;
using fr3::replay::open_gripper_for_reset;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Function>
void rejects_with(Function function, const std::string& expected) {
  try {
    function();
  } catch (const std::exception& error) {
    require(std::string(error.what()).find(expected) != std::string::npos,
            "Wrong failure: " + std::string(error.what()) + "; expected " + expected);
    return;
  }
  throw std::runtime_error("Opening unexpectedly succeeded; expected " + expected);
}

struct State {
  double width;
  bool is_grasped;
};

class FakeGripper {
 public:
  enum class Behavior { kSuccess, kFalse, kThrow, kWaitForStop, kDelayedDispatch };
  explicit FakeGripper(Behavior behavior) : behavior_(behavior) {}

  State readOnce() {
    ++read_calls;
    return {width.load(), grasped.load()};
  }

  bool move(double width_target, double speed) {
    ++move_calls;
    require(width_target == 0.08 && speed == 0.1, "Reset used an unexpected gripper target");
    move_started.store(true);
    if (behavior_ == Behavior::kThrow) throw std::runtime_error("fake move exception");
    if (behavior_ == Behavior::kFalse) {
      move_finished.store(true);
      return false;
    }
    if (behavior_ == Behavior::kSuccess) {
      std::this_thread::sleep_for(20ms);
      width.store(width_target);
      grasped.store(false);
      move_finished.store(true);
      return true;
    }
    // Simulate a command dispatched after the first cancellation stop. A stop
    // issued before dispatch has no effect, as on a real command/stop race.
    if (behavior_ == Behavior::kDelayedDispatch) {
      const auto first_stop_deadline = std::chrono::steady_clock::now() + 2s;
      while (stop_calls.load() == 0) {
        if (std::chrono::steady_clock::now() >= first_stop_deadline) {
          throw std::runtime_error("fake delayed dispatch never received cancellation");
        }
        std::this_thread::sleep_for(1ms);
      }
    }
    dispatched.store(true);
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!effective_stop.load()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        throw std::runtime_error("fake gripper was never stopped");
      }
      std::this_thread::sleep_for(1ms);
    }
    move_finished.store(true);
    return false;
  }

  bool stop() {
    const bool was_dispatched = dispatched.load();
    ++stop_calls;
    if (was_dispatched) effective_stop.store(true);
    return true;
  }

  std::atomic<int> read_calls{0}, move_calls{0}, stop_calls{0};
  std::atomic<bool> move_started{false}, move_finished{false}, dispatched{false}, effective_stop{false};
  std::atomic<double> width{0.025};
  std::atomic<bool> grasped{true};

 private:
  Behavior behavior_;
};

void successful_reset_waits_for_completion() {
  FakeGripper device(FakeGripper::Behavior::kSuccess);
  const auto state = open_gripper_for_reset(device, [] { return false; }, 1s);
  require(device.move_calls == 1 && device.move_finished,
          "Reset returned before the opening command completed");
  require(device.read_calls == 2, "Reset did not read completed opening state");
  require(std::abs(state.width - 0.08) < 1e-12 && !state.is_grasped,
          "Reset returned the old closed/grasped state");
  require(device.stop_calls == 0, "Successful opening was unexpectedly cancelled");
}

void unsuccessful_commands_prevent_reset() {
  FakeGripper failed(FakeGripper::Behavior::kFalse);
  rejects_with([&] { open_gripper_for_reset(failed, [] { return false; }, 1s); }, "returned false");
  require(failed.read_calls == 1, "False move was treated as a completed opening");

  FakeGripper throwing(FakeGripper::Behavior::kThrow);
  rejects_with([&] { open_gripper_for_reset(throwing, [] { return false; }, 1s); }, "fake move exception");
}

void cancelled_before_start_never_dispatches() {
  FakeGripper device(FakeGripper::Behavior::kSuccess);
  rejects_with([&] { open_gripper_for_reset(device, [] { return true; }, 1s); }, "interrupted before opening");
  require(device.move_calls == 0 && device.read_calls == 0,
          "Already cancelled reset touched the gripper");
}

void cancellation_stops_an_in_progress_command() {
  FakeGripper device(FakeGripper::Behavior::kWaitForStop);
  rejects_with([&] {
    open_gripper_for_reset(device, [&] { return device.move_started.load(); }, 1s);
  }, "interrupted");
  require(device.stop_calls > 0 && device.effective_stop && device.move_finished,
          "Cancelled reset did not stop and join the gripper command");
}

void timeout_stops_the_command_and_fails() {
  FakeGripper device(FakeGripper::Behavior::kWaitForStop);
  rejects_with([&] { open_gripper_for_reset(device, [] { return false; }, 10ms); }, "Timed out");
  require(device.stop_calls > 0 && device.move_finished,
          "Timed out reset did not stop and join the gripper command");
}

void repeated_stop_handles_dispatch_after_timeout() {
  FakeGripper device(FakeGripper::Behavior::kDelayedDispatch);
  rejects_with([&] { open_gripper_for_reset(device, [] { return false; }, 10ms); }, "Timed out");
  require(device.stop_calls >= 2 && device.effective_stop && device.move_finished,
          "Reset failed to stop a command dispatched after the first stop");
}

void invalid_timeout_never_dispatches() {
  FakeGripper device(FakeGripper::Behavior::kSuccess);
  rejects_with([&] { open_gripper_for_reset(device, [] { return false; }, 0ms); }, "positive");
  require(device.move_calls == 0 && device.read_calls == 0, "Invalid timeout touched the gripper");
}
}  // namespace

int main() {
  try {
    successful_reset_waits_for_completion();
    unsuccessful_commands_prevent_reset();
    cancelled_before_start_never_dispatches();
    cancellation_stops_an_in_progress_command();
    timeout_stops_the_command_and_fails();
    repeated_stop_handles_dispatch_after_timeout();
    invalid_timeout_never_dispatches();
    std::cout << "All gripper reset tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Gripper reset test failed: " << error.what() << '\n';
    return 1;
  }
}
