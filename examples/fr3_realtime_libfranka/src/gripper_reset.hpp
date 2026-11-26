#pragma once

#include <atomic>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <thread>

namespace fr3::replay {

// Run before arm control and before constructing the episode's grasp lock.
// Device has the libfranka Gripper move/stop/readOnce interface; accepting it as
// a template also lets the completion/failure/cancellation ordering be tested
// without any hardware. The caller only proceeds when a successful open returns.
template <class Device, class StopRequested>
auto open_gripper_for_reset(Device& device, StopRequested stop_requested,
                            std::chrono::milliseconds timeout = std::chrono::seconds(15)) {
  if (timeout.count() <= 0) throw std::invalid_argument("Reset gripper timeout must be positive");
  if (stop_requested()) throw std::runtime_error("Reset gripper interrupted before opening");
  auto state = device.readOnce();
  bool success = false;
  std::exception_ptr error;
  std::atomic<bool> done{false};
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::thread worker([&] {
    try {
      if (!stop_requested()) {
        success = device.move(0.08, 0.1);
        if (success) state = device.readOnce();
      }
    } catch (...) { error = std::current_exception(); }
    done.store(true, std::memory_order_release);
  });

  bool cancelled = false;
  bool timed_out = false;
  auto last_stop = std::chrono::steady_clock::time_point::min();
  while (!done.load(std::memory_order_acquire)) {
    const auto current = std::chrono::steady_clock::now();
    timed_out = timed_out || current >= deadline;
    cancelled = cancelled || stop_requested() || timed_out;
    // Repeat stop to cover cancellation racing with a not-yet-dispatched move.
    if (cancelled && (last_stop == std::chrono::steady_clock::time_point::min() ||
                      current - last_stop >= std::chrono::milliseconds(25))) {
      try { device.stop(); } catch (...) { /* still join the command worker */ }
      last_stop = std::chrono::steady_clock::now();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  worker.join();
  if (timed_out) throw std::runtime_error("Timed out opening gripper before reset");
  if (cancelled || stop_requested()) throw std::runtime_error("Reset gripper interrupted; arm reset not started");
  if (error) std::rethrow_exception(error);
  if (!success) throw std::runtime_error("Reset gripper open returned false; arm reset not started");
  return state;
}

}  // namespace fr3::replay
