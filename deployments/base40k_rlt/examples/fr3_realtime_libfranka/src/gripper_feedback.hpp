#pragma once

#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>

namespace fr3 {

struct GripperFeedback {
  double width = .08;
  double state_ts = 0.;             // Host wall time of last advancing SDK packet.
  double age_sec = -1.;             // Monotonic receipt age, not arm-message age.
  std::uint64_t device_time_ms = 0;
  bool valid = false, fresh = false, is_grasped = false;
  bool available = false, command_pending = false, close_latched = false;
  bool fault_latched = false;
};

// Only copy fixed-size data under this lock. Never hold it across SDK calls.
class GripperFeedbackCache {
 public:
  bool update(double width, bool grasped, std::uint64_t device_ms,
              double receipt_wall, double receipt_monotonic) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!std::isfinite(width) || width < -1e-6 || width > .0801 ||
        !std::isfinite(receipt_wall) || receipt_wall <= 0. || !std::isfinite(receipt_monotonic)) {
      state_.valid = false;
      return false;
    }
    if (have_packet_ && device_ms <= state_.device_time_ms) {
      // A duplicate must never refresh the age; a backwards device clock is
      // invalid rather than being presented as new sensor information.
      if (device_ms < state_.device_time_ms) state_.valid = false;
      return false;
    }
    state_.width = width; state_.is_grasped = grasped;
    state_.device_time_ms = device_ms; state_.state_ts = receipt_wall;
    state_.valid = true; last_monotonic_ = receipt_monotonic; have_packet_ = true;
    return true;
  }

  void invalidate() {
    std::lock_guard<std::mutex> lock(mutex_);
    state_.valid = false;
  }

  GripperFeedback snapshot_at(double now_monotonic, double timeout) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_locked(now_monotonic,timeout);
  }

  GripperFeedback snapshot(double timeout) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // Sample time after acquiring the lock, so a just-accepted packet cannot
    // appear spuriously "from the future" because of reader/writer ordering.
    const double now = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return snapshot_locked(now,timeout);
  }

 private:
  GripperFeedback snapshot_locked(double now_monotonic,double timeout) const {
    auto result = state_;
    result.age_sec = have_packet_ ? now_monotonic-last_monotonic_ : -1.;
    result.fresh = result.valid && std::isfinite(result.age_sec) &&
        result.age_sec >= 0. && result.age_sec <= timeout;
    return result;
  }

  mutable std::mutex mutex_;
  GripperFeedback state_;
  double last_monotonic_ = 0.;
  bool have_packet_ = false;
};

// A feedback failure cancels position execution until a server restart. A
// recovered sensor must not automatically resume an old action plan.
class GripperFeedbackGuard {
 public:
  bool update(bool required, bool action_active, const GripperFeedback& feedback) {
    if (required && action_active && !feedback.fresh) fault_latched_.store(true);
    return fault_latched_.load();
  }
  bool fault_latched() const { return fault_latched_.load(); }
 private:
  std::atomic<bool> fault_latched_{false};
};

} // namespace fr3
