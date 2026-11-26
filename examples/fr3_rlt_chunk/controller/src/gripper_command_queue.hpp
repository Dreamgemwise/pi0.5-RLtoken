#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fr3 {

struct GripperRowCommand {
  std::uint64_t action_seq = 0;
  std::uint64_t action_id = 0;
  std::size_t row = 0;
  float command = 0.0F;
};

// One servo producer and one non-real-time consumer. Both operations are
// bounded, allocation-free and non-blocking; a full queue never overwrites an
// unconsumed command. One additional slot distinguishes full from empty.
class GripperCommandQueue {
 public:
  static constexpr std::size_t kCapacity = 256;

  bool try_push(const GripperRowCommand& command) noexcept {
    const std::size_t write = write_index_.load(std::memory_order_relaxed);
    const std::size_t next = advance(write);
    if (next == read_index_.load(std::memory_order_acquire)) {
      return false;
    }
    entries_[write] = command;
    write_index_.store(next, std::memory_order_release);
    return true;
  }

  bool try_pop(GripperRowCommand& command) noexcept {
    const std::size_t read = read_index_.load(std::memory_order_relaxed);
    if (read == write_index_.load(std::memory_order_acquire)) {
      return false;
    }
    command = entries_[read];
    read_index_.store(advance(read), std::memory_order_release);
    return true;
  }

 private:
  static_assert(std::atomic<std::size_t>::is_always_lock_free,
                "Servo gripper queue requires lock-free index atomics");

  static constexpr std::size_t advance(std::size_t index) noexcept {
    return (index + 1) % (kCapacity + 1);
  }

  std::array<GripperRowCommand, kCapacity + 1> entries_{};
  alignas(64) std::atomic<std::size_t> write_index_{0};
  alignas(64) std::atomic<std::size_t> read_index_{0};
};

}  // namespace fr3
