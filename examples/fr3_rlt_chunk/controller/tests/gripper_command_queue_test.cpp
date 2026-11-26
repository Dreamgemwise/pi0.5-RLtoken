#include "gripper_command_queue.hpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void check(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

fr3::GripperRowCommand entry(std::uint64_t index) {
  return {index + 1, (std::uint64_t{1} << 60) + index,
          static_cast<std::size_t>(index % 16),
          static_cast<float>(index % 16) / 16.0F};
}

bool equals(const fr3::GripperRowCommand& actual, std::uint64_t index) {
  const auto expected = entry(index);
  return actual.action_seq == expected.action_seq &&
         actual.action_id == expected.action_id && actual.row == expected.row &&
         actual.command == expected.command;
}

void empty_pop_does_not_modify_output() {
  fr3::GripperCommandQueue queue;
  auto output = entry(42);
  check(!queue.try_pop(output), "A new queue must be empty");
  check(equals(output, 42), "An empty pop changed the output command");
}

void full_queue_does_not_overwrite_and_wraps_in_fifo_order() {
  fr3::GripperCommandQueue queue;
  constexpr auto capacity = fr3::GripperCommandQueue::kCapacity;
  for (std::uint64_t cycle = 0; cycle < 9; ++cycle) {
    const auto base = cycle * capacity;
    for (std::uint64_t i = 0; i < capacity; ++i) {
      check(queue.try_push(entry(base + i)), "Queue filled before its advertised capacity");
    }
    check(!queue.try_push(entry(999999)), "A full queue accepted an extra command");
    check(!queue.try_push(entry(999998)), "A second full push overwrote a command");
    fr3::GripperRowCommand output;
    for (std::uint64_t i = 0; i < capacity; ++i) {
      check(queue.try_pop(output), "Queue lost a command after a rejected push");
      check(equals(output, base + i), "Queue broke FIFO order across index wraparound");
    }
    check(!queue.try_pop(output), "Drained queue was not empty");
  }
}

void freed_slots_preserve_older_unconsumed_commands() {
  fr3::GripperCommandQueue queue;
  constexpr auto capacity = fr3::GripperCommandQueue::kCapacity;
  for (std::uint64_t i = 0; i < capacity; ++i) {
    check(queue.try_push(entry(i)), "Initial fill failed");
  }
  fr3::GripperRowCommand output;
  for (std::uint64_t i = 0; i < capacity / 2; ++i) {
    check(queue.try_pop(output) && equals(output, i), "Partial drain lost order");
  }
  for (std::uint64_t i = capacity; i < capacity + capacity / 2; ++i) {
    check(queue.try_push(entry(i)), "A freed slot was unavailable");
  }
  check(!queue.try_push(entry(999999)), "Refilled queue exceeded capacity");
  for (std::uint64_t i = capacity / 2; i < capacity + capacity / 2; ++i) {
    check(queue.try_pop(output) && equals(output, i),
          "Reusing a slot damaged an older unconsumed command");
  }
  check(!queue.try_pop(output), "Partially refilled queue did not drain");
}

void concurrent_producer_consumer_preserve_payloads() {
  fr3::GripperCommandQueue queue;
  constexpr std::uint64_t count = 200000;
  std::atomic<bool> mismatch{false};

  std::thread producer([&]() {
    for (std::uint64_t i = 0; i < count; ++i) {
      while (!queue.try_push(entry(i))) {
        if (mismatch.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }
    }
  });
  std::thread consumer([&]() {
    fr3::GripperRowCommand output;
    for (std::uint64_t i = 0; i < count; ++i) {
      while (!queue.try_pop(output)) {
        std::this_thread::yield();
      }
      if (!equals(output, i)) {
        mismatch.store(true, std::memory_order_release);
        return;
      }
    }
  });
  producer.join();
  consumer.join();

  check(!mismatch.load(), "Concurrent transfer lost, duplicated or mixed command fields");
  fr3::GripperRowCommand output;
  check(!queue.try_pop(output), "Concurrent transfer left unexpected commands");
}

}  // namespace

int main() {
  try {
    empty_pop_does_not_modify_output();
    full_queue_does_not_overwrite_and_wraps_in_fifo_order();
    freed_slots_preserve_older_unconsumed_commands();
    concurrent_producer_consumer_preserve_payloads();
    std::cout << "Gripper command queue tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Gripper command queue test failed: " << error.what() << '\n';
    return 1;
  }
}
