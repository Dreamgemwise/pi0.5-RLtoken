#pragma once

// Offline trajectory loading and C2 interpolation. This header deliberately has
// no libfranka dependency so validation never needs a robot connection.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fr3::replay {

using Joints = std::array<double, 7>;
constexpr Joints kJointLow{{-2.85, -1.76, -2.85, -3.04, -2.85, 0.40, -2.85}};
constexpr Joints kJointHigh{{2.85, 1.76, 2.85, -0.15, 2.85, 3.65, 2.85}};
// Conservative replay preflight caps, below the libfranka FR3 maxima. They are
// independent of the model server's EMA and dynamics-factor settings.
constexpr double kReplayMaxVelocity = 1.0;
constexpr double kReplayMaxAcceleration = 5.0;
constexpr double kReplayMaxJerk = 1000.0;
constexpr const char* kCsvHeader = "time_s,q0,q1,q2,q3,q4,q5,q6,gripper_closed";

struct Waypoint {
  double time_s{};
  Joints q{};
  double gripper_closed{};
};

inline void validate_joints(const Joints& q) {
  for (std::size_t j = 0; j < q.size(); ++j) {
    if (!std::isfinite(q[j]) || q[j] < kJointLow[j] || q[j] > kJointHigh[j]) {
      throw std::invalid_argument("Joint " + std::to_string(j) + " outside replay soft limits");
    }
  }
}

inline std::vector<Waypoint> read_csv(std::istream& input) {
  std::string line;
  if (!std::getline(input, line)) throw std::invalid_argument("Empty replay trajectory");
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != kCsvHeader) throw std::invalid_argument(std::string("Expected CSV header: ") + kCsvHeader);
  std::vector<Waypoint> rows;
  std::size_t line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) throw std::invalid_argument("Empty CSV row " + std::to_string(line_number));
    std::array<double, 9> values{};
    std::istringstream fields(line);
    for (std::size_t col = 0; col < values.size(); ++col) {
      std::string field;
      if (!std::getline(fields, field, ',') || field.empty()) {
        throw std::invalid_argument("Missing CSV value at line " + std::to_string(line_number));
      }
      std::size_t consumed = 0;
      try { values[col] = std::stod(field, &consumed); }
      catch (...) { throw std::invalid_argument("Invalid CSV number at line " + std::to_string(line_number)); }
      if (consumed != field.size() || !std::isfinite(values[col])) {
        throw std::invalid_argument("Nonfinite or trailing CSV data at line " + std::to_string(line_number));
      }
    }
    std::string extra;
    if (std::getline(fields, extra, ',') || line.back() == ',') {
      throw std::invalid_argument("Extra CSV field at line " + std::to_string(line_number));
    }
    Waypoint row;
    row.time_s = values[0];
    std::copy_n(values.begin() + 1, 7, row.q.begin());
    row.gripper_closed = values[8];
    validate_joints(row.q);
    if (row.gripper_closed < 0.0 || row.gripper_closed > 1.0) {
      throw std::invalid_argument("gripper_closed must be in [0,1]");
    }
    if (rows.empty() ? row.time_s != 0.0 : row.time_s <= rows.back().time_s) {
      throw std::invalid_argument("Trajectory must start at t=0 with strictly increasing timestamps");
    }
    rows.push_back(row);
  }
  if (!input.eof()) throw std::invalid_argument("Failed reading trajectory CSV");
  if (rows.size() < 2) throw std::invalid_argument("Replay requires at least two waypoints");
  return rows;
}

inline std::vector<Waypoint> read_csv(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::invalid_argument("Cannot open replay trajectory: " + path);
  return read_csv(input);
}

struct JointSample {
  Joints q{}, dq{}, ddq{}, jerk{};
  std::size_t row{};
  double gripper_closed{};
};

using Polynomial = std::array<double, 6>;
inline double polynomial(const Polynomial& p, int degree, double x) {
  double result = p[degree];
  for (int k = degree - 1; k >= 0; --k) result = result * x + p[k];
  return result;
}

inline Polynomial derivative(const Polynomial& p) {
  Polynomial out{};
  for (std::size_t k = 1; k < p.size(); ++k) out[k - 1] = static_cast<double>(k) * p[k];
  return out;
}

// Isolate all real roots in [0,1] recursively at derivative roots. This is used
// only in preflight to evaluate polynomial extrema, never in the RT callback.
inline std::vector<double> roots_in_unit_interval(Polynomial p, int degree) {
  double magnitude = 0.0;
  for (double v : p) magnitude = std::max(magnitude, std::abs(v));
  const double epsilon = std::max(1e-14, magnitude * 1e-12);
  while (degree > 0 && std::abs(p[degree]) <= epsilon) --degree;
  if (degree == 0) return {};
  if (degree == 1) {
    const double x = -p[0] / p[1];
    return x >= 0.0 && x <= 1.0 ? std::vector<double>{x} : std::vector<double>{};
  }
  auto boundaries = roots_in_unit_interval(derivative(p), degree - 1);
  boundaries.insert(boundaries.begin(), 0.0);
  boundaries.push_back(1.0);
  std::sort(boundaries.begin(), boundaries.end());
  std::vector<double> roots;
  for (double x : boundaries) {
    if (std::abs(polynomial(p, degree, x)) <= epsilon) roots.push_back(x);
  }
  for (std::size_t i = 1; i < boundaries.size(); ++i) {
    double lo = boundaries[i - 1], hi = boundaries[i];
    double flo = polynomial(p, degree, lo), fhi = polynomial(p, degree, hi);
    if (flo == 0.0 || fhi == 0.0 || std::signbit(flo) == std::signbit(fhi)) continue;
    for (int iteration = 0; iteration < 60; ++iteration) {
      const double mid = (lo + hi) * 0.5;
      const double fm = polynomial(p, degree, mid);
      if (std::signbit(flo) == std::signbit(fm)) { lo = mid; flo = fm; }
      else hi = mid;
    }
    roots.push_back((lo + hi) * 0.5);
  }
  std::sort(roots.begin(), roots.end());
  roots.erase(std::unique(roots.begin(), roots.end(), [](double a, double b) {
    return std::abs(a - b) < 1e-10;
  }), roots.end());
  return roots;
}

struct QuinticSegment {
  double start_s{}, duration_s{};
  std::array<Polynomial, 7> coefficients{};

  static QuinticSegment make(double start, double duration, const Joints& q0, const Joints& q1,
                             const Joints& v0 = {}, const Joints& v1 = {},
                             const Joints& a0 = {}, const Joints& a1 = {}) {
    QuinticSegment segment;
    if (!std::isfinite(start) || !std::isfinite(duration) || duration <= 0.0) {
      throw std::invalid_argument("Invalid quintic segment times");
    }
    segment.start_s = start;
    segment.duration_s = duration;
    for (std::size_t j = 0; j < 7; ++j) {
      auto& c = segment.coefficients[j];
      c[0] = q0[j]; c[1] = v0[j] * duration; c[2] = 0.5 * a0[j] * duration * duration;
      const double r = q1[j] - c[0] - c[1] - c[2];
      const double v = v1[j] * duration - c[1] - 2.0 * c[2];
      const double a = a1[j] * duration * duration - 2.0 * c[2];
      c[3] = 10.0 * r - 4.0 * v + 0.5 * a;
      c[4] = -15.0 * r + 7.0 * v - a;
      c[5] = 6.0 * r - 3.0 * v + 0.5 * a;
      for (double value : c) if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite spline coefficient");
    }
    return segment;
  }

  JointSample sample(double time_s, double speed = 1.0) const {
    const double u = std::clamp((time_s - start_s) / duration_s, 0.0, 1.0);
    JointSample out;
    const double scale = speed / duration_s;
    for (std::size_t j = 0; j < 7; ++j) {
      const auto& c = coefficients[j];
      out.q[j] = ((((c[5] * u + c[4]) * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0];
      out.dq[j] = (((5*c[5]*u + 4*c[4])*u + 3*c[3])*u + 2*c[2])*u + c[1];
      out.ddq[j] = ((20*c[5]*u + 12*c[4])*u + 6*c[3])*u + 2*c[2];
      out.jerk[j] = (60*c[5]*u + 24*c[4])*u + 6*c[3];
      out.dq[j] *= scale;
      out.ddq[j] *= scale * scale;
      out.jerk[j] *= scale * scale * scale;
    }
    return out;
  }
};

struct Validation {
  double max_velocity{}, max_acceleration{}, max_jerk{};
};

constexpr double kStartupActualDriftTolerance = 0.02;
constexpr double kStartupDesiredTrackingTolerance = 0.05;

// Build the preparation segment from the first control state, not a q_d read
// while idle. Entering a motion can reset the desired position to the measured
// pose. Check actual motion between reads and validate the new segment in fixed
// time using the exact extrema of a stopped-to-stopped quintic. No root finding,
// heap allocation or networking on the successful RT startup path.
inline QuinticSegment make_start_alignment(
    const Joints& preflight_actual, const Joints& control_actual,
    const Joints& control_desired, const Joints& target,
    double duration_s, bool move_to_start, double max_start_error) {
  validate_joints(preflight_actual);
  validate_joints(control_actual);
  validate_joints(control_desired);
  validate_joints(target);
  if (!std::isfinite(duration_s) || duration_s < 2.0 ||
      !std::isfinite(max_start_error) || max_start_error <= 0.0 || max_start_error > 0.2) {
    throw std::invalid_argument("Invalid startup alignment settings");
  }
  double max_displacement = 0.0;
  for (std::size_t j = 0; j < 7; ++j) {
    if (std::abs(control_actual[j] - preflight_actual[j]) > kStartupActualDriftTolerance) {
      throw std::invalid_argument("Actual robot pose changed between preflight and first control state");
    }
    if (std::abs(control_desired[j] - control_actual[j]) > kStartupDesiredTrackingTolerance) {
      throw std::invalid_argument("First control desired position differs excessively from actual joints");
    }
    if (!move_to_start && std::abs(control_actual[j] - target[j]) > max_start_error) {
      throw std::invalid_argument("First control pose does not match episode start; --move-to-start is required");
    }
    max_displacement = std::max(max_displacement, std::abs(target[j] - control_desired[j]));
  }
  // q(t) is a convex blend of the two valid endpoints, hence also in limits.
  if (1.875 * max_displacement / duration_s > kReplayMaxVelocity ||
      (10.0 / std::sqrt(3.0)) * max_displacement / (duration_s * duration_s) > kReplayMaxAcceleration ||
      60.0 * max_displacement / (duration_s * duration_s * duration_s) > kReplayMaxJerk) {
    throw std::invalid_argument("Startup alignment exceeds dynamics caps; increase --time-to-start");
  }
  return QuinticSegment::make(0.0, duration_s, control_desired, target);
}

struct PlaybackClockState {
  double source_time_s{}, wait_elapsed_s{}, settle_elapsed_s{};
  bool waiting{}, timed_out{}, source_complete{};
};

// Pure scheduling core: source time cannot advance past an unacknowledged
// gripper event. The caller supplies the next event's recorded time, or +inf if
// none remain (also used when synchronization is disabled). No sleep/locks/I/O.
class PlaybackClock {
 public:
  PlaybackClock(double duration_s, double speed, double gripper_timeout_s)
      : duration_(duration_s), speed_(speed), timeout_(gripper_timeout_s) {
    if (!std::isfinite(duration_) || duration_ <= 0.0 || !std::isfinite(speed_) ||
        speed_ <= 0.0 || speed_ > 1.0 || !std::isfinite(timeout_) || timeout_ <= 0.0) {
      throw std::invalid_argument("Invalid playback clock settings");
    }
  }

  PlaybackClockState step(double period_s, double next_unacknowledged_event_s) noexcept {
    if (next_unacknowledged_event_s != previous_event_s_) state_.wait_elapsed_s = 0.0;
    previous_event_s_ = next_unacknowledged_event_s;
    if (begun_) {
      const double target = std::min(state_.source_time_s + period_s * speed_, duration_);
      // max prevents an erroneous stale ack from making time go backwards.
      state_.source_time_s = std::max(state_.source_time_s, std::min(target, next_unacknowledged_event_s));
    }
    begun_ = true;
    state_.waiting = next_unacknowledged_event_s <= state_.source_time_s + 1e-10;
    if (state_.waiting) state_.wait_elapsed_s += period_s;
    else state_.wait_elapsed_s = 0.0;
    state_.timed_out = state_.wait_elapsed_s >= timeout_;
    state_.source_complete = state_.source_time_s >= duration_ &&
        next_unacknowledged_event_s == std::numeric_limits<double>::infinity();
    if (state_.source_complete) state_.settle_elapsed_s += period_s;
    else state_.settle_elapsed_s = 0.0;
    return state_;
  }

 private:
  double duration_, speed_, timeout_;
  double previous_event_s_ = std::numeric_limits<double>::infinity();
  bool begun_ = false;
  PlaybackClockState state_{};
};

inline Validation validate_segments(const std::vector<QuinticSegment>& segments, double speed) {
  if (!std::isfinite(speed) || speed <= 0.0 || speed > 1.0) {
    throw std::invalid_argument("Replay speed must be finite and in (0,1]");
  }
  Validation result;
  for (const auto& segment : segments) {
    for (std::size_t j = 0; j < 7; ++j) {
      auto p = segment.coefficients[j];
      double derivative_scale = 1.0;
      for (int order = 0; order <= 3; ++order) {
        auto locations = roots_in_unit_interval(derivative(p), 4 - order);
        locations.push_back(0.0); locations.push_back(1.0);
        for (double u : locations) {
          const double value = polynomial(p, 5 - order, u) * derivative_scale;
          if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite spline value");
          if (order == 0 && (value < kJointLow[j] - 1e-10 || value > kJointHigh[j] + 1e-10)) {
            throw std::invalid_argument("Interpolated trajectory crosses joint " + std::to_string(j) + " soft limit");
          }
          if (order == 1) result.max_velocity = std::max(result.max_velocity, std::abs(value));
          if (order == 2) result.max_acceleration = std::max(result.max_acceleration, std::abs(value));
          if (order == 3) result.max_jerk = std::max(result.max_jerk, std::abs(value));
        }
        p = derivative(p);
        derivative_scale *= speed / segment.duration_s;
      }
    }
  }
  if (result.max_velocity > kReplayMaxVelocity || result.max_acceleration > kReplayMaxAcceleration ||
      result.max_jerk > kReplayMaxJerk) {
    const double factor = std::min({kReplayMaxVelocity / std::max(result.max_velocity, 1e-12),
        std::sqrt(kReplayMaxAcceleration / std::max(result.max_acceleration, 1e-12)),
        std::cbrt(kReplayMaxJerk / std::max(result.max_jerk, 1e-12)), 1.0});
    throw std::invalid_argument("Replay dynamics exceed preflight caps: max|dq|=" +
        std::to_string(result.max_velocity) + ", max|ddq|=" + std::to_string(result.max_acceleration) +
        ", max|jerk|=" + std::to_string(result.max_jerk) +
        "; use --speed <= " + std::to_string(speed * factor * 0.95));
  }
  return result;
}

class Trajectory {
 public:
  explicit Trajectory(std::vector<Waypoint> rows, bool stop_at_gripper_events = false)
      : rows_(std::move(rows)) {
    if (rows_.size() < 2) throw std::invalid_argument("Replay requires at least two waypoints");
    std::vector<Joints> v(rows_.size()), a(rows_.size());
    for (std::size_t i = 0; i < rows_.size(); ++i) {
      validate_joints(rows_[i].q);
      if (!std::isfinite(rows_[i].time_s) || !std::isfinite(rows_[i].gripper_closed) ||
          rows_[i].gripper_closed < 0.0 || rows_[i].gripper_closed > 1.0 ||
          (i == 0 ? rows_[i].time_s != 0.0 : rows_[i].time_s <= rows_[i - 1].time_s)) {
        throw std::invalid_argument("Invalid waypoint timestamp or gripper value");
      }
    }
    // Local quadratic derivatives give continuous velocity/acceleration at all
    // knots. Endpoints are stopped, so the complete replay can start/end smoothly.
    for (std::size_t i = 1; i + 1 < rows_.size(); ++i) {
      if (stop_at_gripper_events && (rows_[i].gripper_closed >= 0.5) !=
          (rows_[i - 1].gripper_closed >= 0.5)) continue;
      const double previous_dt = rows_[i].time_s - rows_[i - 1].time_s;
      const double next_dt = rows_[i + 1].time_s - rows_[i].time_s;
      for (std::size_t j = 0; j < 7; ++j) {
        const double previous_slope = (rows_[i].q[j] - rows_[i - 1].q[j]) / previous_dt;
        const double next_slope = (rows_[i + 1].q[j] - rows_[i].q[j]) / next_dt;
        v[i][j] = (next_dt * previous_slope + previous_dt * next_slope) / (previous_dt + next_dt);
        a[i][j] = 2.0 * (next_slope - previous_slope) / (previous_dt + next_dt);
      }
    }
    segments_.reserve(rows_.size() - 1);
    for (std::size_t i = 1; i < rows_.size(); ++i) {
      segments_.push_back(QuinticSegment::make(rows_[i-1].time_s,
          rows_[i].time_s - rows_[i-1].time_s, rows_[i-1].q, rows_[i].q,
          v[i-1], v[i], a[i-1], a[i]));
    }
  }

  const std::vector<Waypoint>& rows() const { return rows_; }
  const std::vector<QuinticSegment>& segments() const { return segments_; }
  double duration_s() const { return rows_.back().time_s; }
  Validation validate(double speed) const { return validate_segments(segments_, speed); }

  // `source_time_s` is recorded time (wall elapsed * playback speed). Binary
  // search and fixed-size arithmetic only: no allocations or locks in this call.
  JointSample sample(double source_time_s, double speed = 1.0) const {
    const double time = std::clamp(source_time_s, 0.0, duration_s());
    const auto upper = std::upper_bound(rows_.begin(), rows_.end(), time,
        [](double t, const Waypoint& row) { return t < row.time_s; });
    const auto row = static_cast<std::size_t>(std::distance(rows_.begin(), upper) - 1);
    const auto index = std::min(row, segments_.size() - 1);
    auto sample = segments_[index].sample(time, speed);
    sample.row = row;
    sample.gripper_closed = rows_[row].gripper_closed;
    return sample;
  }

 private:
  std::vector<Waypoint> rows_;
  std::vector<QuinticSegment> segments_;
};

}  // namespace fr3::replay
