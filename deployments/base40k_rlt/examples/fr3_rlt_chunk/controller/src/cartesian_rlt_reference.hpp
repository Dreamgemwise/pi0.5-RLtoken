#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include <ruckig/ruckig.hpp>

#include "cartesian_pose_math.hpp"

namespace fr3 {

// RLT-only extension of the ordinary Cartesian reference. Model suffixes retain
// their existing time semantics; a human command is an explicit current goal
// and velocity, not a pretend 66.7ms curve already expired by 80ms lookahead.
// Only solver synchronization failure -111 is recoverable. The recovery is one
// validated braking integration from the unchanged planner/discrete state.
class RltCartesianReference {
 public:
  using CoordinateArray = CartesianVector;
  static constexpr double kDt = .001;

  struct Config {
    double lookahead_sec = .08;
    // Leave a small numerical margin from the coordinate derivative bounds.
    double derivative_margin = 1e-6;
  };

  struct Limits {
    CoordinateArray upper_velocity{}, lower_velocity{}, max_acceleration{}, max_jerk{};
    CoordinateArray lower_position{}, upper_position{};
  };

  struct State {
    CoordinateArray position{}, velocity{}, acceleration{};
    CoordinateArray discrete_velocity{}, discrete_acceleration{};
    bool initialized = false;
  };

  RltCartesianReference() : RltCartesianReference(Config{}) {}
  explicit RltCartesianReference(Config config) : config_(config) {
    if (!std::isfinite(config.lookahead_sec) || config.lookahead_sec < 0 ||
        config.lookahead_sec > .5 || !std::isfinite(config.derivative_margin) ||
        config.derivative_margin <= 0 || config.derivative_margin >= .01) {
      throw std::invalid_argument("Invalid Cartesian-coordinate reference configuration");
    }
  }

  // Derivatives belong to these xyz / fixed-local-SO(3)-log coordinates,
  // not raw FCI spatial twist. Production initialization requires a stationary
  // SDK command and supplies zeros. Further updates retain exact planner state.
  void reset(const CoordinateArray& q, const CoordinateArray& dq = CoordinateArray{},
             const CoordinateArray& ddq = CoordinateArray{}) {
    finite(q); finite(dq); finite(ddq);
    state_ = State{};
    state_.position = q;
    state_.discrete_velocity = dq;
    state_.discrete_acceleration = ddq;
    state_.acceleration = ddq;
    for (std::size_t j=0;j<6;++j) state_.velocity[j] = dq[j] + .5*kDt*ddq[j];
    state_.initialized = true;
    recovering_=false;
    recovery_count_=0;
    last_error_code_=0;
  }

  // Snapshots include continuous AND actual position-difference history.
  // Restoring one is suitable for deterministic non-realtime prediction.
  void restore(const State& state) {
    finite(state.position); finite(state.velocity); finite(state.acceleration);
    finite(state.discrete_velocity); finite(state.discrete_acceleration);
    if (!state.initialized) throw std::invalid_argument("Cannot restore uninitialized reference");
    state_ = state;
  }

  const CoordinateArray& step(const CartesianCurve& curve, double relative_time,
                         const Limits& limits) {
    if (!std::isfinite(relative_time)) throw std::invalid_argument("Invalid reference clock");
    const auto desired = curve.sample(relative_time + config_.lookahead_sec);
    return track(desired.q,desired.dq,limits,true);
  }

  const CoordinateArray& step_target(const CoordinateArray& target,
                         const CoordinateArray& desired_velocity,const Limits& limits) {
    return track(target,desired_velocity,limits,false);
  }

 private:
  const CoordinateArray& track(const CoordinateArray& target,
                         const CoordinateArray& desired_velocity,const Limits& limits,bool synchronize) {
    recovering_=false;
    try {
      return step_target_impl(target,desired_velocity,limits,synchronize);
    } catch (const PositionSynchronizationFailure&) {
      // step_target_impl has not committed any state on a solver failure.
      // A failed recovery brake is deliberately NOT swallowed: continuing
      // without a valid bounded command would be unsafe.
      const auto& result=brake(limits);
      recovering_=true;
      ++recovery_count_;
      last_error_code_=static_cast<int>(ruckig::ErrorSynchronizationCalculation);
      return result;
    }
  }

 public:
  bool recovering() const noexcept { return recovering_; }
  std::uint64_t recovery_count() const noexcept { return recovery_count_; }
  int last_error_code() const noexcept { return last_error_code_; }

#ifdef FR3_RLT_REFERENCE_TESTING
  // A real -111 is numerically rare and the logged rounded fixtures do not
  // reproduce it. Exercise the real production recovery path deterministically
  // without a runtime/environment flag capable of injecting robot faults.
  void inject_sync_failure_once_for_test() noexcept { fail_next_position_=true; }
#endif

 private:
  struct PositionSynchronizationFailure : std::exception {
    const char* what() const noexcept override { return "RLT position synchronization failed (-111)"; }
  };

  const CoordinateArray& step_target_impl(const CoordinateArray& target,
                         const CoordinateArray& desired_velocity,const Limits& limits,bool synchronize) {
    require_initialized();
    validate_limits(limits);
    const CartesianCurve::Sample desired{target,desired_velocity};
    finite(desired.q); finite(desired.dq);
    const auto input_base = input_for(limits);
    auto stopped = stop_trajectory(input_base);
    require_position_extrema(stopped, limits);

    // At a stationary endpoint the remaining floating-point error can be far
    // below a tiny numerical unit. Re-synchronizing six nearly zero position moves
    // is ill-conditioned in the installed solver. Continue the validated
    // brake instead: do not snap q/v/a or discard discrete output history.
    bool numerical_hold = true;
    for (std::size_t j=0;j<6;++j) {
      if (desired.q[j] < limits.lower_position[j] || desired.q[j] > limits.upper_position[j])
        throw std::runtime_error("Position reference target exceeds Cartesian chart limits");
      numerical_hold &= std::abs(desired.q[j]-state_.position[j])<=1e-12 &&
          std::abs(desired.dq[j])<=1e-12 && std::abs(state_.velocity[j])<=1e-9 &&
          std::abs(state_.acceleration[j])<=1e-7;
    }
    if (numerical_hold) return commit(stopped, limits);

    auto input = input_base;
    input.control_interface = ruckig::ControlInterface::Position;
    // Human streaming goals have no common multi-axis arrival deadline.
    // Keep every axis dynamically constrained, with one continuous state,
    // while removing the unnecessary Step2 Time synchronization calculation.
    input.synchronization=synchronize?ruckig::Synchronization::Time:ruckig::Synchronization::None;
    input.target_position = desired.q;
    input.target_acceleration.fill(0.);
    for (std::size_t j=0;j<6;++j) {
      const double error = desired.q[j] - state_.position[j];
      const double velocity = std::clamp(desired.dq[j], input.min_velocity.value()[j], input.max_velocity[j]);
      // Avoid an impossible terminal speed requiring an unnecessary loop
      // around a nearby target. Preserve bounded nonzero continuation when
      // the queue genuinely advances in the same direction.
      const double reachable_delta = input.max_acceleration[j] * std::max(config_.lookahead_sec, kDt);
      const double reachable = std::abs(state_.velocity[j]) + reachable_delta;
      const double distance_speed = std::sqrt(2. * input.max_acceleration[j] * std::abs(error));
      const double cap = std::min(reachable, distance_speed);
      input.target_velocity[j] = error*velocity > 0 ? std::copysign(std::min(std::abs(velocity), cap), velocity) : 0.;
    }
    // A terminal nonzero velocity must still admit a subsequent bounded stop.
    auto end = input;
    end.current_position = input.target_position;
    end.current_velocity = input.target_velocity;
    end.current_acceleration.fill(0.);
    if (!position_extrema_valid(stop_trajectory(end), limits)) input.target_velocity.fill(0.);

    ruckig::Trajectory<6> trajectory;
    calculate(input, trajectory);
    const auto stop_extrema = position_extrema(stopped);
    const auto candidate_extrema = position_extrema(trajectory);
    bool extra_loop = false;
    for (std::size_t j=0;j<6;++j) {
      const double lo = std::min({state_.position[j], desired.q[j], stop_extrema[j].min});
      const double hi = std::max({state_.position[j], desired.q[j], stop_extrema[j].max});
      extra_loop |= candidate_extrema[j].min < lo-1e-9 || candidate_extrema[j].max > hi+1e-9;
    }
    if (extra_loop || !position_extrema_valid(trajectory, limits)) {
      input.target_velocity.fill(0.);
      calculate(input, trajectory);
    }
    require_position_extrema(trajectory, limits);
    return commit(trajectory, limits);
  }

 public:
  const CoordinateArray& brake(const Limits& limits) {
    require_initialized();
    validate_limits(limits);
    auto trajectory = stop_trajectory(input_for(limits));
    require_position_extrema(trajectory, limits);
    return commit(trajectory, limits);
  }

  const State& state() const { return state_; }
  const CoordinateArray& position() const { return state_.position; }
  const CoordinateArray& velocity() const { return state_.velocity; }
  const CoordinateArray& acceleration() const { return state_.acceleration; }
  const CoordinateArray& discrete_velocity() const { return state_.discrete_velocity; }
  const CoordinateArray& discrete_acceleration() const { return state_.discrete_acceleration; }
  bool initialized() const { return state_.initialized; }
  const Config& config() const { return config_; }

 private:
  static void finite(const CoordinateArray& q) {
    for (double x:q) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite reference state");
  }
  void require_initialized() const {
    if (!state_.initialized) throw std::logic_error("Cartesian reference reference is uninitialized");
  }
  static void validate_limits(const Limits& limits) {
    for (const auto& a : {limits.upper_velocity,limits.lower_velocity,limits.max_acceleration,
                          limits.max_jerk,limits.lower_position,limits.upper_position}) finite(a);
    for (std::size_t j=0;j<6;++j) {
      if (limits.upper_velocity[j] <= 0 || limits.lower_velocity[j] >= 0 ||
          limits.max_acceleration[j] <= 0 || limits.max_jerk[j] <= 0 ||
          limits.lower_position[j] >= limits.upper_position[j]) {
        throw std::invalid_argument("Invalid reference derivative or position limits");
      }
    }
  }
  ruckig::InputParameter<6> input_for(const Limits& limits) const {
    ruckig::InputParameter<6> input;
    input.current_position=state_.position;
    input.current_velocity=state_.velocity;
    input.current_acceleration=state_.acceleration;
    CoordinateArray lower{};
    const double margin=1.-config_.derivative_margin;
    for (std::size_t j=0;j<6;++j) {
      input.max_velocity[j]=limits.upper_velocity[j]*margin;
      lower[j]=limits.lower_velocity[j]*margin;
      input.max_acceleration[j]=limits.max_acceleration[j]*margin;
      input.max_jerk[j]=limits.max_jerk[j]*margin;
    }
    input.min_velocity=lower;
    return input;
  }
  void calculate(const ruckig::InputParameter<6>& input, ruckig::Trajectory<6>& trajectory) {
    ruckig::Ruckig<6> calculator(kDt);
    // A shrinking state-dependent velocity limit may become infeasible.
    // Reject explicitly instead of clipping q or resetting velocity history.
    // Ruckig's exact current-state viability inequality can reject its own
    // boundary state after roundoff (a^2 == 2*j*remaining_velocity). Keep a
    // tightly bounded numerical tolerance here, while validating targets with
    // the library and never clipping the actual state.
    for (std::size_t j=0;j<6;++j) {
      const double v=input.current_velocity[j], a=input.current_acceleration[j];
      const double upper=input.max_velocity[j], lower=input.min_velocity.value()[j];
      const double room=a>=0?upper-v:v-lower;
      if (v>upper+1e-9 || v<lower-1e-9 || std::abs(a)>input.max_acceleration[j]+1e-9 ||
          a*a>2*input.max_jerk[j]*std::max(room,0.)+1e-8) {
        throw std::runtime_error("Reference state violates dynamic bounds");
      }
    }
    if (!calculator.validate_input(input,false,true)) throw std::runtime_error("Reference target violates dynamic bounds");
    auto result=calculator.calculate(input,trajectory);
    bool independent_retry = false;
    if (result == ruckig::ErrorSynchronizationCalculation &&
        input.control_interface == ruckig::ControlInterface::Position &&
        input.synchronization == ruckig::Synchronization::Time &&
        !input.per_dof_control_interface && !input.per_dof_synchronization) {
      // The installed solver can fail to synchronize almost identical
      // near-endpoint profiles. Only a stationary target within one
      // micro-unit on EVERY axis may be solved independently instead.
      // Preserve the exact continuous state, history and derivative bounds;
      // the caller still checks analytic extrema and commit() differences.
      bool near_stationary_target = true;
      for (std::size_t j=0;j<6;++j)
        near_stationary_target &= input.target_velocity[j] == 0. &&
            input.target_acceleration[j] == 0. &&
            std::abs(input.target_position[j]-input.current_position[j]) <= 1e-6;
      if (near_stationary_target) {
        auto independent = input;
        independent.synchronization = ruckig::Synchronization::None;
        independent_retry = true;
        result = calculator.calculate(independent,trajectory);
      }
    }
#ifdef FR3_RLT_REFERENCE_TESTING
    if (fail_next_position_ && input.control_interface==ruckig::ControlInterface::Position) {
      fail_next_position_=false;
      result=ruckig::ErrorSynchronizationCalculation;
    }
#endif
    if (result==ruckig::ErrorSynchronizationCalculation &&
        input.control_interface==ruckig::ControlInterface::Position)
      throw PositionSynchronizationFailure{};
    if (result < 0) throw std::runtime_error("Constrained reference planning failed: result="+
        std::to_string(static_cast<int>(result))+", interface="+
        (input.control_interface==ruckig::ControlInterface::Position ? "position" : "velocity")+
        (independent_retry ? ", retry=near_target_independent" : "")+
        "\n"+input.to_string());
  }
  ruckig::Trajectory<6> stop_trajectory(ruckig::InputParameter<6> input) {
    input.control_interface=ruckig::ControlInterface::Velocity;
    // Braking has no common arrival deadline: a stopped axis can hold while
    // the others decelerate. Time synchronization unnecessarily stretches
    // near-stationary profiles and can fail in Ruckig's synchronization step.
    // Position tracking above keeps its normal Time synchronization.
    input.synchronization=ruckig::Synchronization::None;
    input.target_velocity.fill(0.);
    input.target_acceleration.fill(0.);
    ruckig::Trajectory<6> trajectory;
    calculate(input,trajectory);
    return trajectory;
  }
  static std::array<ruckig::PositionExtrema,6> position_extrema(const ruckig::Trajectory<6>& trajectory) {
    std::array<ruckig::PositionExtrema,6> result;
    for(auto& e:result) { e.min=std::numeric_limits<double>::infinity();e.max=-e.min; }
    // This installed Ruckig version includes Profile::pf in extrema even in
    // velocity control, where pf is unused and can remain zero. Use the actual
    // integrated endpoint; retain its analytic interior/braking extrema.
    for(auto section:trajectory.get_profiles()) for(std::size_t j=0;j<6;++j) {
      section[j].pf=section[j].p.back();
      const auto e=section[j].get_position_extrema();
      result[j].min=std::min(result[j].min,e.min);
      result[j].max=std::max(result[j].max,e.max);
    }
    return result;
  }
  static bool position_extrema_valid(const ruckig::Trajectory<6>& trajectory, const Limits& limits) {
    const auto extrema=position_extrema(trajectory);
    for (std::size_t j=0;j<6;++j) {
      if (extrema[j].min < limits.lower_position[j]-1e-10 || extrema[j].max > limits.upper_position[j]+1e-10) return false;
    }
    return true;
  }
  static void require_position_extrema(const ruckig::Trajectory<6>& trajectory, const Limits& limits) {
    const auto extrema=position_extrema(trajectory);
    for(std::size_t j=0;j<6;++j) {
      if(extrema[j].min < limits.lower_position[j]-1e-10 || extrema[j].max > limits.upper_position[j]+1e-10)
        throw std::runtime_error("Reference cannot brake within Cartesian chart bounds: axis="+
            std::to_string(j+1)+", min="+std::to_string(extrema[j].min)+", max="+std::to_string(extrema[j].max));
    }
  }
  const CoordinateArray& commit(const ruckig::Trajectory<6>& trajectory, const Limits& limits) {
    State next=state_;
    trajectory.at_time(kDt,next.position,next.velocity,next.acceleration);
    finite(next.position); finite(next.velocity); finite(next.acceleration);
    for (std::size_t j=0;j<6;++j) {
      next.discrete_velocity[j]=(next.position[j]-state_.position[j])/kDt;
      next.discrete_acceleration[j]=(next.discrete_velocity[j]-state_.discrete_velocity[j])/kDt;
      const double discrete_jerk=(next.discrete_acceleration[j]-state_.discrete_acceleration[j])/kDt;
      constexpr double tolerance=2e-5;
      if (next.position[j] < limits.lower_position[j]-1e-10 || next.position[j] > limits.upper_position[j]+1e-10 ||
          next.discrete_velocity[j] > limits.upper_velocity[j]+tolerance ||
          next.discrete_velocity[j] < limits.lower_velocity[j]-tolerance ||
          std::abs(next.discrete_acceleration[j]) > limits.max_acceleration[j]+tolerance ||
          std::abs(discrete_jerk) > limits.max_jerk[j]+tolerance) {
        throw std::runtime_error("Constrained output position differences violate derivative bounds");
      }
    }
    state_=next;
    return state_.position;
  }

  Config config_;
  State state_;
  bool recovering_=false;
  std::uint64_t recovery_count_=0;
  int last_error_code_=0;
#ifdef FR3_RLT_REFERENCE_TESTING
  bool fail_next_position_=false;
#endif
};

} // namespace fr3
