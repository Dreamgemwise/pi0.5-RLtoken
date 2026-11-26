#pragma once

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <ruckig/ruckig.hpp>

#include "common.hpp"

namespace fr3 {
inline constexpr const char* kInsertResetTargetId="insert_123eps_episode109_start_v1";
// Medoid of the first recorded raw joints from all 123 insert episodes.
// Selected episode 109, frame 0; parquet SHA256:
// 0383304a8c706fb3eebbe54784aa15cf510e387f7f001bcdb9b6879cccd7c62e
inline constexpr std::array<double,7> kInsertResetJoints{
  .09255766123533249,.01652565412223339,.23077096045017242,
  -2.3538546562194824,-.030089683830738068,2.2036571502685547,1.3130764961242676};
enum class ResetState : std::uint8_t { Idle,Braking,Opening,Lifting,Returning,Settling,Complete,Failed,Cancelled };
enum class ResetError : std::uint8_t { None,Cancelled,LeaseExpired,GripperUnavailable,GripperStale,
  OpenFailed,OpenTimeout,LiftTimeout,JointTimeout,TrackingTimeout,ControlFault,PlannerFailure };
inline const char* reset_state_name(ResetState s) noexcept {
  switch(s){case ResetState::Idle:return "idle";case ResetState::Braking:return "braking";
    case ResetState::Opening:return "opening";case ResetState::Lifting:return "lifting";
    case ResetState::Returning:return "returning";case ResetState::Settling:return "settling";
    case ResetState::Complete:return "complete";case ResetState::Failed:return "failed";
    case ResetState::Cancelled:return "cancelled";}
  return "failed";
}
inline const char* reset_error_name(ResetError s) noexcept {
  switch(s){case ResetError::None:return "";case ResetError::Cancelled:return "cancelled_by_hold_or_stop";
    case ResetError::LeaseExpired:return "ownership_lease_expired";
    case ResetError::GripperUnavailable:return "gripper_unavailable";
    case ResetError::GripperStale:return "gripper_feedback_stale";
    case ResetError::OpenFailed:return "gripper_open_failed";case ResetError::OpenTimeout:return "gripper_open_timeout";
    case ResetError::LiftTimeout:return "lift_tracking_timeout";case ResetError::JointTimeout:return "joint_motion_timeout";
    case ResetError::TrackingTimeout:return "actual_joint_settle_timeout";
    case ResetError::ControlFault:return "robot_control_fault";case ResetError::PlannerFailure:return "reset_planning_failed";}
  return "reset_failed";
}
inline bool reset_active_state(ResetState s) noexcept {
  return s==ResetState::Braking || s==ResetState::Opening || s==ResetState::Lifting ||
    s==ResetState::Returning || s==ResetState::Settling;
}
struct ResetStatus {
  ResetState state=ResetState::Idle;
  ResetError error=ResetError::None;
  std::uint64_t command_id=0,epoch=0;
  double stage_started=0.;
  bool cancel=false;
  bool active()const noexcept{return reset_active_state(state);}
  void begin(std::uint64_t id,std::uint64_t e,double now){
    if(!id || !e || !std::isfinite(now) || active())throw std::invalid_argument("Invalid reset request");
    command_id=id;epoch=e;cancel=false;error=ResetError::None;stage(ResetState::Braking,now);
  }
  void stage(ResetState s,double now)noexcept{state=s;stage_started=now;}
  void request_cancel(ResetError why)noexcept{if(active()){cancel=true;error=why;}}
  void stopped(double now)noexcept{stage(error==ResetError::Cancelled || error==ResetError::LeaseExpired?
    ResetState::Cancelled:ResetState::Failed,now);cancel=false;}
};

struct InsertLiftReadiness {
  bool finite=false,ready=false;
  double reference_goal_error_m=0.,sdk_goal_error_m=0.,actual_goal_error_m=0.;
  double actual_net_lift_m=0.,actual_lateral_drift_m=0.;
};
// The reset lift clears the insertion before the joint return. Cartesian
// impedance may retain a small static tracking offset, so actual displacement
// and bounded tracking are checked separately from SDK/reference arrival.
inline InsertLiftReadiness insert_lift_readiness(const std::array<double,3>& actual_start,
    const std::array<double,3>& goal,const std::array<double,3>& reference,
    const std::array<double,3>& sdk,const std::array<double,3>& actual,bool settled)noexcept{
  InsertLiftReadiness r;
  for(const auto& group:{actual_start,goal,reference,sdk,actual})
    for(double v:group)if(!std::isfinite(v))return r;
  r.finite=true;
  const auto distance=[](const std::array<double,3>& a,const std::array<double,3>& b){
    double squared=0.;for(std::size_t i=0;i<3;++i)squared+=(a[i]-b[i])*(a[i]-b[i]);return std::sqrt(squared);};
  r.reference_goal_error_m=distance(reference,goal);r.sdk_goal_error_m=distance(sdk,goal);
  r.actual_goal_error_m=distance(actual,goal);r.actual_net_lift_m=actual[2]-actual_start[2];
  r.actual_lateral_drift_m=std::hypot(actual[0]-actual_start[0],actual[1]-actual_start[1]);
  r.ready=settled && r.reference_goal_error_m<=.0005 && r.sdk_goal_error_m<=.0005 &&
    r.actual_net_lift_m>=.04 && r.actual_lateral_drift_m<=.01 && r.actual_goal_error_m<=.01;
  return r;
}
inline bool insert_lift_stable(bool ready,double elapsed,double& ready_since)noexcept{
  if(!std::isfinite(elapsed) || elapsed<8. || !ready)ready_since=-1.;
  else if(ready_since<0.)ready_since=elapsed;
  return ready_since>=0. && elapsed-ready_since>=.25;
}

// One precomputed 12-second-or-longer seven-joint trajectory. Cancellation is
// replanned from its exact current q/v/a into an independent bounded brake.
// This helper has no robot, gripper, network, or filesystem dependency.
class InsertJointReset {
 public:
  using Joints=std::array<double,7>;
  static constexpr double kDt=.001,kDuration=12.,kVelocity=.2,kAcceleration=.3,kJerk=1.;
  void begin(const Joints& start){
    q_=start;v_.fill(0.);a_.fill(0.);time_=0.;cancelled_=false;ready_=true;
    auto in=input();in.target_position=kInsertResetJoints;in.target_velocity.fill(0.);in.target_acceleration.fill(0.);
    in.minimum_duration=kDuration;in.control_interface=ruckig::ControlInterface::Position;
    bool already=true;for(std::size_t j=0;j<7;++j)already &= std::abs(q_[j]-in.target_position[j])<1e-10;
    if(already){duration_=0.;return;}calculate(in);duration_=trajectory_.get_duration();
  }
  const Joints& step(double dt,bool cancel){
    if(!ready_ || !std::isfinite(dt) || dt<0 || dt>.0015)throw std::invalid_argument("Invalid reset trajectory step");
    if(cancel && !cancelled_){auto in=input();in.control_interface=ruckig::ControlInterface::Velocity;
      in.synchronization=ruckig::Synchronization::None;in.target_velocity.fill(0.);in.target_acceleration.fill(0.);
      calculate(in);time_=0.;duration_=trajectory_.get_duration();cancelled_=true;}
    if(duration_>0){time_=std::min(duration_,time_+dt);trajectory_.at_time(time_,q_,v_,a_);}
    return q_;
  }
  bool finished()const noexcept{return ready_ && time_>=duration_;}
  bool cancelled()const noexcept{return cancelled_;}
  const Joints& position()const noexcept{return q_;}
  const Joints& velocity()const noexcept{return v_;}
  const Joints& acceleration()const noexcept{return a_;}
  double duration()const noexcept{return duration_;}
  static bool actual_settled(const Joints& q,const Joints& dq)noexcept{
    for(std::size_t j=0;j<7;++j)if(!std::isfinite(q[j]) || !std::isfinite(dq[j]) ||
      std::abs(q[j]-kInsertResetJoints[j])>.003 || std::abs(dq[j])>.005)return false;
    return true;
  }
 private:
  ruckig::InputParameter<7> input()const{
    ruckig::InputParameter<7> in;in.current_position=q_;in.current_velocity=v_;in.current_acceleration=a_;
    for(std::size_t j=0;j<7;++j){
      if(!std::isfinite(q_[j]) || q_[j]<kJointLimitsLow[j] || q_[j]>kJointLimitsHigh[j])
        throw std::invalid_argument("Reset current joint outside software limits");
      in.max_velocity[j]=kVelocity;in.max_acceleration[j]=kAcceleration;in.max_jerk[j]=kJerk;
    }
    return in;
  }
  void calculate(const ruckig::InputParameter<7>& in){
    ruckig::Ruckig<7> planner(kDt);
    if(!planner.validate_input(in,false,true) || planner.calculate(in,trajectory_)<0)
      throw std::runtime_error("Constrained insert reset trajectory planning failed");
    const auto extrema=trajectory_.get_position_extrema();
    for(std::size_t j=0;j<7;++j)if(extrema[j].min<kJointLimitsLow[j] || extrema[j].max>kJointLimitsHigh[j])
      throw std::runtime_error("Reset/brake trajectory leaves joint software limits");
  }
  Joints q_{},v_{},a_{};ruckig::Trajectory<7> trajectory_;
  double time_=0.,duration_=0.;bool ready_=false,cancelled_=false;
};
} // namespace fr3
