#pragma once

#include "common.hpp"
#include "joint_position_reference.hpp"

namespace fr3 {

// Fixed-size seed copied atomically with live state; rollout is non-realtime.
struct ReferenceSeed {
  bool valid = false;
  double capture_ts = 0.0;
  std::uint64_t action_id = 0, action_seq = 0;
  double phase = 0.0, policy_dt = kDefaultPolicyDt;
  bool stopping = false;
  PositionCurve curve;
  JointPositionReference::State reference;
  std::array<float, 50> gripper{};
  std::size_t gripper_count = 0;
  float gripper_origin = 0.0F;
};

inline float predicted_gripper(const ReferenceSeed& seed, double future) {
  if (seed.stopping || seed.gripper_count == 0) return seed.gripper_origin;
  const double phase = seed.phase + future;
  if (phase <= 0) return seed.gripper_origin;
  if (phase >= seed.gripper_count*seed.policy_dt) return seed.gripper[seed.gripper_count-1];
  const auto row=std::min(static_cast<std::size_t>(phase/seed.policy_dt),seed.gripper_count-1);
  const float before=row==0?seed.gripper_origin:seed.gripper[row-1];
  const double fraction=(phase-row*seed.policy_dt)/seed.policy_dt;
  return clamp_float(static_cast<float>(before+fraction*(seed.gripper[row]-before)),0.F,1.F);
}

// Same integrator and position-dependent limit provider as the live command
// path. Cancellation returns false; never publish a partially filled forecast.
template<class LimitsProvider,class Cancel>
bool predict_position_reference(const ReferenceSeed& seed,
    JointPositionReference::Config config,LimitsProvider limits_for,Cancel cancelled,
    PositionReference& prediction) {
  if(!seed.valid || seed.curve.count==0 || seed.gripper_count>seed.gripper.size() ||
      !std::isfinite(seed.phase) || !std::isfinite(seed.policy_dt) || seed.policy_dt<=0.)
    throw std::invalid_argument("Invalid constrained-reference prediction seed");
  JointPositionReference predictor(config);
  predictor.restore(seed.reference);
  prediction=PositionReference{};
  prediction.action_id=seed.action_id;prediction.action_seq=seed.action_seq;
  prediction.start_ts=seed.capture_ts;prediction.policy_dt=seed.policy_dt;
  prediction.count=PositionReference::kMaxKnots;
  prediction.positions[0]=predictor.position();
  prediction.gripper[0]=predicted_gripper(seed,0.);
  double simulated=0.;
  for(std::size_t row=1;row<prediction.count;++row) {
    while(simulated+1e-10 < row*seed.policy_dt) {
      if(cancelled()) return false;
      simulated+=JointPositionReference::kDt;
      const auto limits=limits_for(predictor.position());
      if(seed.stopping) predictor.brake(limits);
      else predictor.step(seed.curve,std::min(seed.phase+simulated,
          seed.curve.times[seed.curve.count-1]),limits);
    }
    // Preserve the actual ceil-to-1ms rollout timestamp, not a nominal 15Hz one.
    prediction.times[row]=simulated;
    prediction.positions[row]=predictor.position();
    prediction.gripper[row]=predicted_gripper(seed,simulated);
  }
  prediction.tail_hold=true;
  for(std::size_t j=0;j<7;++j)
    prediction.tail_hold &= std::abs(predictor.velocity()[j])<1e-9 &&
        std::abs(predictor.acceleration()[j])<1e-7 &&
        std::abs(predictor.discrete_velocity()[j])<1e-9 &&
        std::abs(predictor.discrete_acceleration()[j])<1e-7;
  return true;
}

} // namespace fr3
