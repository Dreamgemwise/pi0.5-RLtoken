#include "rlt_reset.hpp"
#include "rlt_control.hpp"
#include <iostream>
#include <limits>

void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
void finite_and_bounds(const fr3::InsertJointReset& motion){
  for(std::size_t j=0;j<7;++j){
    check(std::isfinite(motion.position()[j]),"finite joint reference");
    check(motion.position()[j]>=fr3::kJointLimitsLow[j] && motion.position()[j]<=fr3::kJointLimitsHigh[j],"soft joint bounds");
    check(std::abs(motion.velocity()[j])<=fr3::InsertJointReset::kVelocity+1e-9,"joint velocity bound");
    check(std::abs(motion.acceleration()[j])<=fr3::InsertJointReset::kAcceleration+1e-9,"joint acceleration bound");
  }
}
int main(){try{
  using M=fr3::InsertJointReset;
  const M::Joints start{-.05,.36,.37,-2.17,-.117,2.44,1.28};
  M motion;motion.begin(start);check(motion.position()==start,"first command is exact commanded start");
  check(motion.duration()>=12.,"reset keeps minimum twelve second joint move");
  for(int tick=0;tick<40000 && !motion.finished();++tick){motion.step(.001,false);finite_and_bounds(motion);}
  check(motion.finished(),"joint target finishes");
  for(std::size_t j=0;j<7;++j)check(std::abs(motion.position()[j]-fr3::kInsertResetJoints[j])<1e-12,"exact fixed insert target");
  M::Joints zeros{};check(M::actual_settled(fr3::kInsertResetJoints,zeros),"actual joints and velocity accepted");
  auto wrong=fr3::kInsertResetJoints;wrong[0]+=.02;
  check(!M::actual_settled(wrong,zeros),"command arrival alone is not measured completion");
  auto invalid=fr3::kInsertResetJoints;invalid[2]=std::numeric_limits<double>::quiet_NaN();
  check(!M::actual_settled(invalid,zeros),"NaN cannot count as actual settling");
  auto fast=zeros;fast[3]=.02;check(!M::actual_settled(fr3::kInsertResetJoints,fast),"moving actual arm is not settled");
  for(int cancel_at:{0,1,100,2000,6000,11999,12500}){
    M stopped;stopped.begin(start);
    for(int tick=0;tick<cancel_at && !stopped.finished();++tick)stopped.step(.001,false);
    auto before_v=stopped.velocity(),before_a=stopped.acceleration();
    auto before_q=stopped.position();stopped.step(.001,true);
    for(std::size_t j=0;j<7;++j){
      check(std::abs(stopped.position()[j]-before_q[j])<=M::kVelocity*.001+1e-8,"cancel does not snap position");
      check(std::abs(stopped.velocity()[j]-before_v[j])<=M::kAcceleration*.001+1e-8,"cancel keeps velocity continuous");
      check(std::abs(stopped.acceleration()[j]-before_a[j])<=M::kJerk*.001+1e-8,"cancel keeps acceleration continuous");
    }
    for(int tick=0;tick<10000 && !stopped.finished();++tick){stopped.step(.001,true);finite_and_bounds(stopped);}
    check(stopped.finished() && stopped.cancelled(),"cancel stops within constraints");
    for(double v:stopped.velocity())check(std::abs(v)<1e-9,"cancel terminal velocity zero");
  }
  fr3::ResetStatus status;status.begin(7,2,1.);check(status.active(),"reset active until true completion");
  status.request_cancel(fr3::ResetError::Cancelled);check(status.active() && status.cancel,"cancel request is not immediate completion");
  status.stopped(2.);check(status.state==fr3::ResetState::Cancelled && !status.active(),"bounded stop ends cancelled");
  status.begin(8,3,3.);status.request_cancel(fr3::ResetError::OpenFailed);status.stopped(4.);
  check(status.state==fr3::ResetState::Failed,"failed gripper never advances motion");
  // Real 2026-11-20 19:43 reset: SDK/reference reached commanded +50 mm,
  // while a benign impedance equilibrium offset left actual goal error 3.82
  // mm after an observed net lift of 41.527 mm. This must reach joint return.
  const std::array<double,3>actual_start{.5142645835876464,.184709221124649,.0788687542080879};
  const std::array<double,3>lift_goal{.5187254979957212,.1861082194171778,.124133701149929};
  const std::array<double,3>sdk{.5187254548072814,.1861082017421722,.1241337060928344};
  const std::array<double,3>actual_end{.5180970430374146,.1865891367197036,.1203960552811622};
  auto readiness=fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk,actual_end,true);
  check(readiness.ready && readiness.actual_goal_error_m>.0038 && readiness.actual_net_lift_m>.0415,
    "real 3.8mm impedance offset and 41.5mm lift advances to return");
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk,actual_end,false).ready,
    "unsettled reference SDK or measured arm cannot advance");
  auto not_lifted=actual_end;not_lifted[2]=actual_start[2]+.039;
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk,not_lifted,true).ready,
    "less than 40mm actual clearance cannot advance");
  auto lateral=actual_end;lateral[0]=actual_start[0]+.0101;
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk,lateral,true).ready,
    "over 10mm lateral drift cannot advance");
  auto sdk_short=sdk;sdk_short[2]-=.0006;
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk_short,actual_end,true).ready,
    "SDK short of lift endpoint cannot advance");
  auto ref_short=lift_goal;ref_short[2]-=.0006;
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,ref_short,sdk,actual_end,true).ready,
    "reference short of lift endpoint cannot advance");
  auto actual_far=actual_end;actual_far[2]=lift_goal[2]+.0101;
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk,actual_far,true).ready,
    "over 10mm actual goal error cannot advance");
  auto nan_pose=actual_end;nan_pose[0]=std::numeric_limits<double>::quiet_NaN();
  check(!fr3::insert_lift_readiness(actual_start,lift_goal,lift_goal,sdk,nan_pose,true).finite,
    "nonfinite lift telemetry cannot advance");
  double since=-1.;check(!fr3::insert_lift_stable(true,7.99,since),"lift duration gate");
  check(!fr3::insert_lift_stable(true,8.,since),"settle starts when all gates agree");
  check(!fr3::insert_lift_stable(true,8.24,since),"settle requires quarter second");
  check(fr3::insert_lift_stable(true,8.25,since),"settle permits joint return after quarter second");
  check(!fr3::insert_lift_stable(false,8.26,since) && since<0.,"any failed gate restarts settle interval");
  check(!fr3::insert_lift_stable(true,8.5,since),"reacquired readiness starts a new interval");
  check(fr3::insert_lift_stable(true,8.75,since),"new uninterrupted interval advances");
  fr3::RltControl control;fr3::RltEnvelope e;e.session=1;e.epoch=1;e.id=1;e.sent=100.;
  e.kind=fr3::RltKind::Handoff;e.owner=fr3::RltOwner::Hold;
  check(control.apply(e,100.,1.),"hold claim");e.kind=fr3::RltKind::Reset;e.id=2;
  check(control.apply(e,100.,1.01),"same hold epoch authorizes fixed reset");
  e.owner=fr3::RltOwner::Policy;e.id=3;check(!control.apply(e,100.,1.02),"policy owner cannot reset");
  e.owner=fr3::RltOwner::Hold;e.epoch=0;e.id=4;check(!control.apply(e,100.,1.03),"stale reset epoch rejected");
  check(std::string(fr3::kInsertResetTargetId)=="insert_123eps_episode109_start_v1","dataset-only profile identity");
  std::cout<<"insert reset profile, bounded motion/cancellation, actual completion and ownership checks passed\n";
  return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
