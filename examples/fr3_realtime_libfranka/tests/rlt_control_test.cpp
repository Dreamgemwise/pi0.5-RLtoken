#include "rlt_control.hpp"
#include "cartesian_reference.hpp"
#include <iostream>
#include <stdexcept>
void require(bool x,const char* message){if(!x)throw std::runtime_error(message);}
fr3::RltEnvelope envelope(std::uint64_t id,std::uint64_t epoch,fr3::RltKind kind,fr3::RltOwner owner,double now=100.){
  fr3::RltEnvelope e;e.id=id;e.epoch=epoch;e.kind=kind;e.owner=owner;e.session=123;e.sent=now;return e;
}
int main(){try{
  using K=fr3::RltKind;using O=fr3::RltOwner;
  using G=fr3::RltGripperIntent;
  // Boot with an already-held object: command history is unknown. Never infer
  // open/closed from object width, and do not treat neutral as an open command.
  require(!fr3::rlt_gripper_intent_changes(G::Hold,false,false),"neutral hold never dispatches");
  require(fr3::rlt_gripper_intent_changes(G::Open,false,false),"first explicit RT opens despite unknown initial state");
  require(fr3::rlt_gripper_intent_changes(G::Close,false,false),"first explicit LT closes");
  require(!fr3::rlt_gripper_intent_changes(G::Open,true,false),"repeated known open is deduplicated");
  require(!fr3::rlt_gripper_intent_changes(G::Close,true,true),"repeated known close is deduplicated");
  require(fr3::rlt_gripper_intent_changes(G::Open,true,true),"known close->open transition dispatches");
  fr3::RltControl c;
  require(!c.apply(envelope(1,1,K::Policy,O::Policy),100,0),"motion cannot claim");
  require(!c.apply(envelope(2,1,K::Handoff,O::Human),100,0),"first claim must hold");
  require(c.apply(envelope(3,1,K::Handoff,O::Hold),100,0),"initial hold");
  require(c.apply(envelope(4,2,K::Handoff,O::Policy),100,.01),"policy handoff");
  require(c.apply(envelope(5,2,K::Policy,O::Policy),100,.02),"policy motion");
  require(c.apply(envelope(6,3,K::Handoff,O::Human),100,.03),"RB takeover");
  require(!c.apply(envelope(7,2,K::Policy,O::Policy),100,.04),"late inference refused");
  require(c.last_id()==6 && c.owner()==O::Human,"rejection keeps manual owner");
  require(c.apply(envelope(8,3,K::Teleop,O::Human),100,.05),"manual motion");
  require(!c.apply(envelope(8,3,K::Teleop,O::Human),100,.06),"duplicate refused");
  require(!c.apply(envelope(9,3,K::Heartbeat,O::Policy),100,.06),"owner mismatch refused");
  auto foreign=envelope(10,4,K::Handoff,O::Hold);foreign.session=999;
  require(!c.apply(foreign,100,.07),"no session stealing");
  require(c.expire(.301),"lease expires");
  require(c.owner()==O::Hold && c.epoch()==4 && !c.fresh(),"expiry revokes epoch");
  require(!c.apply(envelope(11,3,K::Heartbeat,O::Human),100,.31),"expired heartbeat cannot revive");
  require(!c.apply(envelope(12,4,K::Handoff,O::Human),100,.32),"expired handoff epoch cannot revive");
  require(c.apply(envelope(13,5,K::Handoff,O::Hold),100,.33),"recoverable new handoff");
  require(c.apply(envelope(14,6,K::Handoff,O::Policy),100,.34),"policy resumes after explicit handoff");
  require(!c.apply(envelope(15,6,K::Heartbeat,O::Policy,99),100,.35),"stale rejected");
  require(!c.apply(envelope(16,6,K::Heartbeat,O::Policy,101),100,.35),"future rejected");
  require(c.apply(envelope(18,6,K::Heartbeat,O::Policy),100,.355),"newer heartbeat before stop");
  require(c.apply(envelope(17,6,K::Stop,O::Policy),100,.36),"owned exit stop cannot be swallowed by heartbeat ID");
  require(c.stopped() && c.owner()==O::Hold,"stop latch");
  require(!c.apply(envelope(19,7,K::Handoff,O::Human),100,.37),"cannot recover stop");
  fr3::RltControl f;f.fault();require(!f.apply(envelope(1,1,K::Handoff,O::Hold),100,0),"fault stays latched");
  fr3::RltControl expired;
  require(expired.apply(envelope(1,1,K::Handoff,O::Hold),100,0),"expired-stop session claim");
  require(expired.expire(.3) && expired.epoch()==2 && !expired.fresh(),"expired-stop initial lease timeout");
  require(!expired.apply(envelope(2,1,K::Stop,O::Hold),100,.31),"expired-stop old epoch refused");
  auto other_session=envelope(3,2,K::Stop,O::Hold);other_session.session=456;
  require(!expired.apply(other_session,100,.32),"expired-stop foreign session refused");
  require(expired.apply(envelope(4,2,K::Stop,O::Hold),100,.33),"current owned stop allowed after lease expiration");
  require(expired.stopped() && !expired.fresh(),"expired owned stop permanently latched");
  fr3::RltControl recovery;
  require(recovery.apply(envelope(1,1,K::Handoff,O::Hold),100,0),"recovery initial claim");
  require(recovery.apply(envelope(2,2,K::Handoff,O::Human),100,.01),"recovery manual owner");
  require(!recovery.planner_recovery(.02,-100),"other errors are not recoverable");
  require(recovery.planner_recovery(.03,-111),"sync failure grants protected hold");
  require(recovery.owner()==O::Hold && recovery.epoch()==3 && recovery.fresh() && !recovery.stopped(),"protected hold retains a live session");
  require(recovery.planner_recovery_hold() && recovery.planner_recovery_count()==1 && recovery.planner_last_error_code()==-111,"recover diagnostics");
  require(!recovery.apply(envelope(3,2,K::Teleop,O::Human),100,.04),"old manual packet cannot revive");
  require(recovery.apply(envelope(4,3,K::Heartbeat,O::Hold),100,.05),"protected hold heartbeats work");
  require(recovery.owner()==O::Hold && recovery.planner_recovery_hold(),"heartbeat does not release protected hold");
  require(!recovery.apply(envelope(5,3,K::Policy,O::Policy),100,.06),"policy cannot take protected hold implicitly");
  require(!recovery.apply(envelope(6,5,K::Handoff,O::Human),100,.061),"queued future-epoch handoff cannot bypass recovery acknowledgement");
  auto resumed=envelope(7,4,K::Handoff,O::Policy);resumed.planner_recovery_ack=1;
  require(recovery.apply(resumed,100,.07),"new explicitly acknowledged handoff resumes");
  require(!recovery.planner_recovery_hold() && recovery.planner_recovery_count()==1,"resume clears hold but preserves counter");
  require(!recovery.apply(envelope(8,6,K::Handoff,O::Human),100,.071),"queued stale acknowledgement remains rejected after explicit resume");
  require(recovery.planner_recovery(.08,-111),"second protected hold");
  resumed.id=9;resumed.epoch=6;
  require(!recovery.apply(resumed,100,.09),"previous recovery acknowledgement cannot release a later hold");
  require(recovery.expire(.34) && !recovery.planner_recovery_hold() && !recovery.fresh(),"lease failure is distinct from recoverable planner hold");
  // Exercise the same constrained planner across a motion->brake->new endpoint.
  fr3::CartesianReference ref;fr3::CartesianVector origin{.5,.1,.2,0,0,0};ref.reset(origin);
  fr3::CartesianReference::Limits limits;for(int i=0;i<6;++i){limits.upper_velocity[i]=.03;limits.lower_velocity[i]=-.03;
    limits.max_acceleration[i]=.1;limits.max_jerk[i]=.5;limits.lower_position[i]=-3;limits.upper_position[i]=3;}
  fr3::CartesianCurve curve;curve.count=2;curve.times[1]=.1;curve.positions[0]=origin;curve.positions[1]=origin;curve.positions[1][0]+=.01;
  for(int i=0;i<100;++i)ref.step(curve,i*.001,limits);
  const auto before=ref.state();ref.brake(limits);const auto after=ref.state();
  require(std::abs(after.position[0]-before.position[0])<.0001,"handoff position continuous");
  require(std::abs(after.velocity[0]-before.velocity[0])<.001,"handoff velocity continuous");
  require(std::abs(after.acceleration[0]-before.acceleration[0])<.001,"handoff acceleration continuous");
  curve.positions[0]=ref.position();curve.positions[1]=ref.position();curve.positions[1][1]+=.003;
  curve.times[1]=1./15;
  // Resume uses retained planner state, not reset(q) with zero derivatives.
  for(int i=0;i<300;++i)ref.step(curve,i*.001,limits);
  require(std::abs(ref.position()[1]-.1)>.0001,"resumed teleop endpoint advances");
  std::cout<<"RLT arbitration, freshness, epoch and constrained handoff checks passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
