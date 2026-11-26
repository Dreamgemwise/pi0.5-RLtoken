#define FR3_RLT_REFERENCE_TESTING
#include "cartesian_rlt_reference.hpp"
#include "cartesian_reference.hpp"
#include <iostream>
#include <limits>

namespace {
using Ref=fr3::RltCartesianReference;
using Vector=fr3::CartesianVector;
void check(bool value,const char* message){if(!value)throw std::runtime_error(message);}
template<class F>void rejects(F function){bool failed=false;try{function();}catch(const std::exception&){failed=true;}
  check(failed,"Expected invalid input to remain fatal");}

template<class T>typename T::Limits limits(){typename T::Limits result;
  for(int j=0;j<6;++j){result.upper_velocity[j]=(j<3?.05:.3)/std::sqrt(3.);
    result.lower_velocity[j]=-result.upper_velocity[j];result.max_acceleration[j]=(j<3?.15:.8)/std::sqrt(3.);
    result.max_jerk[j]=(j<3?1.:4.)/std::sqrt(3.);result.lower_position[j]=-1.;result.upper_position[j]=1.;}
  return result;}

void bounded(const Ref::State& before,const Ref::State& after,const Ref::Limits& bound){
  for(int j=0;j<6;++j){
    check(after.position[j]>=bound.lower_position[j]-1e-10 && after.position[j]<=bound.upper_position[j]+1e-10,"Position bound violated");
    check(std::abs(after.discrete_velocity[j])<=bound.upper_velocity[j]+2e-5,"Velocity bound violated");
    check(std::abs(after.discrete_acceleration[j])<=bound.max_acceleration[j]+2e-5,"Acceleration bound violated");
    check(std::abs((after.discrete_acceleration[j]-before.discrete_acceleration[j])/.001)<=bound.max_jerk[j]+2e-5,"Jerk bound violated");
  }
}

void stop_and_check(Ref& reference,const Ref::Limits& bound){
  for(int tick=0;tick<2000;++tick){const auto before=reference.state();reference.brake(bound);bounded(before,reference.state(),bound);}
  for(double value:reference.velocity())check(std::abs(value)<1e-9,"Recovery did not reach zero velocity");
  for(double value:reference.acceleration())check(std::abs(value)<1e-9,"Recovery did not reach zero acceleration");
}

void policy_parity(){
  fr3::CartesianReference original;Ref rlt;
  Vector origin{.5,.1,.2,0,0,0};original.reset(origin);rlt.reset(origin);
  const auto old_bounds=limits<fr3::CartesianReference>();const auto bounds=limits<Ref>();
  fr3::CartesianCurve curve;std::array<Vector,50>targets{};
  for(int j=0;j<50;++j)targets[j]={.5+.0003*j,.1+.0001*j,.2-.0001*j,.0001*j,0,-.0002*j};
  fr3::build_cartesian_suffix(curve,targets,50,1./15,0.,origin);
  for(int tick=0;tick<900;++tick){original.step(curve,tick*.001,old_bounds);rlt.step(curve,tick*.001,bounds);
    check(original.position()==rlt.position() && original.velocity()==rlt.velocity() && original.acceleration()==rlt.acceleration(),"Ordinary policy reference changed");
    check(original.discrete_velocity()==rlt.discrete_velocity() && original.discrete_acceleration()==rlt.discrete_acceleration(),"Policy discrete history changed");}
  check(rlt.recovery_count()==0 && !rlt.recovering(),"Nonfault policy unexpectedly recovered");
}

void no_lookahead_and_streaming(){
  const auto bounds=limits<Ref>();Vector origin{.5,.1,.2,0,0,0};Ref reference;reference.reset(origin);
  // No time parameter or curve exists on this API: exact streaming targets
  // remain valid even when command spacing is shorter than policy lookahead.
  Vector target=origin;
  for(int tick=0;tick<6000;++tick){
    if(tick%67==0){const double t=tick*.001;
      target={.5+.005*std::sin(t),.1+.004*std::cos(t),.2+.003*std::sin(2*t),
              .01*std::sin(.5*t),.005*std::cos(t),-.01*std::sin(t)};}
    const auto before=reference.state();reference.step_target(target,{},bounds);bounded(before,reference.state(),bounds);
  }
  target=origin;
  for(int tick=0;tick<9000;++tick){const auto before=reference.state();reference.step_target(target,{},bounds);bounded(before,reference.state(),bounds);}
  for(int j=0;j<6;++j)check(std::abs(reference.position()[j]-target[j])<1e-8,"Manual target did not converge");
  check(reference.recovery_count()==0,"Streaming None path unexpectedly needed a sync recovery");
}

void injected_failure_preserves_history(){
  const auto bounds=limits<Ref>();Ref reference,brake_control;Vector origin{.5,.1,.2,0,0,0},target=origin;target[0]+=.005;target[1]-=.004;
  reference.reset(origin);
  for(int tick=0;tick<160;++tick)reference.step_target(target,{},bounds);
  const auto before=reference.state();brake_control.restore(before);brake_control.brake(bounds);
  reference.inject_sync_failure_once_for_test();reference.step_target(target,{},bounds);
  check(reference.recovering() && reference.recovery_count()==1 && reference.last_error_code()==-111,"Typed sync failure did not report recovery");
  check(reference.position()==brake_control.position() && reference.velocity()==brake_control.velocity() &&
        reference.acceleration()==brake_control.acceleration() && reference.discrete_velocity()==brake_control.discrete_velocity() &&
        reference.discrete_acceleration()==brake_control.discrete_acceleration(),"Recovery reset state or did not use exact brake integration");
  bounded(before,reference.state(),bounds);
  stop_and_check(reference,bounds);
  const auto held=reference.state();target=held.position;target[0]-=.002;
  reference.step_target(target,{},bounds);check(!reference.recovering() && reference.recovery_count()==1,"Fresh explicit tracking did not clear one-tick recovery flag");
  for(int tick=0;tick<1000;++tick)reference.step_target(target,{},bounds);
  check(reference.position()[0]<held.position[0]-.001,"New human goal failed to resume continuously after hold");
}

void policy_failure_brakes(){
  const auto bounds=limits<Ref>();Ref reference;Vector origin{.5,.1,.2,0,0,0};reference.reset(origin);
  fr3::CartesianCurve curve;curve.count=2;curve.times[0]=0;curve.times[1]=1.;curve.positions[0]=origin;
  curve.positions[1]=origin;curve.positions[1][2]+=.01;
  for(int tick=0;tick<100;++tick)reference.step(curve,tick*.001,bounds);
  Ref braking;braking.restore(reference.state());braking.brake(bounds);
  reference.inject_sync_failure_once_for_test();reference.step(curve,.1,bounds);
  check(reference.recovering() && reference.recovery_count()==1,"Policy synchronization fault escaped protective brake");
  check(reference.position()==braking.position() && reference.velocity()==braking.velocity(),"Policy recovery failed exact continuation");
}

void logged_state(const Vector& position,const Vector& velocity,const Vector& acceleration,const Vector& target){
  Ref reference;Ref::State state;state.initialized=true;state.position=position;state.velocity=velocity;
  state.acceleration=acceleration;state.discrete_acceleration=acceleration;
  for(int j=0;j<6;++j)state.discrete_velocity[j]=velocity[j]-.0005*acceleration[j];
  reference.restore(state);const auto bounds=limits<Ref>();
  // These decimal fixtures did NOT reproduce the original numerical failure.
  // Validate direct None tracking, plus an explicit injected -111 recovery.
  Ref expected;expected.restore(state);expected.brake(bounds);
  reference.inject_sync_failure_once_for_test();reference.step_target(target,{},bounds);
  check(reference.recovering() && reference.position()==expected.position() && reference.velocity()==expected.velocity(),"Logged-state recovery did not continue exact dynamic state");
  bounded(state,reference.state(),bounds);stop_and_check(reference,bounds);
  for(int tick=0;tick<2500;++tick){const auto before=reference.state();reference.step_target(target,{},bounds);bounded(before,reference.state(),bounds);}
  for(int j=0;j<6;++j)check(std::abs(reference.position()[j]-target[j])<1e-8,"Logged target did not converge after recovery");
}

void logged_fixtures(){
  logged_state({.5155354897014801,.1817533845325019,.1306507673824064,.1110488033923158,.06764263400798835,-.07576346765540168},
      {-.0002354591059159939,.0006300461320193363,-.0006300504975820077,-2.222663980401448e-05,-.0006583061963596757,.0007794950524151843},
      {0,-.0269724652270378,.02697255867174263,0,0,0},
      {.5155292444479851,.181763195973546,.1306409558393889,.1110478268783669,.0676229935145916,-.07574137174848874});
  logged_state({.5144904008408354,.1854138516899871,.123516424279502,.08853637051663198,.05960275781344115,-.07866966959385663},
      {-.0005057823264389926,-.0005057874170769008,-.0005057886576450154,7.07338430375314e-05,.002023149668269443,.001338819161602521},
      {.02416664107239531,.02416676268823563,.02416679232548352,0,-.09666705075203084,-.01715680491154371},
      {.5144833438468294,.1854067945894397,.1235093671529908,.08853893987932292,.05963098621563132,-.07864536719056564});
}

void invalid_inputs_stay_fatal(){
  Ref reference;Vector origin{.5,.1,.2,0,0,0};reference.reset(origin);const auto bounds=limits<Ref>();
  const auto before=reference.state();auto target=origin;target[0]=std::numeric_limits<double>::quiet_NaN();
  rejects([&]{reference.step_target(target,{},bounds);});target=origin;target[0]=2.;
  rejects([&]{reference.step_target(target,{},bounds);});
  check(reference.recovery_count()==0 && reference.position()==before.position,"Invalid target was silently recovered");
  auto malformed=bounds;malformed.max_jerk[0]=0.;rejects([&]{reference.step_target(origin,{},malformed);});
  Ref::State invalid=before;invalid.velocity[0]=1.;reference.restore(invalid);
  rejects([&]{reference.step_target(origin,{},bounds);});check(reference.recovery_count()==0,"Invalid dynamic state was silently recovered");
  Ref edge;Vector near_upper=origin;near_upper[0]=.9999;
  edge.reset(near_upper,Vector{.02,0,0,0,0,0});
  const auto edge_before=edge.state();
  rejects([&]{edge.step_target(near_upper,{},bounds);});
  check(edge.position()==edge_before.position && edge.velocity()==edge_before.velocity && edge.recovery_count()==0,
        "An unbrakeable workspace boundary was reset or silently recovered");
}
} // namespace

int main(){try{
  policy_parity();no_lookahead_and_streaming();injected_failure_preserves_history();policy_failure_brakes();
  logged_fixtures();invalid_inputs_stay_fatal();
  std::cout<<"RLT direct manual targets, policy parity, bounded injected-sync recovery, logged fixtures and fatal-input checks passed; robot_connection_created=false\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
