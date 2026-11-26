// Independent acceptance checks for the RLT-only reference. No FCI objects.
#define FR3_RLT_REFERENCE_TESTING
#include "cartesian_rlt_reference.hpp"
#include <iostream>
#include <limits>

namespace {
using Ref=fr3::RltCartesianReference;
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
Ref::Limits limits(){Ref::Limits l;
  for(int i=0;i<6;++i){l.upper_velocity[i]=(i<3?.05:.3)/std::sqrt(3.);l.lower_velocity[i]=-l.upper_velocity[i];
    l.max_acceleration[i]=(i<3?.15:.8)/std::sqrt(3.);l.max_jerk[i]=(i<3?1.:4.)/std::sqrt(3.);
    l.lower_position[i]=i<3?-3.:-fr3::CartesianChart::kMaxAngle/std::sqrt(3.);
    l.upper_position[i]=-l.lower_position[i];}
  return l;
}
void bounded(const Ref::State& before,const Ref::State& after,const Ref::Limits& l){
  for(int j=0;j<6;++j){
    const double discrete_v=(after.position[j]-before.position[j])/Ref::kDt;
    const double discrete_a=(discrete_v-before.discrete_velocity[j])/Ref::kDt;
    const double discrete_j=(discrete_a-before.discrete_acceleration[j])/Ref::kDt;
    require(std::abs(after.velocity[j])<=l.upper_velocity[j]+2e-5,"continuous speed bound");
    require(std::abs(after.acceleration[j])<=l.max_acceleration[j]+2e-5,"continuous acceleration bound");
    require(std::abs(discrete_v)<=l.upper_velocity[j]+2e-5,"actual command speed bound");
    require(std::abs(discrete_a)<=l.max_acceleration[j]+2e-5,"actual command acceleration bound");
    require(std::abs(discrete_j)<=l.max_jerk[j]+2e-5,"actual command jerk bound");
  }
}
void same_state(const Ref::State& a,const Ref::State& b){
  require(a.position==b.position && a.velocity==b.velocity && a.acceleration==b.acceleration &&
          a.discrete_velocity==b.discrete_velocity && a.discrete_acceleration==b.discrete_acceleration,
          "State history was reset or altered outside a bounded integration");
}

void recorded_1318_goal_stream(){
  // Exact goal values and issue intervals from 2026-11-20 13:18:03.721...
  // 13:18:04.534. This replays target geometry/timing from a stationary anchor;
  // it is not claimed to reproduce the original robot's full moving state or -111.
  const std::array<float,8> first{.52335943261119044F,.17702906051801467F,.23371605483359625F,
    .90073524480511102F,-.43255628274203911F,-.039191813571394514F,.005923071437280044F,1.F};
  auto second=first;second[1]=.17936068616841869F;
  const std::array<double,12> issue_times{0.,.079435348510742188,.15832972526550293,.23977184295654297,
    .3110356330871582,.38973736763000488,.46184301376342773,.53273606300354004,.6132354736328125,
    .67301630973815918,.74650955200195312,.81298971176147461};
  auto tool=Eigen::Matrix4d::Identity().eval();tool(2,3)=.1034;
  tool.block<3,3>(0,0)=Eigen::AngleAxisd(-M_PI/4,Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const auto ft=fr3::cartesian_array(tool);
  const auto ee_first=fr3::flange_to_ee(fr3::cartesian_pose_from_row(first),ft);
  fr3::CartesianChart chart;chart.reset(ee_first);
  const auto a=chart.encode(ee_first),b=chart.encode(fr3::flange_to_ee(fr3::cartesian_pose_from_row(second),ft));
  Ref ref;ref.reset(a);const auto l=limits();std::size_t adopted=0;
  auto target=a;
  for(int tick=0;tick<3000;++tick){
    const double time=tick*.001;
    while(adopted<issue_times.size() && issue_times[adopted]<=time){target=adopted<5?a:b;++adopted;}
    const auto before=ref.state();ref.step_target(target,{},l);bounded(before,ref.state(),l);
    require(!ref.recovering(),"Recorded target stream unexpectedly required recovery");
  }
  require(adopted==12,"Recorded goals were omitted");
  for(int j=0;j<6;++j)require(std::abs(ref.position()[j]-b[j])<1e-8,"Recorded endpoint did not converge");
}

void moving_reversal_neutral_and_fault(){
  Ref ref;fr3::CartesianVector anchor{.5,.18,.15,.04,-.02,.01};ref.reset(anchor);
  const auto l=limits();fr3::CartesianVector target=anchor;
  // Piecewise 15 Hz absolute targets: move, neutral hold, reverse, hold.
  for(int tick=0;tick<12000;++tick){
    if(tick%67==0){const double t=tick*.001;
      const double distance=t<2?.006*t:t<4?.012:t<6?.012-.006*(t-4):0.;
      target=anchor;target[0]+=distance;target[1]-=.4*distance;target[2]+=.2*distance;
      target[5]+=2*distance;}
    const auto before=ref.state();ref.step_target(target,{},l);bounded(before,ref.state(),l);
  }
  for(int j=0;j<6;++j)require(std::abs(ref.position()[j]-anchor[j])<1e-7,"Neutral/reversal did not converge");
  target=anchor;target[1]+=.005;
  for(int tick=0;tick<150;++tick)ref.step_target(target,{},l);
  const auto before=ref.state();Ref expected;expected.restore(before);expected.brake(l);
  ref.inject_sync_failure_once_for_test();ref.step_target(target,{},l);
  require(ref.recovering() && ref.recovery_count()==1 && ref.last_error_code()==-111,"Typed synchronization fault did not recover");
  same_state(ref.state(),expected.state());bounded(before,ref.state(),l);
  // Server recovery-hold must brake rather than reapply the stale target.
  for(int tick=0;tick<3000;++tick){const auto prior=ref.state();ref.brake(l);bounded(prior,ref.state(),l);}
  for(double value:ref.velocity())require(std::abs(value)<1e-9,"Recovery hold did not stop velocity");
  for(double value:ref.acceleration())require(std::abs(value)<1e-9,"Recovery hold did not stop acceleration");
  const auto held=ref.state();target=held.position;target[0]-=.002;
  for(int tick=0;tick<3000;++tick){const auto prior=ref.state();ref.step_target(target,{},l);bounded(prior,ref.state(),l);}
  require(ref.position()[0]<held.position[0]-.0019,"Explicit fresh goal did not resume");
  const auto recovery_count=ref.recovery_count();target[0]=std::numeric_limits<double>::quiet_NaN();
  bool rejected=false;try{ref.step_target(target,{},l);}catch(const std::exception&){rejected=true;}
  require(rejected && ref.recovery_count()==recovery_count,"Invalid goal was incorrectly accepted as solver recovery");
}
}
int main(){try{
  recorded_1318_goal_stream();moving_reversal_neutral_and_fault();
  std::cout<<"RLT recorded 12-goal timing, moving/reversal/neutral, bounded fault brake/hold/resume passed; robot_connections=0\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
