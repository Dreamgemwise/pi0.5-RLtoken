#include "common.hpp"
#include "joint_position_reference.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }

void age_follows_advancing_device_packets() {
  fr3::GripperFeedbackCache cache;
  require(!cache.snapshot_at(1.,.25).fresh,"Empty cache appeared fresh");
  require(cache.update(.08,false,10,100.,1.),"First gripper packet rejected");
  require(cache.snapshot_at(1.1,.25).fresh,"Recent packet not fresh");
  // A stationary width with advancing hardware time is still a fresh sample.
  require(cache.update(.08,false,11,100.1,1.1),"Stationary width packet not accepted");
  require(!cache.update(.08,false,11,101.,2.),"Duplicate device packet accepted");
  require(!cache.snapshot_at(2.,.25).fresh,"Duplicate refreshed feedback age");
  require(!cache.update(.08,false,9,101.,2.),"Backwards device packet accepted");
  require(!cache.snapshot_at(2.,.25).valid,"Backwards clock remained valid");
  require(cache.update(.04,true,12,101.01,2.01),"Recovery packet rejected");
  auto sample=cache.snapshot_at(2.02,.25);
  require(sample.fresh && sample.is_grasped && sample.width==.04,"Measured closing state lost");
  cache.invalidate();require(!cache.snapshot_at(2.03,.25).valid,"Read failure not invalidated");
  require(!cache.update(std::numeric_limits<double>::quiet_NaN(),false,13,101.02,2.02),"NaN width accepted");
}

void stale_sensor_brakes_and_never_resumes_old_plan() {
  fr3::GripperFeedbackGuard guard;
  fr3::GripperFeedbackCache cache;
  require(!guard.update(true,false,cache.snapshot_at(1.,.25)),"Startup without action latched a stop");
  cache.update(.08,false,1,100.,1.);
  require(!guard.update(true,true,cache.snapshot_at(1.1,.25)),"Fresh feedback stopped motion");
  require(guard.update(true,true,cache.snapshot_at(1.251,.25)),"Expired feedback did not stop motion");
  cache.update(.04,true,2,100.3,1.3);
  require(guard.update(true,true,cache.snapshot_at(1.31,.25)),"Recovery resumed an old plan");

  // Exercise the production stop path with the actual OTG module. A stale
  // observation triggers continuous braking, rather than freezing q in place.
  fr3::JointPositionReference reference;
  fr3::PositionTarget initial{.1,.2,.3,-2.2,.1,2.2,1.1};
  fr3::JointPositionReference::Limits limits;
  limits.upper_velocity.fill(.6);limits.lower_velocity.fill(-.6);
  limits.max_acceleration.fill(2.);limits.max_jerk.fill(200.);
  limits.lower_position=fr3::kJointLimitsLow;limits.upper_position=fr3::kJointLimitsHigh;
  auto velocity=initial;velocity.fill(.1);
  reference.reset(initial,velocity);
  for(int tick=0;tick<1500;++tick) reference.brake(limits);
  for(double value:reference.velocity()) require(std::abs(value)<1e-9,"Feedback-stop brake failed to settle");
}

fr3::RobotStateMsg feedback_state() {
  fr3::RobotStateMsg state;
  state.capture_ts=100.02;state.has_execution_status=true;state.has_action_space=true;
  state.action_space=fr3::ActionSpace::kJointPosition;state.has_gripper_feedback=true;
  state.gripper_width=.04F;
  auto& g=state.gripper_feedback;
  g.available=true;g.valid=true;g.fresh=true;g.width=.04;g.state_ts=100.;g.age_sec=.02;
  g.device_time_ms=123456789;g.is_grasped=true;g.command_pending=true;g.close_latched=true;
  return state;
}

void protocol_preserves_gripper_clock() {
  const auto state=feedback_state();const auto bytes=fr3::pack_robot_state(state);
  const auto handle=msgpack::unpack(bytes.data(),bytes.size());
  const auto& status=fr3::require_key(handle.get(),"execution_status");
  require(status.via.map.size==10,"Optional gripper status map size is incorrect");
  const auto& g=fr3::require_key(status,"gripper_feedback");
  require(g.via.map.size==11,"Gripper feedback map size incorrect");
  require(fr3::require_key(g,"device_time_ms").as<std::uint64_t>()==123456789,"Device timestamp changed");
  require(fr3::require_key(g,"state_ts").as<double>()==100.,"Gripper receipt clock changed");
}
}

int main(int argc,char**argv) {
  try {
    age_follows_advancing_device_packets();stale_sensor_brakes_and_never_resumes_old_plan();
    protocol_preserves_gripper_clock();
    if(argc==2) {
      const auto bytes=fr3::pack_robot_state(feedback_state());
      std::ofstream out(argv[1],std::ios::binary);out.write(bytes.data(),bytes.size());
      require(static_cast<bool>(out),"Cannot export cross-language gripper fixture");
    }
    std::cout << "Gripper feedback clock, guard, braking and protocol checks passed\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
