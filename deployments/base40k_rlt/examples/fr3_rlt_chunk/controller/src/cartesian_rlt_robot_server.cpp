#include "rlt_control.hpp"
#include "cartesian_rlt_reference.hpp"
#include "gripper_command_queue.hpp"
#include "rlt_reset.hpp"
#include <atomic>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <franka/control_types.h>
#include <franka/exception.h>
#include <franka/gripper.h>
#include <franka/lowpass_filter.h>
#include <franka/robot.h>
#include <franka/robot_state.h>
#include <zmq.hpp>

namespace {
std::atomic<bool> stopping{false};
void signal_handler(int){stopping.store(true);}
struct Args {
  std::string robot_ip,bind="0.0.0.0",diagnostic;
  double tv=.05,ta=.15,tj=1.,rv=.3,ra=.8,rj=4.,lookahead=.08,gripper_timeout=.25;
  int state_port=5575, action_port=5576;
  bool no_gripper=false,check_config=false;
};
Args parse(int argc,char** argv) {
  Args a;
  for(int i=1;i<argc;++i){const std::string k=argv[i];const auto value=[&](){
    if(i+1>=argc)throw std::invalid_argument("Missing value: "+k);return std::string(argv[++i]);};
    if(k=="--robot-ip")a.robot_ip=value();else if(k=="--bind")a.bind=value();
    else if(k=="--state-port")a.state_port=std::stoi(value());
    else if(k=="--action-port")a.action_port=std::stoi(value());
    else if(k=="--diagnostic-log")a.diagnostic=value();
    else if(k=="--max-translation-velocity")a.tv=std::stod(value());
    else if(k=="--max-translation-acceleration")a.ta=std::stod(value());
    else if(k=="--max-translation-jerk")a.tj=std::stod(value());
    else if(k=="--max-rotation-velocity")a.rv=std::stod(value());
    else if(k=="--max-rotation-acceleration")a.ra=std::stod(value());
    else if(k=="--max-rotation-jerk")a.rj=std::stod(value());
    else if(k=="--lookahead-sec")a.lookahead=std::stod(value());
    else if(k=="--gripper-state-timeout")a.gripper_timeout=std::stod(value());
    else if(k=="--no-gripper")a.no_gripper=true;
    else if(k=="--check-config")a.check_config=true;
    else if(k=="--help" || k=="-h"){
      std::cout<<"Usage: cartesian_rlt_robot_server --robot-ip IP [--bind HOST] [--state-port 5575] [--action-port 5576] [--no-gripper]\n"
        "  [--max-translation-velocity 0.05] [--max-translation-acceleration 0.15] [--max-translation-jerk 1]\n"
        "  [--max-rotation-velocity 0.3] [--max-rotation-acceleration 0.8] [--max-rotation-jerk 4]\n"
        "  [--lookahead-sec 0.08] [--gripper-state-timeout 0.25] [--diagnostic-log control.csv]\n"
        "  [--check-config] Native CartesianPose + CartesianImpedance, no local IK/joint targets.\n";
      std::exit(0);
    }else throw std::invalid_argument("Unknown option: "+k);
  }
  if(a.state_port!=5575 || a.action_port!=5576)throw std::invalid_argument("Base40k RL ports must be 5575/5576");
  if(a.robot_ip.empty())throw std::invalid_argument("--robot-ip required");
  for(double x:{a.tv,a.ta,a.tj,a.rv,a.ra,a.rj,a.gripper_timeout})
    if(!std::isfinite(x) || x<=0)throw std::invalid_argument("Cartesian limits/timeouts must be finite and positive");
  if(a.tv>.2 || a.ta>1. || a.tj>10. || a.rv>1. || a.ra>3. || a.rj>20. || a.gripper_timeout>1. ||
     !std::isfinite(a.lookahead) || a.lookahead<0 || a.lookahead>.5)
    throw std::invalid_argument("Cartesian configuration exceeds validated software limit ranges");
  return a;
}

// Fixed-size SPSC mailbox: servo operations never allocate, acquire a mutex,
// format a message, or access the filesystem.
template<class T,std::size_t N> class Ring {
 public:
  bool push(const T& v) {const auto w=write_.load(std::memory_order_relaxed),n=(w+1)%(N+1);
    if(n==read_.load(std::memory_order_acquire))return false;
    data_[w]=v;write_.store(n,std::memory_order_release);return true;}
  bool pop(T& v){const auto r=read_.load(std::memory_order_relaxed);
    if(r==write_.load(std::memory_order_acquire))return false;
    v=data_[r];read_.store((r+1)%(N+1),std::memory_order_release);return true;}
 private:
  std::array<T,N+1>data_{};alignas(64)std::atomic<std::size_t>read_{0},write_{0};
};
using Pose=fr3::CartesianPoseArray;
struct Command {
  fr3::RltEnvelope envelope{};
  std::array<fr3::CartesianVector,fr3::kCartesianMaxRows> targets{};
  std::array<float,fr3::kCartesianMaxRows>grip{};
  std::size_t rows=0;
  double capture=0,start=0,accepted=0,dt=1./15;
  std::uint64_t seq=0,id=0;bool stop=false;
};
enum class ChunkCompletion : std::uint8_t { Idle,Running,HorizonConsumed,Interrupted };
const char* chunk_completion_name(ChunkCompletion c) noexcept {
  switch(c){case ChunkCompletion::Idle:return "idle";case ChunkCompletion::Running:return "running";
    case ChunkCompletion::HorizonConsumed:return "horizon_consumed";case ChunkCompletion::Interrupted:return "interrupted";}
  return "interrupted";
}
// Adoption resets only the plan clock, never the continuous OTG q/v/a.
// capture remains the original observation time for freshness and replay.
std::size_t adopt_policy_chunk(Command& incoming,fr3::CartesianCurve& curve,
    const fr3::CartesianVector& reference,double wall){
  incoming.start=wall;
  return fr3::build_cartesian_suffix(curve,incoming.targets,incoming.rows,incoming.dt,0.,reference);
}
bool policy_slot_available(const Command& active,std::size_t completed_rows) noexcept {
  return !active.seq || active.envelope.kind!=fr3::RltKind::Policy || completed_rows>=active.rows;
}
struct Sample {
  double stamp=0,period=0,robot_time=0,age=0,adoption=0,success=0,planning_us=0;
  std::uint64_t seq=0,id=0,tick=0;std::size_t row=0,first_row=0,total_rows=0;
  bool error=false,active=false,braking=false;
  Pose measured{},sdk_command{},generated{},flange_ee{};
  std::array<double,7>q{},dq{},qd{},tau{};
  std::array<double,6>wrench{},reference{},velocity{},acceleration{};
  fr3::GripperFeedback gripper{};
  fr3::RltControl control;Pose target_ee{};float target_gripper=0;
  double phase=0,adoption_elapsed=0,target_stamp=0;
  fr3::RltGripperIntent gripper_intent=fr3::RltGripperIntent::Hold;
  fr3::ResetStatus reset;
  fr3::InsertLiftReadiness reset_lift;
  ChunkCompletion chunk_completion=ChunkCompletion::Idle;double completion_stamp=0.;
};
struct RltGripIntent {std::uint64_t seq=0,id=0,epoch=0;std::size_t row=0;float command=0;bool manual=false;};
struct GripPacket {fr3::GripperFeedback feedback;double advancing_receipt=0.;};

// Run only in the non-realtime command worker. Joining a previous worker or
// writing a log may block after an intent was dequeued; authorize *again* after
// those operations and immediately before committing the actual API dispatch.
// A rejected dispatch leaves commanded-state history untouched. An API call
// which has passed this point is in flight and cannot be retroactively erased.
template<class Authorized,class Commit,class Invoke>
bool rlt_dispatch_gripper(std::atomic<bool>& pending,Authorized authorized,Commit commit,Invoke invoke){
  struct ClearPending {std::atomic<bool>& pending;~ClearPending(){pending.store(false);}} clear{pending};
  if(!authorized())return false;
  commit();
  invoke();
  return true;
}

class Logs {
 public:
  explicit Logs(const std::string& path) {
    if(path.empty())return;
    state_.open(path);events_.open(path+".events.jsonl");actions_.open(path+".actions.csv");path_=path;
    if(!state_ || !events_ || !actions_)throw std::runtime_error("Cannot open native Cartesian diagnostics");
    state_<<std::setprecision(17)<<"capture_ts_unix,control_tick,period_sec,robot_time_sec,action_seq,action_id,action_age_sec,adoption_ts_unix,first_row,row,total_rows,trajectory_active,braking,current_errors,command_success_rate,planning_us";
    for(const auto name:{"measured_O_T_EE","sdk_command_O_T_EE_c","generated_O_T_EE","F_T_EE"})
      for(int i=0;i<16;++i)state_<<','<<name<<'_'<<i;
    for(const auto name:{"q","dq","q_d","tau_ext"})for(int i=0;i<7;++i)state_<<','<<name<<'_'<<i;
    for(const auto name:{"wrench","reference_chart","reference_chart_velocity","reference_chart_acceleration"})
      for(int i=0;i<6;++i)state_<<','<<name<<'_'<<i;
    state_<<",gripper_width,gripper_age_sec,gripper_fresh,gripper_close_latched,gripper_fault_latched,rlt_session_id,rlt_epoch,rlt_owner,rlt_last_command_id,rlt_lease_fresh,rlt_stop_latched,planner_recovery_count,planner_last_error_code,planner_recovery_hold,reset_state,reset_command_id,reset_error,reset_lift_finite,reset_lift_ready,reset_lift_net_z_m,reset_lift_lateral_drift_m,reset_lift_actual_goal_error_m,reset_lift_sdk_goal_error_m,reset_lift_reference_goal_error_m,chunk_completion,chunk_completion_ts_unix\n";
    actions_<<std::setprecision(17)<<"action_seq,action_id,capture_ts_unix,accepted_ts_unix,total_rows,row,x,y,z,qx,qy,qz,qw,gripper\n";
  }
  void event(const std::string& kind,const std::string& message) {
    std::lock_guard<std::mutex>lock(mutex_);
    auto clean=message;for(char& c:clean)if(static_cast<unsigned char>(c)<32)c=' ';
    if(events_)events_<<std::setprecision(17)<<"{\"timestamp\":"<<fr3::wall_time_seconds()<<",\"event\":"
      <<std::quoted(kind)<<",\"message\":"<<std::quoted(clean)<<"}\n"<<std::flush;
  }
  void action(const fr3::CartesianChunk& c) {
    std::lock_guard<std::mutex>lock(mutex_);if(!actions_)return;
    for(std::size_t j=0;j<c.rows;++j){actions_<<c.seq<<','<<c.action_id<<','<<c.capture_ts<<','<<c.accepted_ts<<','<<c.rows<<','<<j;
      for(float x:c.actions[j])actions_<<','<<x;actions_<<'\n';}actions_.flush();
  }
  void sample(const Sample& s){if(!state_)return;
    state_<<s.stamp<<','<<s.tick<<','<<s.period<<','<<s.robot_time<<','<<s.seq<<','<<s.id<<','<<s.age<<','<<s.adoption
      <<','<<s.first_row<<','<<s.row<<','<<s.total_rows<<','<<s.active<<','<<s.braking<<','<<s.error<<','<<s.success<<','<<s.planning_us;
    for(const auto& a:{s.measured,s.sdk_command,s.generated,s.flange_ee})for(double x:a)state_<<','<<x;
    for(const auto& a:{s.q,s.dq,s.qd,s.tau})for(double x:a)state_<<','<<x;
    for(const auto& a:{s.wrench,s.reference,s.velocity,s.acceleration})for(double x:a)state_<<','<<x;
    state_<<','<<s.gripper.width<<','<<s.gripper.age_sec<<','<<s.gripper.fresh<<','<<s.gripper.close_latched<<','<<s.gripper.fault_latched<<','<<s.control.session()<<','<<s.control.epoch()<<','<<fr3::rlt_owner_name(s.control.owner())<<','<<s.control.last_id()<<','<<s.control.fresh()<<','<<s.control.stopped()
      <<','<<s.control.planner_recovery_count()<<','<<s.control.planner_last_error_code()<<','<<s.control.planner_recovery_hold()
      <<','<<fr3::reset_state_name(s.reset.state)<<','<<s.reset.command_id<<','<<fr3::reset_error_name(s.reset.error)
      <<','<<s.reset_lift.finite<<','<<s.reset_lift.ready<<','<<s.reset_lift.actual_net_lift_m
      <<','<<s.reset_lift.actual_lateral_drift_m<<','<<s.reset_lift.actual_goal_error_m
      <<','<<s.reset_lift.sdk_goal_error_m<<','<<s.reset_lift.reference_goal_error_m
      <<','<<chunk_completion_name(s.chunk_completion)<<','<<s.completion_stamp<<'\n';
  }
  void native(const franka::ControlException& e){if(!path_.empty()){std::ofstream f(path_+".native.csv");f<<franka::logToCSV(e.log);}}
 private:std::string path_;std::ofstream state_,events_,actions_;std::mutex mutex_;
};

std::string pack_state(const Sample& s){
  msgpack::sbuffer buffer;msgpack::packer<msgpack::sbuffer>p(buffer);
  p.pack_map(6);
  p.pack("eef_pos");std::array<float,3>xyz{};for(int i=0;i<3;++i)xyz[i]=s.measured[12+i];fr3::pack_bin(p,xyz.data(),3);
  p.pack("eef_quat_xyzw");const auto q=fr3::rotation_to_quat_xyzw(s.measured);fr3::pack_bin(p,q.data(),4);
  p.pack("gripper_width");p.pack(static_cast<float>(s.gripper.width));
  p.pack("joint_position");std::array<float,7>joints{};for(int i=0;i<7;++i)joints[i]=s.q[i];fr3::pack_bin(p,joints.data(),7);
  p.pack("capture_ts");p.pack(s.stamp);p.pack("execution_status");p.pack_map(21);
  p.pack("action_id");p.pack(s.id);p.pack("action_seq");p.pack(s.seq);
  p.pack("first_row");p.pack(s.first_row);
  p.pack("completed_rows");p.pack(s.row);p.pack("total_rows");p.pack(s.total_rows);
  p.pack("controller_supported_horizons");p.pack(fr3::kCartesianSupportedHorizons);
  p.pack("trajectory_active");p.pack(s.active);p.pack("control_error");p.pack(s.error);
  p.pack("commanded_joint_position");p.pack(s.qd);p.pack("joint_velocity");p.pack(s.dq);
  p.pack("action_space");p.pack("absolute_cartesian_pose");
  p.pack("cartesian_reference_backend");p.pack("cartesian_otg");
  p.pack("cartesian_queue_mode");p.pack("direct_suffix");p.pack("controller_mode");p.pack("cartesian");
  p.pack("pose_kind");p.pack("nominal_model_base_to_flange_fk");
  p.pack("calibration_correction_applied");p.pack(false);
  p.pack("cartesian_braking");p.pack(s.braking);
  p.pack("F_T_EE");p.pack(s.flange_ee);p.pack("cartesian_adoption_age_sec");p.pack(s.age);
  p.pack("gripper_feedback");p.pack_map(11);const auto& g=s.gripper;
  p.pack("version");p.pack("gripper_feedback_v1");p.pack("available");p.pack(g.available);
  p.pack("valid");p.pack(g.valid);p.pack("fresh");p.pack(g.fresh);p.pack("state_ts");p.pack(g.state_ts);
  p.pack("age_sec");p.pack(g.age_sec);p.pack("device_time_ms");p.pack(g.device_time_ms);
  p.pack("is_grasped");p.pack(g.is_grasped);p.pack("command_pending");p.pack(g.command_pending);
  p.pack("close_latched");p.pack(g.close_latched);p.pack("fault_latched");p.pack(g.fault_latched);
  p.pack("rlt_control");p.pack_map(31);
  p.pack("version");p.pack("fr3_base40k_chunk_rlt_v2");p.pack("session_id");p.pack(s.control.session());
  p.pack("epoch");p.pack(s.control.epoch());p.pack("owner");p.pack(fr3::rlt_owner_name(s.control.owner()));
  p.pack("last_command_id");p.pack(s.control.last_id());p.pack("lease_fresh");p.pack(s.control.fresh());
  p.pack("stop_latched");p.pack(s.control.stopped());p.pack("rejected_count");p.pack(s.control.rejected_count());
  p.pack("last_rejected_command_id");p.pack(s.control.last_rejected_id());
  p.pack("reference_pose_ee");p.pack(s.generated);p.pack("reference_chart");p.pack(s.reference);
  p.pack("reference_chart_velocity");p.pack(s.velocity);p.pack("reference_chart_acceleration");p.pack(s.acceleration);
  const auto f=fr3::cartesian_array(fr3::cartesian_matrix(s.target_ee)*fr3::cartesian_matrix(s.flange_ee).inverse());
  std::array<float,8> target{};const auto fq=fr3::rotation_to_quat_xyzw(f);
  for(std::size_t i=0;i<3;++i)target[i]=f[12+i];for(std::size_t i=0;i<4;++i)target[3+i]=fq[i];target[7]=s.target_gripper;
  p.pack("target_pose_flange");p.pack(target);
  p.pack("target_source");p.pack(s.braking?"hold":fr3::rlt_owner_name(s.control.owner()));
  p.pack("phase_sec");p.pack(s.phase);p.pack("adoption_elapsed_sec");p.pack(s.adoption_elapsed);
  p.pack("target_timestamp");p.pack(s.target_stamp);
  p.pack("gripper_intent");p.pack(fr3::rlt_gripper_intent_name(s.gripper_intent));
  p.pack("planner_recovery_count");p.pack(s.control.planner_recovery_count());
  p.pack("planner_last_error_code");p.pack(s.control.planner_last_error_code());
  p.pack("planner_recovery_hold");p.pack(s.control.planner_recovery_hold());
  p.pack("reset_supported");p.pack(true);
  p.pack("reset_state");p.pack(fr3::reset_state_name(s.reset.state));
  p.pack("reset_command_id");p.pack(s.reset.command_id);
  p.pack("reset_error");p.pack(fr3::reset_error_name(s.reset.error));
  p.pack("chunk_clock");p.pack("adoption");
  p.pack("chunk_completion");p.pack(chunk_completion_name(s.chunk_completion));
  p.pack("adoption_ts_unix");p.pack(s.adoption);
  p.pack("completion_ts_unix");p.pack(s.completion_stamp);
  p.pack("reset_execution_mode");p.pack(s.reset.state==fr3::ResetState::Returning || s.reset.state==fr3::ResetState::Settling?
    "JointPositions+JointImpedance":"CartesianPose+CartesianImpedance");
  return {buffer.data(),buffer.size()};
}

class Server {
 public:
  explicit Server(const Args& a):a_(a),logs_(a.diagnostic),ctx_(1),pub_(ctx_,zmq::socket_type::pub),
    pull_(ctx_,zmq::socket_type::pull),robot_(a.robot_ip,franka::RealtimeConfig::kEnforce),
    ref_(fr3::RltCartesianReference::Config{a.lookahead}) {
    const auto initial=robot_.readOnce();
    if(initial.robot_mode!=franka::RobotMode::kIdle)
      throw std::runtime_error("Native Cartesian server requires idle robot; stop the previous controller first");
    // Identical collision thresholds to existing robot_server; no setEE,
    // setK, impedance changes or automatic error recovery.
    const std::array<double,7>torque{20,20,18,18,16,14,12};
    const std::array<double,6>force{20,20,20,25,25,25};
    robot_.setCollisionBehavior(torque,torque,force,force);
    pub_.bind("tcp://"+a.bind+":"+std::to_string(a.state_port));pull_.bind("tcp://"+a.bind+":"+std::to_string(a.action_port));pull_.set(zmq::sockopt::rcvtimeo,50);
    if(!a.no_gripper)gripper_=std::make_unique<franka::Gripper>(a.robot_ip);
    for(int i=0;i<6;++i){const double v=(i<3?a.tv:a.rv)/std::sqrt(3.),
      acc=(i<3?a.ta:a.ra)/std::sqrt(3.),jerk=(i<3?a.tj:a.rj)/std::sqrt(3.);
      limits_.upper_velocity[i]=v;limits_.lower_velocity[i]=-v;limits_.max_acceleration[i]=acc;
      limits_.max_jerk[i]=jerk;
      // The complete axis-aligned box is inside the SO(3) chart sphere.
      limits_.upper_position[i]=i<3?3.:fr3::CartesianChart::kMaxAngle/std::sqrt(3.);
      limits_.lower_position[i]=-limits_.upper_position[i];}
    logs_.event("native_cartesian_ready","CartesianPose + CartesianImpedance; SDK rate limiter/filter enabled; no local IK; calibration_correction_applied=false");
    std::cout<<"Native CartesianPose + CartesianImpedance; action_space=absolute_cartesian_pose; "
      "queue=ten_row_adoption_clock; RTC/EMA off; no local IK/joint targets\n"
      "Frame: nominal base->flange targets right-multiplied by fixed hardware F_T_EE; calibration_correction_applied=false\n"
      "SDK Cartesian rate limiting and default low-pass enabled; retained Desk EE/K/impedance settings\n";
    std::cout<<"RLT teleop: direct target, independent constrained axes; synchronization failure -> bounded brake/HOLD, explicit resume required\n";
  }
  int run(){
    auto publisher=worker([&]{publish_loop();});auto receiver=worker([&]{receive_loop();});
    std::thread grip_reader,grip_dispatch;
    if(gripper_){grip_reader=worker([&]{gripper_state_loop();});grip_dispatch=worker([&]{gripper_dispatch_loop();});}
    int result=0;
    try{
      while(!stopping.load()){
      reset_to_joint_=false;
      robot_.control([&](const franka::RobotState& state,franka::Duration period)->franka::CartesianPose{
        if(!initialized_.load(std::memory_order_relaxed) || cartesian_reinitialize_){
          if(initialized_.load(std::memory_order_relaxed)){
            for(std::size_t i=0;i<16;++i)if(std::abs(state.F_T_EE[i]-flange_ee_[i])>1e-10)
              throw std::runtime_error("Hardware F_T_EE changed during insert reset");
          }else{flange_ee_=state.F_T_EE;fr3::validate_cartesian_transform(flange_ee_);}
          for(double v:state.O_dP_EE_c)if(std::abs(v)>1e-5)throw std::runtime_error("Native Cartesian control must start stationary");
          for(double acc:state.O_ddP_EE_c)if(std::abs(acc)>1e-3)throw std::runtime_error("Native Cartesian control must start at zero acceleration");
          for(double v:state.dq)if(std::abs(v)>.01)throw std::runtime_error("Measured arm must be stationary before Cartesian start");
          const auto measured=fr3::cartesian_matrix(state.O_T_EE),commanded=fr3::cartesian_matrix(state.O_T_EE_c);
          if((measured.block<3,1>(0,3)-commanded.block<3,1>(0,3)).norm()>.002 ||
             Eigen::AngleAxisd(measured.block<3,3>(0,0).transpose()*commanded.block<3,3>(0,0)).angle()>.01)
            throw std::runtime_error("Measured/commanded EE start differs by more than 2mm / 0.01rad");
          // No mutex or wait in the servo: fence receiver encoding, then keep
          // the exact SDK hold command for another tick if an older encoding
          // is already in flight. The receiver rechecks both gates after
          // publishing its active flag, so no new reader can race chart reset.
          chart_resetting_.store(true);
          if(receiver_encoding_.load()){
            generated_=state.O_T_EE_c;snapshot(state,period,0.);
            return franka::CartesianPose(generated_);
          }
          chart_.reset(state.O_T_EE_c);ref_.reset(chart_.encode(state.O_T_EE_c));generated_=fr3::native_initial_pose(state.O_T_EE_c);
          chart_resetting_.store(false);
          initialized_.store(true,std::memory_order_release);
          cartesian_reinitialize_=false;
          if(reset_finalize_pending_){
            reset_.stage(reset_final_state_,fr3::steady_time_seconds());reset_.cancel=false;
            reset_finalize_pending_=false;reset_busy_.store(false,std::memory_order_release);
          }
          snapshot(state,period,0.); // First command is exactly O_T_EE_c, including nonidentity tool.
          return franka::CartesianPose(generated_);
        }
        const double dt=period.toSec();if(dt<0 || dt>.0015)throw std::runtime_error("Cartesian OTG control period exceeded 1ms");
        for(std::size_t i=0;i<16;++i)if(std::abs(state.F_T_EE[i]-flange_ee_[i])>1e-10)
          throw std::runtime_error("Hardware F_T_EE changed during native Cartesian control");
        GripPacket gp;while(grip_updates_.pop(gp)){grip_=gp.feedback;grip_receipt_=gp.advancing_receipt;}
        if(gripper_){grip_.age_sec=grip_receipt_>0?fr3::steady_time_seconds()-grip_receipt_:-1;
          grip_.fresh=grip_.valid && grip_.age_sec>=0 && grip_.age_sec<=a_.gripper_timeout;}
        grip_.available=static_cast<bool>(gripper_);grip_.close_latched=close_latched_.load();grip_.command_pending=grip_pending_.load();
        if(guard_.update(static_cast<bool>(gripper_),active_.seq!=0,grip_)){braking_=true;cancel_gripper_through(active_.seq);}
        grip_.fault_latched=guard_.fault_latched();
        const double wall=fr3::wall_time_seconds(),steady=fr3::steady_time_seconds();
        if(control_.expire(steady)) {braking_=true;cancel_gripper_through(active_.seq);
          reset_.request_cancel(fr3::ResetError::LeaseExpired);}
        // Stops have a separate bounded queue. A heartbeat backlog cannot
        // discard them, and the servo still validates session/epoch/owner.
        Command urgent;
        for(std::size_t count=0;count<2 && stop_commands_.pop(urgent);++count){
          if(control_.apply(urgent.envelope,wall,steady)){
            stop_requested_.store(true);braking_=true;cancel_gripper_through(urgent.seq);
            reset_.request_cancel(fr3::ResetError::Cancelled);}}
        Command incoming;
        for(std::size_t processed=0;processed<8 && commands_.pop(incoming);++processed){
          const auto& e=incoming.envelope;
          if(reset_.active() && (e.kind==fr3::RltKind::Policy || e.kind==fr3::RltKind::Teleop ||
              e.kind==fr3::RltKind::Reset || (e.kind==fr3::RltKind::Handoff && e.owner!=fr3::RltOwner::Hold))){
            control_.rejected(e.id);continue;}
          if((e.kind==fr3::RltKind::Policy || e.kind==fr3::RltKind::Teleop) &&
             (guard_.fault_latched() || (gripper_ && !grip_.fresh))){control_.rejected(e.id);continue;}
          // Validate dynamic teleop reach before acknowledging ownership command.
          if(e.kind==fr3::RltKind::Teleop){
            double distance=0;for(int j=0;j<3;++j)distance+=std::pow(incoming.targets[0][j]-ref_.position()[j],2);
            const auto current=fr3::cartesian_matrix(generated_),goal=fr3::cartesian_matrix(chart_.decode(incoming.targets[0]));
            if(distance>.02*.02 || Eigen::AngleAxisd(current.block<3,3>(0,0).transpose()*goal.block<3,3>(0,0)).angle()>.1){
              control_.rejected(e.id);continue;}
          }
          if(e.kind==fr3::RltKind::Policy &&
              (wall-incoming.capture<-.1 || wall-incoming.capture>.5 || !policy_slot_available(active_,row_))){
            // A new proposal may not truncate an unconsumed ten-row chunk.
            control_.rejected(e.id);continue;}
          if(!control_.apply(e,wall,steady))continue;
          if(e.kind==fr3::RltKind::Stop){stop_requested_.store(true);braking_=true;cancel_gripper_through(incoming.seq);}
          else if(e.kind==fr3::RltKind::Handoff){
            if(chunk_completion_==ChunkCompletion::Running){chunk_completion_=ChunkCompletion::Interrupted;completion_stamp_=wall;}
            braking_=true;cancel_gripper_through(incoming.seq);active_=Command{};row_=first_row_=0;
            reset_.request_cancel(fr3::ResetError::Cancelled);}
          else if(e.kind==fr3::RltKind::Reset){
            reset_.begin(e.id,control_.epoch(),steady);reset_busy_.store(true,std::memory_order_release);
            braking_=true;active_=Command{};curve_=fr3::CartesianCurve{};row_=first_row_=0;
            cancel_gripper_through(incoming.seq);reset_settle_since_=0.;
            reset_open_finished_.store(false);reset_open_success_.store(false);
            reset_open_id_.store(e.id);reset_open_epoch_.store(control_.epoch());
            reset_lift_readiness_=fr3::InsertLiftReadiness{};
            if(!gripper_)reset_.request_cancel(fr3::ResetError::GripperUnavailable);
          }
          else if(e.kind==fr3::RltKind::Policy && !guard_.fault_latched() && (!gripper_ || grip_.fresh)){
            const auto first=adopt_policy_chunk(incoming,curve_,ref_.position(),wall);
            active_=incoming;first_row_=first;row_=first;last_gripper_row_=incoming.rows;adoption_=wall;braking_=false;
            chunk_completion_=ChunkCompletion::Running;completion_stamp_=0.;
            cancel_gripper_through(incoming.seq-1);
          }else if(e.kind==fr3::RltKind::Teleop && !guard_.fault_latched() && (!gripper_ || grip_.fresh)){
            // A gamepad command is a current absolute endpoint, without a
            // model timestamp or a fabricated short future trajectory. The
            // same continuous constrained state tracks it on every servo tick.
            curve_=fr3::CartesianCurve{};
            active_=incoming;active_.start=wall;row_=first_row_=0;last_gripper_row_=1;adoption_=wall;
            teleop_deadline_=steady+.25;braking_=false;cancel_gripper_through(incoming.seq-1);
          }
        }
        if(reset_.active() && gripper_ && !grip_.fresh)reset_.request_cancel(fr3::ResetError::GripperStale);
        if(guard_.fault_latched()){control_.fault();reset_.request_cancel(fr3::ResetError::ControlFault);}
        publish_ownership();
        if(!control_.fresh() || control_.owner()==fr3::RltOwner::Hold || control_.stopped())braking_=true;
        if(control_.owner()==fr3::RltOwner::Human && steady>teleop_deadline_){braking_=true;cancel_gripper_through(active_.seq);}
        // Stop is a latched out-of-band request as well as a typed command:
        // neither a full mailbox nor a newer normal proposal can swallow it.
        if(stop_requested_.load()){braking_=true;cancel_gripper_through(active_.seq);}
        if(stopping.load()){braking_=true;cancel_gripper_through(active_.seq);reset_.request_cancel(fr3::ResetError::Cancelled);}
        if(stop_requested_.load())reset_.request_cancel(fr3::ResetError::Cancelled);
        const auto begin=std::chrono::steady_clock::now();
        if(dt>0){
          const double phase=std::max(0.,wall-active_.start);
          if(!braking_ && active_.seq && control_.owner()==fr3::RltOwner::Policy){
            row_=fr3::cartesian_completed_rows(active_.rows,active_.dt,phase);
            if(fr3::cartesian_horizon_expired(active_.rows,active_.dt,phase)){
              // Consumed is a time-axis acknowledgement, not a claim that
              // the impedance-controlled actual arm reached the final target.
              chunk_completion_=ChunkCompletion::HorizonConsumed;completion_stamp_=wall;
              braking_=true;cancel_gripper_through(active_.seq);
            }
          }
          if(chunk_completion_==ChunkCompletion::Running && braking_){
            chunk_completion_=ChunkCompletion::Interrupted;completion_stamp_=wall;
          }
          if(reset_.active() && reset_.state==fr3::ResetState::Lifting && !reset_.cancel &&
              control_.fresh() && control_.owner()==fr3::RltOwner::Hold && !control_.stopped()){
            braking_=false;ref_.step(reset_lift_curve_,steady-reset_.stage_started,limits_);
            if(ref_.recovering())reset_.request_cancel(fr3::ResetError::PlannerFailure);
          }else if(braking_ || reset_.active())ref_.brake(limits_);
          else if(active_.seq){
            const bool manual=control_.owner()==fr3::RltOwner::Human;
            const auto target=manual?active_.targets[0]:curve_.sample(phase+a_.lookahead).q;
            sampled_target_=chart_.decode(target);
            target_sample_stamp_=manual?wall:wall+a_.lookahead;
            target_sample_phase_=phase;
            sampled_gripper_=row_<active_.rows?active_.grip[row_]:0.F;
            if(manual)ref_.step_target(target,fr3::CartesianVector{},limits_);
            else ref_.step(curve_,phase,limits_);
            if(ref_.recovering()){
              // The tracker has committed exactly one validated braking step
              // from its unchanged q/v/a. Revoke old packets and pending grip
              // work; remain alive for telemetry and collection in HOLD.
              cancel_gripper_through(active_.seq);
              control_.planner_recovery(steady,ref_.last_error_code());
              publish_ownership();
              chunk_completion_=ChunkCompletion::Interrupted;completion_stamp_=wall;
              braking_=true;active_=Command{};curve_=fr3::CartesianCurve{};
              row_=first_row_=0;
            }
            const bool explicit_gripper=!manual || active_.envelope.gripper_intent!=fr3::RltGripperIntent::Hold;
            if(!braking_ && gripper_ && explicit_gripper && row_<active_.rows && row_!=last_gripper_row_){
              if(!grip_commands_.push({active_.seq,active_.id,control_.epoch(),row_,active_.grip[row_],control_.owner()==fr3::RltOwner::Human}))
                throw std::runtime_error("Cartesian gripper dispatch queue overflow");
              last_gripper_row_=row_;
            }
          }
          generated_=chart_.decode(ref_.position());
        }
        const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
        snapshot(state,period,us);
        franka::CartesianPose command(generated_);
        bool settled=true;for(double v:ref_.velocity())settled &= std::abs(v)<1e-8;
        for(double acc:ref_.acceleration())settled &= std::abs(acc)<1e-7;
        for(double v:state.O_dP_EE_c)settled &= std::abs(v)<1e-5;
        for(double acc:state.O_ddP_EE_c)settled &= std::abs(acc)<1e-3;
        bool measured_settled=settled;for(double v:state.dq)measured_settled &= std::abs(v)<.005;
        advance_cartesian_reset(state,steady,measured_settled);
        return (stopping.load() || reset_to_joint_) && settled ?franka::MotionFinished(command):command;
      },franka::ControllerMode::kCartesianImpedance,true,franka::kDefaultCutoffFrequency);
      if(reset_to_joint_ && !stopping.load()){
        run_joint_reset();cartesian_reinitialize_=true;
      }
      }
    }catch(const franka::ControlException& e){result=1;stopping.store(true);std::cerr<<"Native Cartesian control exception: "<<e.what()<<'\n';
      logs_.event("cartesian_control_exception",e.what());logs_.native(e);
    }catch(const std::exception&e){result=1;stopping.store(true);std::cerr<<"Native Cartesian controller failed: "<<e.what()<<'\n';logs_.event("cartesian_failure",e.what());}
    stopping.store(true);publisher.join();receiver.join();if(grip_dispatch.joinable())grip_dispatch.join();
    if(grip_command_.joinable())grip_command_.join();if(grip_reader.joinable())grip_reader.join();
    logs_.event("server_exit","exit_code="+std::to_string(result)+"; telemetry_dropped="+std::to_string(dropped_.load()));
    return result || failed_.load();
  }
 private:
  void finish_cartesian_reset(double steady){
    reset_open_allowed_.store(false);reset_.stopped(steady);
    reset_busy_.store(false,std::memory_order_release);braking_=true;
  }
  void advance_cartesian_reset(const franka::RobotState& state,double steady,bool settled){
    if(!reset_.active())return;
    if(reset_.cancel){
      reset_open_allowed_.store(false);
      if(settled && !grip_pending_.load() && !reset_open_requested_.load())finish_cartesian_reset(steady);
      return;
    }
    switch(reset_.state){
      case fr3::ResetState::Braking:
        if(!settled){reset_settle_since_=0.;break;}
        if(reset_settle_since_==0.)reset_settle_since_=steady;
        if(steady-reset_settle_since_>=.25){
          reset_.stage(fr3::ResetState::Opening,steady);reset_open_allowed_.store(true);
          reset_open_requested_.store(true);reset_settle_since_=0.;
        }
        break;
      case fr3::ResetState::Opening:
        if(steady-reset_.stage_started>18.){reset_.request_cancel(fr3::ResetError::OpenTimeout);break;}
        if(!reset_open_finished_.load())break;
        if(!reset_open_success_.load()){reset_.request_cancel(fr3::ResetError::OpenFailed);break;}
        if(!grip_.fresh || grip_.width<.075 || grip_.is_grasped || grip_pending_.load())break;
        close_latched_.store(false);grip_closed_.store(false);grip_intent_known_.store(true);
        reset_open_allowed_.store(false);
        reset_lift_curve_=fr3::CartesianCurve{};reset_lift_curve_.count=2;
        reset_lift_curve_.times[0]=0.;reset_lift_curve_.times[1]=8.;
        reset_lift_curve_.positions[0]=ref_.position();reset_lift_curve_.positions[1]=ref_.position();
        reset_lift_curve_.positions[1][2]+=.05;
        if(reset_lift_curve_.positions[1][2]>limits_.upper_position[2]){
          reset_.request_cancel(fr3::ResetError::PlannerFailure);break;}
        for(std::size_t i=0;i<3;++i)reset_lift_actual_start_[i]=state.O_T_EE[12+i];
        reset_lift_readiness_=fr3::InsertLiftReadiness{};reset_lift_settle_since_=-1.;
        reset_.stage(fr3::ResetState::Lifting,steady);break;
      case fr3::ResetState::Lifting:{
        if(steady-reset_.stage_started>20.){reset_.request_cancel(fr3::ResetError::LiftTimeout);break;}
        const auto pose=chart_.decode(reset_lift_curve_.positions[1]);
        std::array<double,3>goal{},reference{},sdk{},actual{};
        for(std::size_t i=0;i<3;++i){goal[i]=pose[12+i];reference[i]=generated_[12+i];
          sdk[i]=state.O_T_EE_c[12+i];actual[i]=state.O_T_EE[12+i];}
        reset_lift_readiness_=fr3::insert_lift_readiness(reset_lift_actual_start_,goal,reference,sdk,actual,settled);
        if(fr3::insert_lift_stable(reset_lift_readiness_.ready,steady-reset_.stage_started,reset_lift_settle_since_)){
          reset_.stage(fr3::ResetState::Returning,steady);reset_to_joint_=true;
        }
        break;}
      default:break;
    }
  }
  // Only used during the separate joint motion generator. Its callback keeps
  // the same session/lease alive and consumes stop/cancel before integration.
  void reset_joint_control(const franka::RobotState& state){
    GripPacket gp;while(grip_updates_.pop(gp)){grip_=gp.feedback;grip_receipt_=gp.advancing_receipt;}
    if(gripper_){grip_.age_sec=grip_receipt_>0?fr3::steady_time_seconds()-grip_receipt_:-1;
      grip_.fresh=grip_.valid && grip_.age_sec>=0 && grip_.age_sec<=a_.gripper_timeout;}
    const double wall=fr3::wall_time_seconds(),steady=fr3::steady_time_seconds();
    if(control_.expire(steady))reset_.request_cancel(fr3::ResetError::LeaseExpired);
    Command urgent;
    for(std::size_t n=0;n<2 && stop_commands_.pop(urgent);++n){
      if(control_.apply(urgent.envelope,wall,steady)){
        stop_requested_.store(true);reset_.request_cancel(fr3::ResetError::Cancelled);}}
    Command incoming;
    for(std::size_t n=0;n<8 && commands_.pop(incoming);++n){
      const auto& e=incoming.envelope;
      if(e.kind!=fr3::RltKind::Heartbeat && e.kind!=fr3::RltKind::Stop &&
          !(e.kind==fr3::RltKind::Handoff && e.owner==fr3::RltOwner::Hold)){
        control_.rejected(e.id);continue;}
      if(!control_.apply(e,wall,steady))continue;
      if(e.kind==fr3::RltKind::Handoff || e.kind==fr3::RltKind::Stop)
        reset_.request_cancel(fr3::ResetError::Cancelled);
      if(e.kind==fr3::RltKind::Stop)stop_requested_.store(true);
    }
    if(stopping.load() || stop_requested_.load())reset_.request_cancel(fr3::ResetError::Cancelled);
    if(state.current_errors){reset_.request_cancel(fr3::ResetError::ControlFault);control_.fault();}
    if(gripper_ && !grip_.fresh)reset_.request_cancel(fr3::ResetError::GripperStale);
    publish_ownership();
  }
  void run_joint_reset(){
    fr3::InsertJointReset motion;bool started=false;double elapsed=0.,settled_since=-1.;
    robot_.control([&](const franka::RobotState& state,franka::Duration period)->franka::JointPositions{
      const double dt=period.toSec();if(dt<0 || dt>.0015)throw std::runtime_error("Reset joint control period exceeded 1ms");
      for(std::size_t i=0;i<16;++i)if(std::abs(state.F_T_EE[i]-flange_ee_[i])>1e-10)
        throw std::runtime_error("Hardware F_T_EE changed during insert joint reset");
      reset_joint_control(state);elapsed+=dt;
      if(!started){
        for(double v:state.dq_d)if(std::abs(v)>1e-4)throw std::runtime_error("Reset joint motion must start at commanded rest");
        for(double v:state.dq)if(std::abs(v)>.005)throw std::runtime_error("Reset joint motion must start at measured rest");
        motion.begin(state.q_d);started=true;
      }
      if(elapsed>35.)reset_.request_cancel(fr3::ResetError::JointTimeout);
      const auto q=motion.step(dt,reset_.cancel);
      // Joint motion is not expressed in the old Cartesian SO(3) chart. Its
      // intermediate rotation can legitimately leave that chart. Publish the
      // SDK pose with the explicit JointPositions reset mode, and initialize
      // a fresh Cartesian chart only when that controller starts again.
      generated_=state.O_T_EE_c;braking_=true;
      bool commanded_stopped=motion.finished();
      for(double v:state.dq_d)commanded_stopped &= std::abs(v)<1e-4;
      for(double v:state.dq)commanded_stopped &= std::abs(v)<.005;
      if(motion.finished() && !reset_.cancel)reset_.state=fr3::ResetState::Settling;
      bool reached=!reset_.cancel && fr3::InsertJointReset::actual_settled(state.q,state.dq);
      if(!commanded_stopped || (!reset_.cancel && !reached))settled_since=-1.;
      else if(settled_since<0.)settled_since=elapsed;
      if(motion.finished() && !reset_.cancel && elapsed>motion.duration()+6.)
        reset_.request_cancel(fr3::ResetError::TrackingTimeout);
      snapshot(state,period,0.);
      franka::JointPositions command(q);
      if(settled_since>=0. && elapsed-settled_since>=(reset_.cancel?.25:.5)){
        reset_final_state_=reset_.cancel?
          (reset_.error==fr3::ResetError::Cancelled || reset_.error==fr3::ResetError::LeaseExpired?
            fr3::ResetState::Cancelled:fr3::ResetState::Failed):fr3::ResetState::Complete;
        reset_finalize_pending_=true;
        return franka::MotionFinished(command);
      }
      return command;
    },franka::ControllerMode::kJointImpedance,true,franka::kDefaultCutoffFrequency);
  }
  // The existing non-realtime gripper dispatcher is the sole owner of its
  // command thread. It joins any unavoidable old in-flight call before open.
  void dispatch_reset_open(){
    const auto id=reset_open_id_.load(),epoch=reset_open_epoch_.load();
    if(grip_command_.joinable())grip_command_.join();
    if(!gripper_ || reset_open_id_.load()!=id || !reset_open_allowed_.load() || !reset_busy_.load() ||
        epoch!=control_epoch_.load() || control_owner_.load()!=fr3::RltOwner::Hold ||
        stop_requested_.load() || stopping.load())return;
    grip_pending_.store(true);
    grip_command_=std::thread([this,id,epoch]{
      bool success=false;
      try{
        logs_.event("reset_gripper_open_pending","command_id="+std::to_string(id));
        // Last authorization is directly adjacent to the hardware call;
        // no blocking logging/join may hide a changed epoch before dispatch.
        if(reset_open_allowed_.load() && reset_busy_.load() && reset_open_id_.load()==id &&
            epoch==control_epoch_.load() && !stop_requested_.load() && !stopping.load()){
          success=gripper_->move(fr3::kGripperMaxWidth,.05);
          logs_.event("reset_gripper_open_finished","command_id="+std::to_string(id)+"; success="+(success?"true":"false"));
        }
      }catch(const std::exception& e){logs_.event("reset_gripper_open_failed",e.what());}
      grip_pending_.store(false);
      if(reset_open_id_.load()==id){reset_open_success_.store(success);reset_open_finished_.store(true);}
    });
  }
  void publish_ownership() noexcept {
    owner_snapshot_version_.fetch_add(1);
    control_session_.store(control_.session());control_epoch_.store(control_.epoch());control_owner_.store(control_.owner());
    owner_snapshot_version_.fetch_add(1);
    human_owner_.store(control_.owner()==fr3::RltOwner::Human && control_.fresh() && !control_.stopped());
  }
  void cancel_gripper_through(std::uint64_t seq) noexcept {
    // Receiver stop and servo expiry/fault can race. Never lower a newer
    // cancellation boundary and accidentally revive a queued gripper row.
    auto current=cancel_through_.load();
    while(current<seq && !cancel_through_.compare_exchange_weak(current,seq)){}
  }
  template<class F>std::thread worker(F f){return std::thread([this,f]{try{f();}catch(const std::exception&e){
    failed_.store(true);stopping.store(true);std::cerr<<"Native Cartesian worker failed: "<<e.what()<<'\n';logs_.event("worker_failed",e.what());}});}
  fr3::GripperFeedback feedback(){auto g=grip_cache_.snapshot(a_.gripper_timeout);g.available=bool(gripper_);
    g.command_pending=grip_pending_.load();g.close_latched=close_latched_.load();g.fault_latched=guard_.fault_latched();return g;}
  void snapshot(const franka::RobotState& state,franka::Duration dt,double us){Sample s;
    s.stamp=fr3::wall_time_seconds();s.tick=++ticks_;s.period=dt.toSec();s.robot_time=state.time.toSec();
    s.seq=active_.seq;s.id=active_.id;s.row=row_;s.first_row=first_row_;s.total_rows=active_.rows;s.adoption=adoption_;
    s.age=active_.seq?s.stamp-active_.capture:0.;s.active=active_.seq && !braking_ && row_<active_.rows;s.braking=braking_;
    s.error=bool(state.current_errors);s.success=state.control_command_success_rate;s.planning_us=us;
    s.measured=state.O_T_EE;s.sdk_command=state.O_T_EE_c;s.generated=generated_;s.flange_ee=flange_ee_;
    s.q=state.q;s.dq=state.dq;s.qd=state.q_d;s.tau=state.tau_ext_hat_filtered;s.wrench=state.O_F_ext_hat_K;
    s.reference=ref_.position();s.velocity=ref_.velocity();s.acceleration=ref_.acceleration();s.gripper=grip_;
    s.reset=reset_;s.reset_lift=reset_lift_readiness_;
    s.chunk_completion=chunk_completion_;s.completion_stamp=completion_stamp_;
    s.control=control_;s.target_ee=generated_;s.target_gripper=grip_closed_.load()?1.F:0.F;s.target_stamp=s.stamp;
    s.phase=active_.seq?std::max(0.,s.stamp-active_.start):0.;s.adoption_elapsed=adoption_>0?std::max(0.,s.stamp-adoption_):0.;
    if(!braking_ && active_.seq){s.target_ee=sampled_target_;s.target_gripper=sampled_gripper_;s.target_stamp=target_sample_stamp_;s.phase=target_sample_phase_;
      s.gripper_intent=control_.owner()==fr3::RltOwner::Human?active_.envelope.gripper_intent:
        (sampled_gripper_>fr3::kGripperCloseThreshold?fr3::RltGripperIntent::Close:fr3::RltGripperIntent::Open);}
    if(!samples_.push(s))dropped_.fetch_add(1);
  }
  void publish_loop(){std::uint64_t last_ack=0,last_rejected=0,last_epoch=0,last_recovery=0;
    while(!stopping.load()){
      const auto begin=std::chrono::steady_clock::now();Sample next,last;bool have=false;
      while(samples_.pop(next)){last=next;have=true;}
      if(have){logs_.sample(last);
        if(last.reset.state!=last_reset_state_ || last.reset.command_id!=last_reset_id_){
          double dqmax=0.;for(double v:last.dq)dqmax=std::max(dqmax,std::abs(v));
          logs_.event("rlt_reset_state",std::string("state=")+fr3::reset_state_name(last.reset.state)+
            "; command_id="+std::to_string(last.reset.command_id)+"; error="+fr3::reset_error_name(last.reset.error)+
            "; lift_net_z_m="+std::to_string(last.reset_lift.actual_net_lift_m)+
            "; lift_lateral_drift_m="+std::to_string(last.reset_lift.actual_lateral_drift_m)+
            "; lift_actual_goal_error_m="+std::to_string(last.reset_lift.actual_goal_error_m)+
            "; lift_sdk_goal_error_m="+std::to_string(last.reset_lift.sdk_goal_error_m)+
            "; lift_reference_goal_error_m="+std::to_string(last.reset_lift.reference_goal_error_m)+
            "; measured_dq_max_rad_s="+std::to_string(dqmax));
          std::cout<<"Insert reset: "<<fr3::reset_state_name(last.reset.state)<<" id="<<last.reset.command_id
            <<" error="<<fr3::reset_error_name(last.reset.error)<<'\n';
          last_reset_state_=last.reset.state;last_reset_id_=last.reset.command_id;
        }
        if(last.control.planner_recovery_count()!=last_recovery){
          logs_.event("rlt_planner_recovery_hold","code="+std::to_string(last.control.planner_last_error_code())+
            "; epoch="+std::to_string(last.control.epoch())+"; count="+std::to_string(last.control.planner_recovery_count())+
            "; bounded_brake=true; explicit_resume_required=true");
          std::cerr<<"RLT planner synchronization recovery: bounded braking/HOLD; release RB before explicit resume\n";
          last_recovery=last.control.planner_recovery_count();}
        if(last.control.last_id()!=last_ack || last.control.epoch()!=last_epoch){
          logs_.event("rlt_servo_ack","command_id="+std::to_string(last.control.last_id())+"; epoch="+std::to_string(last.control.epoch())+
            "; owner="+fr3::rlt_owner_name(last.control.owner())+"; action_id="+std::to_string(last.id));
          last_ack=last.control.last_id();last_epoch=last.control.epoch();}
        if(last.control.rejected_count()!=last_rejected){logs_.event("rlt_servo_rejected","command_id="+
          std::to_string(last.control.last_rejected_id())+"; count="+std::to_string(last.control.rejected_count()));
          last_rejected=last.control.rejected_count();}
        const auto payload=pack_state(last);pub_.send(zmq::buffer(payload),zmq::send_flags::dontwait);}
      std::this_thread::sleep_until(begin+std::chrono::milliseconds(10));
    }
  }
  void receive_loop(){std::uint64_t seq=0;
    while(!stopping.load()){
      zmq::message_t message;if(!pull_.recv(message,zmq::recv_flags::none))continue;
      try{
        auto envelope=fr3::unpack_rlt_envelope(static_cast<const char*>(message.data()),message.size());
        const double now=fr3::wall_time_seconds(),age=now-envelope.sent;
        if(age<-.1 || age>.25)throw std::invalid_argument("Stale/future RLT envelope");
        if(!initialized_.load(std::memory_order_acquire))throw std::invalid_argument("RLT server not initialized");
        Command cmd;cmd.envelope=envelope;cmd.seq=++seq;cmd.id=envelope.id;cmd.accepted=now;
        if(envelope.kind==fr3::RltKind::Stop){
          if(!stop_owner_matches(envelope))throw std::invalid_argument("Stop ownership mismatch");
          // Only the non-realtime receiver waits. A current owner stop is never
          // dropped for queue pressure; stale ownership is checked again below.
          while(!stop_commands_.push(cmd) && !stopping.load()){
            if(!stop_owner_matches(envelope))throw std::invalid_argument("Stop ownership changed while queued");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));}
          logs_.event("rlt_stop_queued","command_id="+std::to_string(cmd.id));continue;
        }
        if(reset_busy_.load(std::memory_order_acquire) &&
            (envelope.kind==fr3::RltKind::Policy || envelope.kind==fr3::RltKind::Teleop))
          throw std::invalid_argument("Reset owns motion; old policy/manual proposal refused");
        struct EncodingGuard {
          std::atomic<bool>& active;bool engaged=false;
          ~EncodingGuard(){if(engaged)active.store(false);}
          void release(){if(engaged){active.store(false);engaged=false;}}
        } encoding{receiver_encoding_};
        if(envelope.kind==fr3::RltKind::Policy || envelope.kind==fr3::RltKind::Teleop){
          receiver_encoding_.store(true);encoding.engaged=true;
          if(reset_busy_.load() || chart_resetting_.load())
            throw std::invalid_argument("Cartesian chart is unavailable during reset");
        }
        if(envelope.kind==fr3::RltKind::Policy){
          auto& c=envelope.chunk;
          if(now-c.capture_ts<-.1 || now-c.capture_ts>.5)
            throw std::invalid_argument("Stale/future policy observation");
          cmd.capture=c.capture_ts;cmd.start=c.start_ts;cmd.dt=c.policy_dt;cmd.rows=c.rows;
          for(std::size_t j=0;j<c.rows;++j){cmd.targets[j]=chart_.encode(fr3::flange_to_ee(fr3::cartesian_pose_from_row(c.actions[j]),flange_ee_));cmd.grip[j]=c.actions[j][7];}
          c.seq=cmd.seq;c.accepted_ts=now;logs_.action(c);
        }else if(envelope.kind==fr3::RltKind::Teleop){
          cmd.rows=1;cmd.capture=envelope.sent;cmd.start=envelope.sent;
          cmd.targets[0]=chart_.encode(fr3::flange_to_ee(fr3::cartesian_pose_from_row(envelope.pose),flange_ee_));
          cmd.grip[0]=envelope.gripper_intent==fr3::RltGripperIntent::Hold?envelope.pose[7]:
            (envelope.gripper_intent==fr3::RltGripperIntent::Close?1.F:0.F);
        }
        encoding.release();
        for(std::size_t j=0;j<cmd.rows;++j)for(int axis=0;axis<6;++axis)
          if(cmd.targets[j][axis]<limits_.lower_position[axis] || cmd.targets[j][axis]>limits_.upper_position[axis])
            throw std::invalid_argument("RLT goal outside Cartesian chart bounds");
        // Never silently drop a handoff/stop behind a full queue: fail closed.
        if(!commands_.push(cmd)){stopping.store(true);throw std::runtime_error("RLT mailbox overflow; braking");}
        logs_.event("rlt_envelope_queued","command_id="+std::to_string(cmd.id)+"; epoch="+std::to_string(envelope.epoch));
      }catch(const std::exception&e){logs_.event("cartesian_chunk_rejected",e.what());std::cerr<<"Cartesian chunk refused: "<<e.what()<<'\n';}
    }
  }
  void gripper_state_loop(){
    while(!stopping.load()){
      const auto begin=std::chrono::steady_clock::now();
      try{const auto s=gripper_->readOnce();grip_cache_.update(s.width,s.is_grasped,s.time.toMSec(),fr3::wall_time_seconds(),fr3::steady_time_seconds());}
      catch(const std::exception&e){grip_cache_.invalidate();logs_.event("gripper_state_read_failed",e.what());}
      const auto g=feedback();GripPacket p{g,g.age_sec>=0?fr3::steady_time_seconds()-g.age_sec:0.};
      grip_updates_.push(p);std::this_thread::sleep_until(begin+std::chrono::milliseconds(50));
    }
  }
  bool stop_owner_matches(const fr3::RltEnvelope& e) const {
    for(;;){const auto v=owner_snapshot_version_.load();if(v&1)continue;
      const auto session=control_session_.load(),epoch=control_epoch_.load();const auto owner=control_owner_.load();
      if(v==owner_snapshot_version_.load())return e.session==session && e.epoch==epoch && e.owner==owner;}
  }
  void gripper_dispatch_loop(){
    while(!stopping.load()){
      if(reset_open_requested_.exchange(false))dispatch_reset_open();
      RltGripIntent intent;while(!stopping.load() && grip_commands_.pop(intent)){
        if(intent.seq<=cancel_through_.load() || intent.epoch!=control_epoch_.load())continue;
        logs_.event("gripper_row_dispatch","seq="+std::to_string(intent.seq)+"; row="+std::to_string(intent.row));
        request_gripper(intent.command,intent.seq,intent.epoch,intent.manual);
      }std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  void request_gripper(float command,std::uint64_t source,std::uint64_t epoch,bool manual){
    const bool close=command>fr3::kGripperCloseThreshold;
    const bool human=manual && human_owner_.load() && epoch==control_epoch_.load();
    const auto intent=close?fr3::RltGripperIntent::Close:fr3::RltGripperIntent::Open;
    const bool changed=manual?fr3::rlt_gripper_intent_changes(intent,grip_intent_known_.load(),grip_closed_.load()):close!=grip_closed_.load();
    if(source<=cancel_through_.load() || epoch!=control_epoch_.load() || (manual && !human) ||
       (close_latched_.load() && !close && !human) || grip_pending_.load() || !changed)return;
    grip_pending_.store(true);
    try{
      if(grip_command_.joinable())grip_command_.join();
      // This denotes a pending attempt, not a hardware call already running.
      // Blocking journal I/O belongs before the worker's last authorization.
      logs_.event("gripper_command_pending",std::string(close?"grasp":"open")+
        "; seq="+std::to_string(source)+"; epoch="+std::to_string(epoch));
      grip_command_=worker([this,close,source,epoch,manual]{
        double api_started=0.;bool success=false;
        const auto detail=[&](){return std::string(close?"grasp":"open")+
          "; seq="+std::to_string(source)+"; epoch="+std::to_string(epoch)+
          "; api_started_ts="+std::to_string(api_started);};
        try{
          const bool dispatched=rlt_dispatch_gripper(grip_pending_,
            [this,close,source,epoch,manual]{return gripper_dispatch_authorized(close,source,epoch,manual);},
            [this,close,&api_started]{
              // No log, join or mutex is allowed between authorization and API.
              api_started=fr3::wall_time_seconds();
              grip_closed_.store(close);grip_intent_known_.store(true);
              if(close)close_latched_.store(true);
            },
            [this,close,&success]{
              success=close?gripper_->grasp(fr3::kGripperGraspWidth,fr3::kGripperGraspSpeed,fr3::kGripperGraspForce,.08,.08):
                gripper_->move(fr3::kGripperMaxWidth,fr3::kGripperGraspSpeed);
            });
          if(dispatched)logs_.event("gripper_command_finished",detail()+"; success="+(success?"true":"false")+
            "; in_flight_call_cannot_be_retracted=true");
          else logs_.event("gripper_command_cancelled",detail()+"; reason=ownership_or_stop_changed_before_api");
        }catch(const std::exception&e){
          logs_.event("gripper_command_failed",detail()+"; "+e.what()+
            "; in_flight_call_cannot_be_retracted="+(api_started>0.?"true":"false"));
        }
      });
    }catch(...){grip_pending_.store(false);throw;}
  }
  bool gripper_dispatch_authorized(bool close,std::uint64_t source,std::uint64_t epoch,bool manual)const noexcept {
    if(stopping.load() || stop_requested_.load() || guard_.fault_latched() ||
       source<=cancel_through_.load() || epoch!=control_epoch_.load())return false;
    const auto owner=control_owner_.load();
    const bool human=manual && owner==fr3::RltOwner::Human && human_owner_.load();
    if((manual && !human) || (!manual && owner!=fr3::RltOwner::Policy) ||
       (close_latched_.load() && !close && !human))return false;
    // The owner snapshot may change while the earlier flags are read. Recheck
    // the epoch and cancellation boundary at the final dispatch point.
    return epoch==control_epoch_.load() && source>cancel_through_.load() &&
      !stop_requested_.load() && !stopping.load();
  }
  Args a_;Logs logs_;zmq::context_t ctx_;zmq::socket_t pub_,pull_;franka::Robot robot_;
  std::unique_ptr<franka::Gripper>gripper_;
  fr3::CartesianChart chart_;fr3::RltCartesianReference ref_;fr3::RltCartesianReference::Limits limits_;
  fr3::CartesianCurve curve_;Pose flange_ee_{},generated_{},sampled_target_{};float sampled_gripper_=0;double target_sample_stamp_=0,target_sample_phase_=0;
  std::atomic<bool>initialized_{false},failed_{false},grip_pending_{false},close_latched_{false},stop_requested_{false};
  std::atomic<std::uint64_t>cancel_through_{0},dropped_{0};
  Ring<Command,8>commands_;Ring<Command,2>stop_commands_;Ring<Sample,128>samples_;Ring<GripPacket,16>grip_updates_;
  Ring<RltGripIntent,256> grip_commands_;fr3::GripperFeedbackCache grip_cache_;fr3::GripperFeedbackGuard guard_;
  fr3::GripperFeedback grip_;double grip_receipt_=0,adoption_=0;
  std::thread grip_command_;std::atomic<bool>grip_closed_{false},grip_intent_known_{false};bool braking_=true;
  fr3::RltControl control_;std::atomic<std::uint64_t>control_epoch_{0};std::atomic<bool>human_owner_{false};double teleop_deadline_=0;
  std::atomic<std::uint64_t>owner_snapshot_version_{0},control_session_{0};std::atomic<fr3::RltOwner>control_owner_{fr3::RltOwner::Hold};
  ChunkCompletion chunk_completion_=ChunkCompletion::Idle;double completion_stamp_=0.;
  Command active_;std::size_t row_=0,first_row_=0,last_gripper_row_=fr3::kCartesianMaxRows;std::uint64_t ticks_=0;
  fr3::ResetStatus reset_;fr3::CartesianCurve reset_lift_curve_;
  std::atomic<bool>reset_busy_{false},reset_open_requested_{false},reset_open_allowed_{false},reset_open_finished_{false},reset_open_success_{false};
  std::atomic<std::uint64_t>reset_open_id_{0},reset_open_epoch_{0};
  std::atomic<bool>receiver_encoding_{false},chart_resetting_{false};
  bool reset_to_joint_=false,cartesian_reinitialize_=false,reset_finalize_pending_=false;
  double reset_settle_since_=0.;fr3::ResetState reset_final_state_=fr3::ResetState::Idle,last_reset_state_=fr3::ResetState::Idle;
  std::array<double,3>reset_lift_actual_start_{};fr3::InsertLiftReadiness reset_lift_readiness_;
  double reset_lift_settle_since_=-1.;
  std::uint64_t last_reset_id_=0;
};
} // namespace

int main(int argc,char** argv){std::cout<<std::unitbuf;
  std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
  try{const auto a=parse(argc,argv);if(a.check_config){
    std::cout<<"{\"robot_connection_created\":false,\"action_space\":\"absolute_cartesian_pose\","
      "\"controller_supported_horizons\":[10],\"rlt_protocol\":\"fr3_base40k_chunk_rlt_v2\",\"requires_rlt_envelope\":true,"
      "\"chunk_clock\":\"adoption\",\"chunk_execution_rows\":10,\"completion_semantics\":\"time_horizon_consumed_not_actual_arrival\",\"policy_preemption\":false,"
      "\"teleop_reference_mode\":\"direct_target_independent_axes\",\"planner_recovery_mode\":\"brake_hold_explicit_resume\","
      "\"reset_supported\":true,\"reset_target_id\":\"insert_123eps_episode109_start_v1\","
      "\"reset_policy_unchanged\":true,\"reset_joint_controller_mode\":\"joint\","
      "\"reset_motion_generator\":\"JointPositions\","
      "\"motion_generator\":\"CartesianPose\",\"controller_mode\":\"cartesian\","
      "\"cartesian_reference_backend\":\"cartesian_otg\",\"cartesian_queue_mode\":\"direct_suffix\","
      "\"local_ik\":false,\"joint_targets\":false,\"sdk_rate_limiting\":true,\"sdk_default_lowpass\":true,"
      "\"calibration_correction_applied\":false,\"rotation_derivative_coordinates\":\"fixed_initial_EE_SO3_log_chart\","
      "\"rotation_position_axis_limit_rad\":"<<fr3::CartesianChart::kMaxAngle/std::sqrt(3.)
      <<",\"reset_target_joints\":[";
    for(std::size_t j=0;j<fr3::kInsertResetJoints.size();++j)std::cout<<(j?",":"")<<std::setprecision(17)<<fr3::kInsertResetJoints[j];
    std::cout<<"],\"max_translation_velocity\":"<<a.tv<<",\"max_translation_acceleration\":"<<a.ta
      <<",\"max_translation_jerk\":"<<a.tj<<",\"max_rotation_velocity\":"<<a.rv
      <<",\"max_rotation_acceleration\":"<<a.ra<<",\"max_rotation_jerk\":"<<a.rj<<",\"lookahead_sec\":"<<a.lookahead<<"}\n";
    return 0;}Server server(a);return server.run();
  }catch(const std::exception&e){std::cerr<<"Native Cartesian setup failed: "<<e.what()<<'\n';return 1;}
}
