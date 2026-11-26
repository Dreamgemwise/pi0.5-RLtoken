#include "cartesian_protocol.hpp"
#include "cartesian_reference.hpp"
#include "gripper_command_queue.hpp"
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
  bool no_gripper=false,check_config=false;
};
Args parse(int argc,char** argv) {
  Args a;
  for(int i=1;i<argc;++i){const std::string k=argv[i];const auto value=[&](){
    if(i+1>=argc)throw std::invalid_argument("Missing value: "+k);return std::string(argv[++i]);};
    if(k=="--robot-ip")a.robot_ip=value();else if(k=="--bind")a.bind=value();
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
      std::cout<<"Usage: cartesian_robot_server --robot-ip IP [--bind HOST] [--no-gripper]\n"
        "  [--max-translation-velocity 0.05] [--max-translation-acceleration 0.15] [--max-translation-jerk 1]\n"
        "  [--max-rotation-velocity 0.3] [--max-rotation-acceleration 0.8] [--max-rotation-jerk 4]\n"
        "  [--lookahead-sec 0.08] [--gripper-state-timeout 0.25] [--diagnostic-log control.csv]\n"
        "  [--check-config] Native CartesianPose + CartesianImpedance, no local IK/joint targets.\n";
      std::exit(0);
    }else throw std::invalid_argument("Unknown option: "+k);
  }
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
  std::array<fr3::CartesianVector,fr3::kCartesianMaxRows> targets{};
  std::array<float,fr3::kCartesianMaxRows>grip{};
  std::size_t rows=0;
  double capture=0,start=0,accepted=0,dt=1./15;
  std::uint64_t seq=0,id=0;bool stop=false;
};
struct Sample {
  double stamp=0,period=0,robot_time=0,age=0,adoption=0,success=0,planning_us=0;
  std::uint64_t seq=0,id=0,tick=0;std::size_t row=0,first_row=0,total_rows=0;
  bool error=false,active=false,braking=false;
  Pose measured{},sdk_command{},generated{},flange_ee{};
  std::array<double,7>q{},dq{},qd{},tau{};
  std::array<double,6>wrench{},reference{},velocity{},acceleration{};
  fr3::GripperFeedback gripper{};
};
struct GripPacket {fr3::GripperFeedback feedback;double advancing_receipt=0.;};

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
    state_<<",gripper_width,gripper_age_sec,gripper_fresh,gripper_close_latched,gripper_fault_latched\n";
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
    state_<<','<<s.gripper.width<<','<<s.gripper.age_sec<<','<<s.gripper.fresh<<','<<s.gripper.close_latched<<','<<s.gripper.fault_latched<<'\n';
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
  p.pack("capture_ts");p.pack(s.stamp);p.pack("execution_status");p.pack_map(19);
  p.pack("action_id");p.pack(s.id);p.pack("action_seq");p.pack(s.seq);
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
  return {buffer.data(),buffer.size()};
}

class Server {
 public:
  explicit Server(const Args& a):a_(a),logs_(a.diagnostic),ctx_(1),pub_(ctx_,zmq::socket_type::pub),
    pull_(ctx_,zmq::socket_type::pull),robot_(a.robot_ip,franka::RealtimeConfig::kEnforce),
    ref_(fr3::CartesianReference::Config{a.lookahead}) {
    const auto initial=robot_.readOnce();
    if(initial.robot_mode!=franka::RobotMode::kIdle)
      throw std::runtime_error("Native Cartesian server requires idle robot; stop the previous controller first");
    // Identical collision thresholds to existing robot_server; no setEE,
    // setK, impedance changes or automatic error recovery.
    const std::array<double,7>torque{20,20,18,18,16,14,12};
    const std::array<double,6>force{20,20,20,25,25,25};
    robot_.setCollisionBehavior(torque,torque,force,force);
    pub_.bind("tcp://"+a.bind+":5555");pull_.bind("tcp://"+a.bind+":5556");pull_.set(zmq::sockopt::rcvtimeo,50);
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
      "queue=direct_suffix; RTC/EMA off; no local IK/joint targets\n"
      "Frame: nominal base->flange targets right-multiplied by fixed hardware F_T_EE; calibration_correction_applied=false\n"
      "SDK Cartesian rate limiting and default low-pass enabled; retained Desk EE/K/impedance settings\n";
  }
  int run(){
    auto publisher=worker([&]{publish_loop();});auto receiver=worker([&]{receive_loop();});
    std::thread grip_reader,grip_dispatch;
    if(gripper_){grip_reader=worker([&]{gripper_state_loop();});grip_dispatch=worker([&]{gripper_dispatch_loop();});}
    int result=0;
    try{
      robot_.control([&](const franka::RobotState& state,franka::Duration period)->franka::CartesianPose{
        if(!initialized_.load(std::memory_order_relaxed)){
          flange_ee_=state.F_T_EE;fr3::validate_cartesian_transform(flange_ee_);
          for(double v:state.O_dP_EE_c)if(std::abs(v)>1e-5)throw std::runtime_error("Native Cartesian control must start stationary");
          for(double acc:state.O_ddP_EE_c)if(std::abs(acc)>1e-3)throw std::runtime_error("Native Cartesian control must start at zero acceleration");
          for(double v:state.dq)if(std::abs(v)>.01)throw std::runtime_error("Measured arm must be stationary before Cartesian start");
          const auto measured=fr3::cartesian_matrix(state.O_T_EE),commanded=fr3::cartesian_matrix(state.O_T_EE_c);
          if((measured.block<3,1>(0,3)-commanded.block<3,1>(0,3)).norm()>.002 ||
             Eigen::AngleAxisd(measured.block<3,3>(0,0).transpose()*commanded.block<3,3>(0,0)).angle()>.01)
            throw std::runtime_error("Measured/commanded EE start differs by more than 2mm / 0.01rad");
          chart_.reset(state.O_T_EE_c);ref_.reset(chart_.encode(state.O_T_EE_c));generated_=fr3::native_initial_pose(state.O_T_EE_c);
          initialized_.store(true,std::memory_order_release);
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
        Command incoming,last;bool have=false;while(commands_.pop(incoming)){last=incoming;have=true;}
        const double wall=fr3::wall_time_seconds();
        if(have){
          if(last.stop){active_=last;first_row_=0;row_=0;last_gripper_row_=last.rows;adoption_=wall;
            braking_=true;cancel_gripper_through(last.seq);}
          else if(!stop_requested_.load() && !guard_.fault_latched() && (!gripper_ || grip_.fresh) && wall>=last.start &&
                  !fr3::cartesian_horizon_expired(last.rows,last.dt,wall-last.start)){
            const auto first=fr3::build_cartesian_suffix(curve_,last.targets,last.rows,last.dt,wall-last.start,ref_.position());
            active_=last;first_row_=first;row_=first;last_gripper_row_=last.rows;adoption_=wall;braking_=false;
            cancel_gripper_through(last.seq-1);
          }
        }
        // Stop is a latched out-of-band request as well as a typed command:
        // neither a full mailbox nor a newer normal proposal can swallow it.
        if(stop_requested_.load()){braking_=true;cancel_gripper_through(active_.seq);}
        if(stopping.load()){braking_=true;cancel_gripper_through(active_.seq);}
        const auto begin=std::chrono::steady_clock::now();
        if(dt>0){
          const double phase=std::max(0.,wall-active_.start);
          if(!braking_ && active_.seq){
            row_=fr3::cartesian_completed_rows(active_.rows,active_.dt,phase);
            if(fr3::cartesian_horizon_expired(active_.rows,active_.dt,phase)){
              braking_=true;cancel_gripper_through(active_.seq);
            }
          }
          if(braking_)ref_.brake(limits_);
          else if(active_.seq){
            ref_.step(curve_,phase,limits_);
            if(gripper_ && row_<active_.rows && row_!=last_gripper_row_){
              if(!grip_commands_.try_push({active_.seq,active_.id,row_,active_.grip[row_]}))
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
        return stopping.load() && settled ?franka::MotionFinished(command):command;
      },franka::ControllerMode::kCartesianImpedance,true,franka::kDefaultCutoffFrequency);
    }catch(const franka::ControlException& e){result=1;stopping.store(true);std::cerr<<"Native Cartesian control exception: "<<e.what()<<'\n';
      logs_.event("cartesian_control_exception",e.what());logs_.native(e);
    }catch(const std::exception&e){result=1;stopping.store(true);std::cerr<<"Native Cartesian controller failed: "<<e.what()<<'\n';logs_.event("cartesian_failure",e.what());}
    stopping.store(true);publisher.join();receiver.join();if(grip_dispatch.joinable())grip_dispatch.join();
    if(grip_command_.joinable())grip_command_.join();if(grip_reader.joinable())grip_reader.join();
    logs_.event("server_exit","exit_code="+std::to_string(result)+"; telemetry_dropped="+std::to_string(dropped_.load()));
    return result || failed_.load();
  }
 private:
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
    if(!samples_.push(s))dropped_.fetch_add(1);
  }
  void publish_loop(){
    while(!stopping.load()){
      const auto begin=std::chrono::steady_clock::now();Sample next,last;bool have=false;
      while(samples_.pop(next)){last=next;have=true;}
      if(have){logs_.sample(last);const auto payload=pack_state(last);pub_.send(zmq::buffer(payload),zmq::send_flags::dontwait);}
      std::this_thread::sleep_until(begin+std::chrono::milliseconds(10));
    }
  }
  void receive_loop(){std::uint64_t seq=0;
    while(!stopping.load()){
      zmq::message_t message;if(!pull_.recv(message,zmq::recv_flags::none))continue;
      try{auto c=fr3::unpack_cartesian_chunk(static_cast<const char*>(message.data()),message.size());
        const double now=fr3::wall_time_seconds(),age=now-c.capture_ts;
        if(!c.stop_requested && (!initialized_.load(std::memory_order_acquire) || age<-.1 || age>.5 ||
           now<c.start_ts || fr3::cartesian_horizon_expired(c.rows,c.policy_dt,now-c.start_ts)))
          throw std::invalid_argument("Stale/future Cartesian proposal");
        if(!c.stop_requested && gripper_ && (!feedback().fresh || guard_.fault_latched()))
          throw std::invalid_argument("Cartesian proposal rejected: gripper feedback unavailable");
        Command cmd;cmd.seq=++seq;cmd.id=c.action_id;cmd.capture=c.capture_ts;cmd.start=c.start_ts;
        cmd.accepted=now;cmd.dt=c.policy_dt;cmd.rows=c.rows;cmd.stop=c.stop_requested;c.seq=cmd.seq;c.accepted_ts=now;
        if(cmd.stop){stop_requested_.store(true);cancel_gripper_through(cmd.seq);}
        else if(stop_requested_.load())throw std::invalid_argument("Cartesian stop is latched; restart control server for a new experiment");
        if(!cmd.stop)for(std::size_t j=0;j<cmd.rows;++j){
          const auto flange=fr3::cartesian_pose_from_row(c.actions[j]);
          cmd.targets[j]=chart_.encode(fr3::flange_to_ee(flange,flange_ee_));cmd.grip[j]=c.actions[j][7];
          for(int axis=0;axis<6;++axis)if(cmd.targets[j][axis]<limits_.lower_position[axis] ||
            cmd.targets[j][axis]>limits_.upper_position[axis])
            throw std::invalid_argument("Cartesian proposal exceeds supported translation/local rotation chart bounds");}
        if(!commands_.push(cmd) && !cmd.stop)throw std::runtime_error("Cartesian command mailbox full; proposal refused");
        logs_.action(c);logs_.event(cmd.stop?"cartesian_stop_received":"cartesian_chunk_accepted",
          "seq="+std::to_string(cmd.seq)+"; action_id="+std::to_string(cmd.id)+"; rows="+std::to_string(cmd.rows)+"; age_ms="+std::to_string(age*1000));
        std::cout<<"Cartesian chunk accepted: seq="<<cmd.seq<<", N="<<cmd.rows<<", age="<<age*1000<<"ms, stop="<<cmd.stop<<'\n';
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
  void gripper_dispatch_loop(){
    while(!stopping.load()){
      fr3::GripperRowCommand intent;while(!stopping.load() && grip_commands_.try_pop(intent)){
        if(intent.action_seq<=cancel_through_.load())continue;
        logs_.event("gripper_row_dispatch","seq="+std::to_string(intent.action_seq)+"; row="+std::to_string(intent.row));
        request_gripper(intent.command,intent.action_seq);
      }std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  void request_gripper(float command,std::uint64_t source){
    const bool close=command>fr3::kGripperCloseThreshold;
    if(source<=cancel_through_.load() || (close_latched_.load() && !close) || grip_pending_.load() || close==grip_closed_)return;
    grip_pending_.store(true);grip_closed_=close;if(close)close_latched_.store(true);
    if(grip_command_.joinable())grip_command_.join();
    logs_.event("gripper_command_started",close?"grasp":"open");
    grip_command_=worker([this,close]{
      try{const bool success=close?gripper_->grasp(fr3::kGripperGraspWidth,fr3::kGripperGraspSpeed,fr3::kGripperGraspForce,.08,.08):
        gripper_->move(fr3::kGripperMaxWidth,fr3::kGripperGraspSpeed);
        logs_.event("gripper_command_finished",std::string(close?"grasp":"open")+"; success="+(success?"true":"false"));
      }catch(const std::exception&e){logs_.event("gripper_command_failed",e.what());}
      grip_pending_.store(false);
    });
  }
  Args a_;Logs logs_;zmq::context_t ctx_;zmq::socket_t pub_,pull_;franka::Robot robot_;
  std::unique_ptr<franka::Gripper>gripper_;
  fr3::CartesianChart chart_;fr3::CartesianReference ref_;fr3::CartesianReference::Limits limits_;
  fr3::CartesianCurve curve_;Pose flange_ee_{},generated_{};
  std::atomic<bool>initialized_{false},failed_{false},grip_pending_{false},close_latched_{false},stop_requested_{false};
  std::atomic<std::uint64_t>cancel_through_{0},dropped_{0};
  Ring<Command,8>commands_;Ring<Sample,128>samples_;Ring<GripPacket,16>grip_updates_;
  fr3::GripperCommandQueue grip_commands_;fr3::GripperFeedbackCache grip_cache_;fr3::GripperFeedbackGuard guard_;
  fr3::GripperFeedback grip_;double grip_receipt_=0,adoption_=0;
  std::thread grip_command_;bool grip_closed_=false,braking_=false;
  Command active_;std::size_t row_=0,first_row_=0,last_gripper_row_=fr3::kCartesianMaxRows;std::uint64_t ticks_=0;
};
} // namespace

int main(int argc,char** argv){std::cout<<std::unitbuf;
  std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
  try{const auto a=parse(argc,argv);if(a.check_config){
    std::cout<<"{\"robot_connection_created\":false,\"action_space\":\"absolute_cartesian_pose\","
      "\"controller_supported_horizons\":[15,50],"
      "\"motion_generator\":\"CartesianPose\",\"controller_mode\":\"cartesian\","
      "\"cartesian_reference_backend\":\"cartesian_otg\",\"cartesian_queue_mode\":\"direct_suffix\","
      "\"local_ik\":false,\"joint_targets\":false,\"sdk_rate_limiting\":true,\"sdk_default_lowpass\":true,"
      "\"calibration_correction_applied\":false,\"rotation_derivative_coordinates\":\"fixed_initial_EE_SO3_log_chart\","
      "\"rotation_position_axis_limit_rad\":"<<fr3::CartesianChart::kMaxAngle/std::sqrt(3.)
      <<",\"max_translation_velocity\":"<<a.tv<<",\"max_translation_acceleration\":"<<a.ta
      <<",\"max_translation_jerk\":"<<a.tj<<",\"max_rotation_velocity\":"<<a.rv
      <<",\"max_rotation_acceleration\":"<<a.ra<<",\"max_rotation_jerk\":"<<a.rj<<",\"lookahead_sec\":"<<a.lookahead<<"}\n";
    return 0;}Server server(a);return server.run();
  }catch(const std::exception&e){std::cerr<<"Native Cartesian setup failed: "<<e.what()<<'\n';return 1;}
}
