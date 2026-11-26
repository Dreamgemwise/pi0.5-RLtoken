#include "relative_lift_trajectory.hpp"
#include "lift_pose_command.hpp"

#include <algorithm>
#include <array>
#include <csignal>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <franka/control_types.h>
#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/robot.h>
#include <franka/robot_state.h>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void signal_handler(int) { interrupted = 1; }
constexpr double kSettleSec = .5;
struct Args {
  std::string robot_ip = "172.16.0.2";
  double time_to_go = 8.;
  std::string log;
  bool preview = false;
  bool check_config = false;
};

void usage(const char* program) {
  std::cout << "Usage: " << program
            << " [--robot-ip 172.16.0.2] [--time-to-go 8]\n"
            << "       [--diagnostic-log lift.csv] [--preview | --check-config]\n"
            << "Base-frame +Z 0.05m, fixed commanded X/Y and orientation, JointImpedance.\n"
            << "Gripper is never connected or commanded.\n"
            << "--preview: connect/read arm state, print target; no arm motion.\n"
            << "--check-config: fully offline, no robot connection.\n";
}

Args parse(int argc, char** argv) {
  Args args;
  for (int i=1;i<argc;++i) {
    const std::string key=argv[i];
    const auto value=[&]() -> std::string {
      if (i+1>=argc) throw std::invalid_argument("Missing value for "+key);
      return argv[++i];
    };
    if(key=="--robot-ip") args.robot_ip=value();
    else if(key=="--time-to-go") {
      const auto text=value();std::size_t consumed=0;
      args.time_to_go=std::stod(text,&consumed);
      if(consumed!=text.size())throw std::invalid_argument("Invalid --time-to-go");
    } else if(key=="--diagnostic-log") args.log=value();
    else if(key=="--preview") args.preview=true;
    else if(key=="--check-config") args.check_config=true;
    else if(key=="--help" || key=="-h") {usage(argv[0]);std::exit(0);}
    else throw std::invalid_argument("Unknown argument: "+key);
  }
  fr3::lift::Trajectory validation(args.time_to_go);
  if(args.robot_ip.empty())throw std::invalid_argument("Robot IP must not be empty");
  if(args.preview && args.check_config)throw std::invalid_argument("Choose --preview or --check-config");
  return args;
}

using fr3::lift::orientation_distance;
using fr3::lift::validate_start;

void print_pose(const char* label,const std::array<double,16>& pose) {
  std::cout<<label<<" xyz_m=["<<pose[12]<<", "<<pose[13]<<", "<<pose[14]<<"]\n";
}

// Fixed-size copies in the callback; formatting and writes occur afterwards.
class Diagnostics {
 public:
  Diagnostics(std::string path,double seconds):path_(std::move(path)) {
    if(!path_.empty()) {
      stream_.open(path_);
      if(!stream_)throw std::runtime_error("Cannot open diagnostic log: "+path_);
      samples_.resize(static_cast<std::size_t>(std::ceil((seconds+kSettleSec)*100.))+5);
    }
  }
  void capture(const franka::RobotState& state,const fr3::lift::Pose& command,double t,bool final) {
    if(path_.empty() || (!final && t+1e-9<next_))return;
    if(count_==samples_.size()){++dropped_;return;}
    next_=t+.01;
    auto& sample=samples_[count_++];sample.time=t;sample.robot_time=state.time.toSec();
    sample.success=state.control_command_success_rate;sample.measured=state.O_T_EE;
    sample.command=command;sample.q=state.q;sample.wrench=state.O_F_ext_hat_K;
  }
  void native(const franka::ControlException& error) {
    if(path_.empty())return;
    std::ofstream file(path_+".native.csv");file<<franka::logToCSV(error.log);
    if(!file)std::cerr<<"Native log write failed\n";
  }
  void finish() noexcept {
    if(finished_ || path_.empty())return;finished_=true;
    try {
      stream_<<std::setprecision(17)<<"elapsed_s,robot_time_sec,command_success_rate";
      for(const auto label:{"measured_pose","command_pose"})for(int i=0;i<16;++i)stream_<<','<<label<<'_'<<i;
      for(int i=0;i<7;++i)stream_<<",q_"<<i;
      for(int i=0;i<6;++i)stream_<<",wrench_"<<i;
      stream_<<'\n';
      for(std::size_t k=0;k<count_;++k){const auto&s=samples_[k];stream_<<s.time<<','<<s.robot_time<<','<<s.success;
        for(const auto&values:{s.measured,s.command})for(double v:values)stream_<<','<<v;
        for(double v:s.q)stream_<<','<<v;for(double v:s.wrench)stream_<<','<<v;stream_<<'\n';}
      stream_.flush();
      std::cout<<"Lift diagnostic: "<<path_<<", samples="<<count_<<", dropped="<<dropped_<<'\n';
      if(!stream_)std::cerr<<"Lift diagnostic write failed\n";
    }catch(const std::exception&e){std::cerr<<"Lift diagnostic write failed: "<<e.what()<<'\n';}
  }
  ~Diagnostics(){finish();}
 private:
  struct Sample{double time{},robot_time{},success{};fr3::lift::Pose measured{},command{};
    std::array<double,7>q{};std::array<double,6>wrench{};};
  std::string path_;std::ofstream stream_;std::vector<Sample>samples_;
  std::size_t count_=0,dropped_=0;double next_=0.;bool finished_=false;
};
}

int main(int argc,char**argv) {
  std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
  std::cout<<std::unitbuf<<std::setprecision(12);
  const char* stage="parse_arguments";
  std::unique_ptr<Diagnostics>diagnostics;
  try {
    const auto args=parse(argc,argv);fr3::lift::Trajectory trajectory(args.time_to_go);
    if(args.check_config) {
      std::cout<<"{\"robot_connection_created\":false,\"gripper_connected\":false,"
          "\"gripper_commands\":false,\"coordinate_frame\":\"robot_base\","
          "\"delta_z_m\":0.05,\"controller_mode\":\"joint\","
          "\"motion_generator\":\"CartesianPose\",\"explicit_elbow\":false,\"time_to_go\":"<<args.time_to_go
          <<",\"settle_sec\":"<<kSettleSec<<"}\n";return 0;
    }
    std::cout<<"Lift: robot-base +Z 0.05m, fixed commanded X/Y/orientation, motion_sec="<<args.time_to_go
             <<", settle_sec="<<kSettleSec<<"\nGripper: untouched; no connection or commands\n"
             <<"Controller: JointImpedance; no collision-threshold changes or automatic error recovery\n";
    stage="connect_robot";
    franka::Robot robot(args.robot_ip,franka::RealtimeConfig::kEnforce);
    const auto before=robot.readOnce();
    print_pose("Measured start",before.O_T_EE);print_pose("Commanded start",before.O_T_EE_c);
    std::cout<<"Elbow: SDK automatic redundancy handling; no explicit elbow command"
             <<"; observed elbow_c=["<<before.elbow_c[0]<<", "<<before.elbow_c[1]<<"]\n";
    print_pose("Relative target",trajectory.sample(before.O_T_EE_c,args.time_to_go));
    if(args.preview){std::cout<<"Preview only: state read, no motion or gripper commands\n";return 0;}
    stage="validate_start";
    if(before.robot_mode!=franka::RobotMode::kIdle)
      throw std::runtime_error("Robot must be idle. Stop terminal4 and terminal2; restore active errors in Desk first.");
    validate_start(before);
    if(interrupted)throw std::runtime_error("Interrupted before arm control");
    diagnostics=std::make_unique<Diagnostics>(args.log,args.time_to_go);
    fr3::lift::Pose start{},first_measured{},last_measured{},last_command{};
    bool initialized=false;double elapsed=0.;std::size_t ticks=0;
    stage="lift_control";
    robot.control([&](const franka::RobotState&state,franka::Duration period)->franka::CartesianPose {
      // Throwing cancels the SDK motion, rather than declaring a moving
      // intermediate pose a zero-velocity MotionFinished endpoint.
      if(interrupted)throw std::runtime_error("Lift interrupted; cancelling motion via libfranka");
      if(!initialized){validate_start(state);start=state.O_T_EE_c;first_measured=state.O_T_EE;
        initialized=true;}
      const double dt=period.toSec();
      if(dt<0. || dt>.0015)throw std::runtime_error("Lift control period exceeded 1ms");
      elapsed+=dt;++ticks;
      last_command=trajectory.sample(start,elapsed);last_measured=state.O_T_EE;
      const bool finished=elapsed+1e-9>=args.time_to_go+kSettleSec;
      diagnostics->capture(state,last_command,elapsed,finished);
      auto command=fr3::lift::pose_command(last_command);
      return finished?franka::MotionFinished(command):command;
    },franka::ControllerMode::kJointImpedance,true,franka::kDefaultCutoffFrequency);
    stage="verify_result";
    const auto after=robot.readOnce();last_measured=after.O_T_EE;
    std::array<double,3>delta{};
    for(int i=0;i<3;++i)delta[i]=last_measured[12+i]-first_measured[12+i];
    const double angle=orientation_distance(first_measured,last_measured);
    std::cout<<"Lift finished: elapsed_s="<<elapsed<<", callbacks="<<ticks<<'\n';
    print_pose("Measured end",last_measured);print_pose("Command target",last_command);
    std::cout<<"Measured delta_xyz_mm=["<<delta[0]*1000<<", "<<delta[1]*1000<<", "<<delta[2]*1000
             <<"], orientation_change_deg="<<angle*180./std::acos(-1.)<<'\n';
    diagnostics->finish();
    if(std::hypot(delta[0],delta[1])>.003 || std::abs(delta[2]-.05)>.003 || angle>.01) {
      std::cerr<<"Lift verification outside 3mm / 0.01rad tolerance; inspect the measured result before using this start.\n";
      return 2;
    }
    std::cout<<"Measured lift verified; gripper remained uncommanded\n";
    return 0;
  }catch(const franka::ControlException&e){
    std::cerr<<"lift_5cm failed: stage="<<stage<<", ControlException: "<<e.what()<<'\n';
    if(diagnostics)diagnostics->native(e);
  }catch(const std::exception&e){std::cerr<<"lift_5cm failed: stage="<<stage<<", "<<e.what()<<'\n';}
  if(diagnostics)diagnostics->finish();
  return interrupted?130:1;
}
