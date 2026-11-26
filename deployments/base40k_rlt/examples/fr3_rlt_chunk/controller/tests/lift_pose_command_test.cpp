#include "lift_pose_command.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
template<class Function>
void rejected(Function function,const char* message){
  bool caught=false;try{function();}catch(const std::exception&){caught=true;}
  require(caught,message);
}
franka::RobotState stationary() {
  franka::RobotState state;
  state.O_T_EE_c={0.,0.,-1.,0., 0.,1.,0.,0., 1.,0.,0.,0., .522,.192,.114,1.};
  state.O_T_EE=state.O_T_EE_c;
  return state;
}
void optional_elbow_does_not_block_pose_only_lift() {
  // Regression: preceding joint-position control need not leave an explicit
  // Cartesian elbow command. Zero is documented in RobotState; not an error.
  for(double flip:{0.,-1.,1.}) {
    auto state=stationary();state.elbow_c={0.,flip};
    fr3::lift::validate_start(state);
    const fr3::lift::Trajectory lift;
    for(double time:{0.,4.,8.,8.5}) {
      const auto expected=lift.sample(state.O_T_EE_c,time);
      const auto command=fr3::lift::pose_command(expected);
      require(!command.hasElbow(),"Lift unexpectedly sent an explicit elbow command");
      require(command.O_T_EE==expected,"Pose-only SDK command changed the EE target");
      for(std::size_t j=0;j<16;++j)if(j!=14)
        require(command.O_T_EE[j]==state.O_T_EE_c[j],"Lift changed X/Y or EE orientation");
    }
    require(fr3::lift::pose_command(lift.sample(state.O_T_EE_c,0.)).O_T_EE==state.O_T_EE_c,
            "First command is discontinuous");
  }
}
void arm_guards_remain_active() {
  auto state=stationary();state.dq[0]=.1;
  rejected([&]{fr3::lift::validate_start(state);},"Moving joint was accepted");
  state=stationary();state.O_dP_EE_c[2]=.01;
  rejected([&]{fr3::lift::validate_start(state);},"Moving Cartesian command was accepted");
  state=stationary();state.O_ddP_EE_c[2]=.1;
  rejected([&]{fr3::lift::validate_start(state);},"Unsettled Cartesian acceleration was accepted");
  state=stationary();state.O_T_EE[12]+=.003;
  rejected([&]{fr3::lift::validate_start(state);},"Large measured/commanded pose error was accepted");
  state=stationary();state.dq[3]=std::numeric_limits<double>::quiet_NaN();
  rejected([&]{fr3::lift::validate_start(state);},"Nonfinite joint velocity was accepted");
  state=stationary();state.O_T_EE_c[14]=std::numeric_limits<double>::infinity();
  rejected([&]{fr3::lift::validate_start(state);},"Nonfinite EE pose was accepted");
  state=stationary();std::array<bool,41> flags{};flags[0]=true;state.current_errors=franka::Errors(flags);
  rejected([&]{fr3::lift::validate_start(state);},"Robot error was ignored");
}
}
int main() {
  try {
    optional_elbow_does_not_block_pose_only_lift();arm_guards_remain_active();
    std::cout<<"Zero/optional elbow regression passed; pose-only SDK commands and arm guards verified without hardware\n";
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
