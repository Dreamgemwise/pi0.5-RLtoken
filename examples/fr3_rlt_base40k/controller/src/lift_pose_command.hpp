#pragma once

#include "relative_lift_trajectory.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <franka/control_types.h>
#include <franka/robot_state.h>

namespace fr3::lift {

inline double orientation_distance(const Pose& a, const Pose& b) {
  double trace = 0.;
  for (std::size_t col=0;col<3;++col)
    for (std::size_t row=0;row<3;++row) trace+=a[col*4+row]*b[col*4+row];
  return std::acos(std::clamp((trace-1.)*.5,-1.,1.));
}

inline void validate_start(const franka::RobotState& state) {
  validate_pose(state.O_T_EE_c);
  validate_pose(state.O_T_EE);
  if(static_cast<bool>(state.current_errors))
    throw std::runtime_error("Robot has active errors. Restore it in Desk before lifting; no automatic recovery performed.");
  for(double v:state.dq)if(!std::isfinite(v)||std::abs(v)>.01)
    throw std::runtime_error("Robot is moving; stop the inference and robot_server before lifting.");
  for(double v:state.O_dP_EE_c)if(!std::isfinite(v)||std::abs(v)>1e-4)
    throw std::runtime_error("Cartesian command is not stationary; refusing a zero-velocity lift start.");
  for(double a:state.O_ddP_EE_c)if(!std::isfinite(a)||std::abs(a)>1e-3)
    throw std::runtime_error("Cartesian acceleration has not settled.");
  double distance2=0.;
  for(auto i:{12,13,14})distance2+=std::pow(state.O_T_EE[i]-state.O_T_EE_c[i],2);
  if(std::sqrt(distance2)>.002 || orientation_distance(state.O_T_EE,state.O_T_EE_c)>.01)
    throw std::runtime_error("Measured and commanded poses differ by >2mm or >0.01rad; inspect current contact before lifting.");
  // elbow_c is an optional Cartesian motion-generator field. Its flip may be
  // zero, e.g. after joint-position control. Lifting constrains the EE pose,
  // not an independently commanded elbow; do not require or fabricate it.
}

inline franka::CartesianPose pose_command(const Pose& pose) {
  validate_pose(pose);
  // The SDK's pose-only overload has hasElbow()==false. It still specifies
  // the complete Cartesian position and orientation, without an extra elbow
  // command that could be invalid or stale after joint-position deployment.
  return franka::CartesianPose(pose);
}

}  // namespace fr3::lift
