#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace fr3 {
inline constexpr std::size_t kCartesianMaxRows=50;
inline constexpr std::array<std::size_t,2> kCartesianSupportedHorizons{15,50};
inline constexpr bool supported_cartesian_horizon(std::size_t rows) {
  return rows==kCartesianSupportedHorizons[0] || rows==kCartesianSupportedHorizons[1];
}
// Callers pass the validated wire horizon and policy clock. The exact same
// deadline gates reception, adoption, servo tracking and gripper dispatch.
inline bool cartesian_horizon_expired(std::size_t rows,double dt,double elapsed) noexcept {
  return elapsed>=rows*dt;
}
inline std::size_t cartesian_completed_rows(std::size_t rows,double dt,double elapsed) noexcept {
  if(elapsed<=0)return 0;
  if(cartesian_horizon_expired(rows,dt,elapsed))return rows;
  return std::min(rows-1,static_cast<std::size_t>(elapsed/dt));
}
using CartesianPoseArray=std::array<double,16>;
using CartesianVector=std::array<double,6>;
inline Eigen::Matrix4d cartesian_matrix(const CartesianPoseArray& pose) {
  return Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::ColMajor>>(pose.data());
}
inline CartesianPoseArray cartesian_array(const Eigen::Matrix4d& pose) {
  CartesianPoseArray result{};
  Eigen::Map<Eigen::Matrix<double,4,4,Eigen::ColMajor>>(result.data())=pose;
  return result;
}
inline void validate_cartesian_transform(const CartesianPoseArray& pose) {
  const auto m=cartesian_matrix(pose);
  if(!m.allFinite() || (m.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()>1e-8 ||
     (m.block<3,3>(0,0).transpose()*m.block<3,3>(0,0)-Eigen::Matrix3d::Identity()).norm()>1e-6 ||
     std::abs(m.block<3,3>(0,0).determinant()-1)>1e-6)
    throw std::invalid_argument("Invalid rigid Cartesian transform");
}
inline CartesianPoseArray cartesian_pose_from_row(const std::array<float,8>& row) {
  for(float value:row)if(!std::isfinite(value))throw std::invalid_argument("Nonfinite Cartesian row");
  Eigen::Quaterniond q(row[6],row[3],row[4],row[5]);
  const double norm=q.norm();
  if(norm<.5 || norm>1.5)throw std::invalid_argument("Invalid Cartesian xyzw quaternion");
  q.normalize();
  Eigen::Matrix4d pose=Eigen::Matrix4d::Identity();pose.block<3,3>(0,0)=q.toRotationMatrix();
  for(int i=0;i<3;++i)pose(i,3)=row[i];
  return cartesian_array(pose);
}
inline CartesianPoseArray flange_to_ee(const CartesianPoseArray& base_flange,const CartesianPoseArray& flange_ee) {
  validate_cartesian_transform(base_flange);validate_cartesian_transform(flange_ee);
  return cartesian_array(cartesian_matrix(base_flange)*cartesian_matrix(flange_ee));
}
inline CartesianPoseArray native_initial_pose(const CartesianPoseArray& commanded_ee) {
  validate_cartesian_transform(commanded_ee);
  return commanded_ee;
}

// A fixed local SO(3) chart avoids quaternion component interpolation. The
// reference's xyz are final EE coordinates, so tool lever arms are included.
class CartesianChart {
 public:
  static constexpr double kMaxAngle=2.6;
  void reset(const CartesianPoseArray& ee) {
    validate_cartesian_transform(ee);anchor_=cartesian_matrix(ee).block<3,3>(0,0);ready_=true;
  }
  CartesianVector encode(const CartesianPoseArray& ee) const {
    if(!ready_)throw std::logic_error("Cartesian chart uninitialized");
    validate_cartesian_transform(ee);
    const auto m=cartesian_matrix(ee);
    Eigen::AngleAxisd aa(anchor_.transpose()*m.block<3,3>(0,0));
    if(!std::isfinite(aa.angle()) || aa.angle()>kMaxAngle)
      throw std::invalid_argument("Cartesian rotation exceeds fixed local chart (2.6rad); restart at a closer orientation");
    const auto log=aa.axis()*aa.angle();
    return {m(0,3),m(1,3),m(2,3),log[0],log[1],log[2]};
  }
  CartesianPoseArray decode(const CartesianVector& v) const {
    if(!ready_)throw std::logic_error("Cartesian chart uninitialized");
    for(double x:v)if(!std::isfinite(x))throw std::invalid_argument("Nonfinite Cartesian coordinate");
    Eigen::Vector3d r(v[3],v[4],v[5]);
    if(r.norm()>kMaxAngle+1e-7)throw std::runtime_error("Cartesian reference left rotation chart");
    Eigen::Matrix4d pose=Eigen::Matrix4d::Identity();
    pose.block<3,3>(0,0)=anchor_*(r.norm()>1e-12 ? Eigen::AngleAxisd(r.norm(),r.normalized()).toRotationMatrix():Eigen::Matrix3d::Identity());
    for(int i=0;i<3;++i)pose(i,3)=v[i];
    return cartesian_array(pose);
  }
 private:
  Eigen::Matrix3d anchor_=Eigen::Matrix3d::Identity();bool ready_=false;
};

struct CartesianCurve {
  static constexpr std::size_t kMaxKnots=kCartesianMaxRows+1;
  std::size_t count=0;
  std::array<double,kMaxKnots> times{};
  std::array<CartesianVector,kMaxKnots> positions{};
  struct Sample {CartesianVector q{},dq{};};
  Sample sample(double t) const {
    if(count==0)throw std::logic_error("Empty Cartesian curve");
    if(t>=times[count-1])return {positions[count-1],{}};
    if(t<=times[0])return {positions[0],{}};
    std::size_t j=1;while(j<count-1 && t>times[j])++j;
    const double dt=times[j]-times[j-1],u=(t-times[j-1])/dt;
    Sample result;
    for(std::size_t i=0;i<6;++i){result.dq[i]=(positions[j][i]-positions[j-1][i])/dt;
      result.q[i]=positions[j-1][i]+u*(positions[j][i]-positions[j-1][i]);}
    return result;
  }
};

inline std::size_t build_cartesian_suffix(CartesianCurve& curve,
    const std::array<CartesianVector,kCartesianMaxRows>& targets,std::size_t rows,double dt,double elapsed,
    const CartesianVector& current_reference) {
  if(!supported_cartesian_horizon(rows) || !std::isfinite(dt) || std::abs(dt-1./15)>1e-8 ||
     !std::isfinite(elapsed) || elapsed<0)throw std::invalid_argument("Invalid Cartesian suffix timing");
  if(cartesian_horizon_expired(rows,dt,elapsed))throw std::invalid_argument("Cartesian horizon expired");
  curve=CartesianCurve{};curve.count=1;curve.times[0]=elapsed;curve.positions[0]=current_reference;
  std::size_t first=0;while(first+1<rows && (first+1)*dt<=elapsed+1e-12)++first;
  for(std::size_t row=first;row<rows;++row){const auto n=curve.count++;
    curve.times[n]=(row+1)*dt;curve.positions[n]=targets[row];}
  return first;
}
} // namespace fr3
