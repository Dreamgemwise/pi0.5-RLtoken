#include "cartesian_reference.hpp"
#include "cartesian_protocol.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

namespace {
void check(bool x,const char* message){if(!x)throw std::runtime_error(message);}
template<class F>void rejects(F f){bool threw=false;try{f();}catch(const std::exception&){threw=true;}check(threw,"Expected rejection");}
fr3::CartesianReference::Limits limits(){fr3::CartesianReference::Limits l;
  for(int i=0;i<6;++i){l.upper_velocity[i]=(i<3?.05:.3)/std::sqrt(3.);l.lower_velocity[i]=-l.upper_velocity[i];
    l.max_acceleration[i]=(i<3?.15:.8)/std::sqrt(3.);l.max_jerk[i]=(i<3?1.:4.)/std::sqrt(3.);
    l.lower_position[i]=-3.;l.upper_position[i]=3.;}return l;}
void math_tests(){
  std::array<float,8> row{.5f,.1f,.2f,0,0,0,1,0};
  auto flange=fr3::cartesian_pose_from_row(row);
  auto f=Eigen::Matrix4d::Identity().eval();f(0,3)=.1;f(2,3)=.2;
  f.block<3,3>(0,0)=Eigen::AngleAxisd(.4,Eigen::Vector3d::UnitY()).toRotationMatrix();
  auto ee=fr3::flange_to_ee(flange,fr3::cartesian_array(f));
  check((fr3::cartesian_matrix(ee)-fr3::cartesian_matrix(flange)*f).norm()<1e-12,"Flange/right-tool transform wrong");
  const auto first=fr3::native_initial_pose(ee);check(std::memcmp(first.data(),ee.data(),sizeof(ee))==0,"First native pose changed");
  fr3::CartesianChart chart;chart.reset(ee);
  auto encoded=chart.encode(ee);check((fr3::cartesian_matrix(chart.decode(encoded))-fr3::cartesian_matrix(ee)).norm()<1e-12,"Chart roundtrip wrong");
  row[6]=-1;const auto neg=fr3::flange_to_ee(fr3::cartesian_pose_from_row(row),fr3::cartesian_array(f));
  check((fr3::cartesian_matrix(ee)-fr3::cartesian_matrix(neg)).norm()<1e-12,"q/-q changed pose");
  auto nearpi=fr3::cartesian_matrix(ee);nearpi.block<3,3>(0,0)*=Eigen::AngleAxisd(3.13,Eigen::Vector3d::UnitX()).toRotationMatrix();
  rejects([&]{chart.encode(fr3::cartesian_array(nearpi));});
  row[3]=row[4]=row[5]=row[6]=0;rejects([&]{fr3::cartesian_pose_from_row(row);});
}
void suffix_and_brake(){
  std::array<fr3::CartesianVector,50>targets{};
  for(std::size_t j=0;j<50;++j)targets[j]={.5+.0004*j,.1,.2,0.,0.,.0008*j};
  fr3::CartesianCurve curve;fr3::CartesianVector origin{.49,.1,.2,0,0,0};
  check(fr3::build_cartesian_suffix(curve,targets,50,1./15,.15,origin)==2,"Expired suffix row wrong");
  check(curve.times[0]==.15 && std::abs(curve.times[1]-.2)<1e-12,"Original target timing changed");
  check(curve.positions[1]==targets[2],"Unexpired target averaged");
  rejects([&]{fr3::build_cartesian_suffix(curve,targets,50,1./15,4.,origin);});
  fr3::build_cartesian_suffix(curve,targets,50,1./15,.15,origin);
  fr3::CartesianReference ref;ref.reset(origin);const auto l=limits();
  for(int i=0;i<600;++i)ref.step(curve,.15+i*.001,l);
  const auto before=ref.state();
  targets[3][1]+=.005;
  fr3::build_cartesian_suffix(curve,targets,50,1./15,.75,ref.position());
  const auto after=ref.state();
  check(before.position==after.position && before.velocity==after.velocity && before.acceleration==after.acceleration &&
    before.discrete_velocity==after.discrete_velocity && before.discrete_acceleration==after.discrete_acceleration,"Suffix adoption reset reference");
  for(int i=0;i<500;++i)ref.step(curve,.75+i*.001,l);
  const auto moving=ref.position();
  for(int i=0;i<5000;++i)ref.brake(l);
  for(double v:ref.velocity())check(std::abs(v)<1e-9,"Braking did not stop");
  for(double a:ref.acceleration())check(std::abs(a)<1e-9,"Braking acceleration remains");
  check(std::abs(ref.position()[0]-moving[0])<.02,"Braking travel unexpectedly large");
  for(int i=0;i<12000;++i)ref.step(curve,4.+i*.001,l);
  for(int j=0;j<6;++j)check(std::abs(ref.position()[j]-targets.back()[j])<1e-8,"Stationary final target did not converge");
}
void short_horizon_suffix(){
  std::array<fr3::CartesianVector,fr3::kCartesianMaxRows> targets{};
  for(std::size_t j=0;j<15;++j)targets[j]={.5+.0004*j,.1,.2,0.,0.,.0008*j};
  // Invalid unused capacity must never enter the 15-row curve.
  for(std::size_t j=15;j<targets.size();++j)targets[j].fill(std::numeric_limits<double>::quiet_NaN());
  fr3::CartesianVector origin{.49,.1,.2,0,0,0};fr3::CartesianCurve curve;
  check(fr3::build_cartesian_suffix(curve,targets,15,1./15,.15,origin)==2,"H15 suffix row wrong");
  check(curve.count==14 && curve.positions[curve.count-1]==targets[14],"H15 suffix used storage after last real row");
  check(std::abs(curve.times[curve.count-1]-1.)<1e-12,"H15 suffix duration must be one second");
  check(curve.sample(2.).q==targets[14],"H15 endpoint sampled unused storage");
  check(fr3::build_cartesian_suffix(curve,targets,15,1./15,.999,origin)==14 && curve.count==2,
    "Last H15 row expired prematurely");
  check(fr3::build_cartesian_suffix(curve,targets,15,1./15,std::nextafter(1.,0.),origin)==14,
    "H15 suffix expired before its exact deadline");
  rejects([&]{fr3::build_cartesian_suffix(curve,targets,15,1./15,1.,origin);});
  rejects([&]{fr3::build_cartesian_suffix(curve,targets,16,1./15,0.,origin);});
  fr3::build_cartesian_suffix(curve,targets,15,1./15,.15,origin);
  fr3::CartesianReference ref;ref.reset(origin);const auto l=limits();
  for(int i=0;i<8000;++i)ref.step(curve,.15+i*.001,l);
  for(std::size_t j=0;j<6;++j)check(std::abs(ref.position()[j]-targets[14][j])<1e-8,"H15 terminal reference did not converge");
  for(int i=0;i<5000;++i)ref.brake(l);
  for(double v:ref.velocity())check(std::abs(v)<1e-9,"H15 stop did not brake");
}
void expiry_brake_and_resume(){
  const double dt=1./15;const auto l=limits();
  for(const auto rows:fr3::kCartesianSupportedHorizons){
    const double expiry=rows*dt;
    check(!fr3::cartesian_horizon_expired(rows,dt,std::nextafter(expiry,0.)),"Horizon expired before deadline");
    check(fr3::cartesian_horizon_expired(rows,dt,expiry),"Horizon remained live at deadline");
    check(fr3::cartesian_horizon_expired(rows,dt,expiry+.001),"Horizon remained live after deadline");
    check(fr3::cartesian_completed_rows(rows,dt,0.)==0,"Initial completed row wrong");
    check(fr3::cartesian_completed_rows(rows,dt,expiry-.001)==rows-1,"Last row not addressable");
    check(fr3::cartesian_completed_rows(rows,dt,expiry)==rows,"Expired row not capped to true horizon");
    check(fr3::cartesian_completed_rows(rows,dt,expiry+10.)==rows,"Expired row exceeded true horizon");
    fr3::CartesianReference ref;fr3::CartesianVector origin{.49,.1,.2,0,0,0};ref.reset(origin);
    std::array<fr3::CartesianVector,fr3::kCartesianMaxRows>targets{};
    for(std::size_t j=0;j<rows;++j)targets[j]={origin[0]+.001*(j+1),.1,.2,0,0,0};
    fr3::CartesianCurve curve;fr3::build_cartesian_suffix(curve,targets,rows,dt,0.,origin);
    for(int tick=0;tick<static_cast<int>(expiry*1000)+5000;++tick){
      const double elapsed=tick*.001;
      // The production servo checks this helper before any ref.step/row dispatch.
      if(fr3::cartesian_horizon_expired(rows,dt,elapsed))ref.brake(l);
      else ref.step(curve,elapsed,l);
    }
    for(double v:ref.velocity())check(std::abs(v)<1e-9,"Expired horizon did not brake to rest");
    for(double a:ref.acceleration())check(std::abs(a)<1e-9,"Expired horizon left acceleration");
    const auto stopped=ref.state();
    for(std::size_t j=0;j<rows;++j)targets[j]={stopped.position[0]-.001,.1,.2,0,0,0};
    fr3::build_cartesian_suffix(curve,targets,rows,dt,0.,ref.position());
    check(ref.state().position==stopped.position && ref.state().velocity==stopped.velocity &&
      ref.state().acceleration==stopped.acceleration,"Fresh suffix reset state after expiry braking");
    for(int tick=0;tick<200;++tick)ref.step(curve,tick*.001,l);
    check(ref.position()[0]<stopped.position[0]-1e-6,"Fresh horizon failed to resume after expiry");
  }
}
struct PacketSpec {
  std::string space="absolute_cartesian_pose",frame="fr3_link8";
  std::vector<int> shape{50,8};std::size_t payload_values=50*8;
  double dt=1./15,capture=1.,start=1.;bool stop=false;float quat_w=1.;
  int bad_row=-1,bad_column=0;float bad_value=0.;
};
std::string packet(const PacketSpec& spec=PacketSpec{}){
  msgpack::sbuffer buf;msgpack::packer<msgpack::sbuffer>p(buf);p.pack_map(13);
  p.pack("action_space");p.pack(spec.space);p.pack("pose_kind");p.pack("nominal_model_base_to_flange_fk");
  p.pack("base_frame");p.pack("fr3_link0");p.pack("target_frame");p.pack(spec.frame);
  p.pack("position_units");p.pack("m");p.pack("orientation");p.pack("quaternion_xyzw");
  p.pack("actions_shape");p.pack(spec.shape);
  std::array<std::array<float,8>,fr3::kCartesianMaxRows>a{};
  for(std::size_t j=0;j<a.size();++j)a[j]={.5f+.001f*j,.1f,.2f,0,0,0,spec.quat_w,.5f};
  if(spec.bad_row>=0)a.at(spec.bad_row).at(spec.bad_column)=spec.bad_value;
  check(spec.payload_values<=50*8,"Test packet payload exceeds storage");
  p.pack("actions");fr3::pack_bin(p,a.front().data(),spec.payload_values);
  p.pack("capture_ts");p.pack(spec.capture);p.pack("trajectory_start_ts");p.pack(spec.start);
  p.pack("policy_dt");p.pack(spec.dt);p.pack("action_id");p.pack(42);p.pack("stop_requested");p.pack(spec.stop);
  return {buf.data(),buf.size()};
}
void protocol_tests(){
  const auto parse=[](const std::string& p){return fr3::unpack_cartesian_chunk(p.data(),p.size());};
  for(const auto rows:fr3::kCartesianSupportedHorizons){
    PacketSpec spec;spec.shape={static_cast<int>(rows),8};spec.payload_values=rows*8;
    const auto good=parse(packet(spec));
    check(good.rows==rows && good.action_id==42 && good.actions[rows-1][6]==1.,"Native protocol horizon decode incorrect");
    check(good.actions[rows-1][0]==.5f+.001f*(rows-1),"Native protocol lost final real row");
    if(rows<fr3::kCartesianMaxRows)check(good.actions[rows][6]==0.,"H15 payload was padded with a fake valid pose");
    spec.stop=true;const auto stop=parse(packet(spec));
    check(stop.stop_requested && stop.rows==rows && stop.capture_ts==1.,"Typed stop changed its horizon/clock");
    for(const std::size_t values:{rows*8-1,rows*8-8}){
      spec.payload_values=values;rejects([&]{parse(packet(spec));});}
    spec.payload_values=rows*8;spec.stop=false;spec.bad_row=rows-1;
    for(const float invalid:{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}){
      for(int column=0;column<8;++column){spec.bad_column=column;spec.bad_value=invalid;rejects([&]{parse(packet(spec));});}}
    spec.bad_row=-1;spec.quat_w=1.1;rejects([&]{parse(packet(spec));});
    spec.quat_w=1.;spec.bad_row=rows-1;spec.bad_column=7;spec.bad_value=1.1;
    rejects([&]{parse(packet(spec));});
  }
  PacketSpec spec;spec.space="joint_position";rejects([&]{parse(packet(spec));});
  spec=PacketSpec{};spec.frame="fr3_hand_tcp";rejects([&]{parse(packet(spec));});
  spec=PacketSpec{};spec.dt=1./30;rejects([&]{parse(packet(spec));});
  spec=PacketSpec{};
  for(const auto& shape:std::vector<std::vector<int>>{{},{15},{15,8,1},{15,7},{-15,8},{0,8},{14,8},{16,8},{49,8},{51,8}}){
    spec.shape=shape;rejects([&]{parse(packet(spec));});}
  spec=PacketSpec{};spec.shape={15,8};rejects([&]{parse(packet(spec));}); // 50-row bytes with H15 shape.
  spec=PacketSpec{};spec.payload_values=15*8;rejects([&]{parse(packet(spec));}); // 15-row bytes with H50 shape.
  auto broken=packet();broken.pop_back();rejects([&]{parse(broken);});
}
void fixture(const std::string& path){
  std::ifstream file(path);if(!file)throw std::runtime_error("Cannot open fixture");
  std::array<std::array<float,8>,fr3::kCartesianMaxRows>rows{};std::string line;std::size_t count=0;
  while(std::getline(file,line)){
    if(count==rows.size())throw std::runtime_error("Too many model rows");
    std::replace(line.begin(),line.end(),',',' ');std::istringstream input(line);
    for(auto&x:rows[count])if(!(input>>x))throw std::runtime_error("Invalid model fixture");
    std::string extra;if(input>>extra)throw std::runtime_error("Extra model fixture column");++count;}
  if(!fr3::supported_cartesian_horizon(count))throw std::runtime_error("Model fixture must have exactly 15 or 50 rows");
  auto tool=Eigen::Matrix4d::Identity().eval();tool(2,3)=.2;
  const auto ft=fr3::cartesian_array(tool),seed=fr3::flange_to_ee(fr3::cartesian_pose_from_row(rows[0]),ft);
  fr3::CartesianChart chart;chart.reset(seed);fr3::CartesianReference ref;ref.reset(chart.encode(seed));
  std::array<fr3::CartesianVector,50>targets{};
  for(std::size_t i=0;i<count;++i)targets[i]=chart.encode(fr3::flange_to_ee(fr3::cartesian_pose_from_row(rows[i]),ft));
  fr3::CartesianCurve curve;fr3::build_cartesian_suffix(curve,targets,count,1./15,.15,ref.position());const auto l=limits();
  double maximum_rotation=0;
  for(int i=0;i<14000;++i){ref.step(curve,.15+i*.001,l);const auto ee=chart.decode(ref.position());fr3::validate_cartesian_transform(ee);
    const Eigen::Vector3d r(ref.position()[3],ref.position()[4],ref.position()[5]);maximum_rotation=std::max(maximum_rotation,r.norm());}
  for(int j=0;j<6;++j)check(std::abs(ref.position()[j]-targets[count-1][j])<1e-7,"Model final reference failed convergence");
  std::cout<<"{\"status\":\"passed\",\"model_rows\":"<<count<<",\"first_unexpired_row\":2,\"maximum_rotation_chart_norm_rad\":"
    <<maximum_rotation<<",\"robot_connections\":0,\"robot_actions_sent\":0}\n";
}
}
int main(int argc,char**argv){try{
  if(argc==3 && std::string(argv[1])=="--fixture"){fixture(argv[2]);return 0;}
  math_tests();suffix_and_brake();short_horizon_suffix();expiry_brake_and_resume();protocol_tests();std::cout<<"Cartesian native frame/chart/suffix/continuity/expiry/brake/resume/convergence/protocol H15/H50 checks passed\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
