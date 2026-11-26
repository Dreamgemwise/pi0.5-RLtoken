#pragma once
#include "common.hpp"
#include "cartesian_pose_math.hpp"

namespace fr3 {
struct CartesianChunk {
  std::array<std::array<float,8>,kCartesianMaxRows> actions{};
  std::size_t rows=0;
  double capture_ts=0.,start_ts=0.,policy_dt=1./15,accepted_ts=0.;
  std::uint64_t action_id=0,seq=0;
  bool stop_requested=false;
};
inline CartesianChunk unpack_cartesian_chunk(const char* data,std::size_t size) {
  const auto handle=msgpack::unpack(data,size);const auto& obj=handle.get();
  for(const auto& p:std::array<std::pair<const char*,const char*>,6>{{
      {"action_space","absolute_cartesian_pose"},{"pose_kind","nominal_model_base_to_flange_fk"},
      {"base_frame","fr3_link0"},{"target_frame","fr3_link8"},{"position_units","m"},
      {"orientation","quaternion_xyzw"}}}) {
    if(require_key(obj,p.first).as<std::string>()!=p.second)
      throw std::invalid_argument(std::string("Cartesian packet contract mismatch: ")+p.first);
  }
  if(require_key(obj,"chunk_clock").as<std::string>()!="adoption")
    throw std::invalid_argument("RLT C10 requires adoption clock");
  const auto& shape=require_key(obj,"actions_shape");
  if(shape.type!=msgpack::type::ARRAY || shape.via.array.size!=2 ||
     shape.via.array.ptr[0].type!=msgpack::type::POSITIVE_INTEGER ||
     shape.via.array.ptr[1].type!=msgpack::type::POSITIVE_INTEGER ||
     shape.via.array.ptr[1].as<int>()!=8)
    throw std::invalid_argument("Base40k RLT C10 packet requires shape [10,8]");
  CartesianChunk result;
  result.rows=shape.via.array.ptr[0].as<std::size_t>();
  if(!supported_cartesian_horizon(result.rows))
    throw std::invalid_argument("Base40k RLT C10 packet requires shape [10,8]");
  result.capture_ts=require_key(obj,"capture_ts").as<double>();
  result.start_ts=require_key(obj,"trajectory_start_ts").as<double>();
  result.policy_dt=require_key(obj,"policy_dt").as<double>();
  result.action_id=require_key(obj,"action_id").as<std::uint64_t>();
  if(const auto* stop=map_find(obj,"stop_requested"))result.stop_requested=stop->as<bool>();
  if(!std::isfinite(result.capture_ts) || result.capture_ts<=0 || !std::isfinite(result.start_ts) ||
     std::abs(result.start_ts-result.capture_ts)>1e-6 || !std::isfinite(result.policy_dt) ||
     std::abs(result.policy_dt-1./15)>1e-8 || !result.action_id)
    throw std::invalid_argument("Invalid Cartesian action clock or ID");
  const auto [ptr,bytes]=require_bin(obj,"actions");
  if(bytes!=result.rows*8*sizeof(float))throw std::invalid_argument("Invalid Cartesian action byte length");
  std::memcpy(result.actions.data(),ptr,bytes);
  // Even a stop has a typed payload, but its pose is never used as a target.
  for(std::size_t j=0;j<result.rows;++j){const auto& row=result.actions[j];cartesian_pose_from_row(row);
    const double norm=std::sqrt(row[3]*row[3]+row[4]*row[4]+row[5]*row[5]+row[6]*row[6]);
    if(std::abs(norm-1.)>1e-5)throw std::invalid_argument("Cartesian wire quaternion must be normalized");
    if(row[7]<0 || row[7]>1)throw std::invalid_argument("Invalid Cartesian closed fraction");}
  return result;
}
} // namespace fr3
