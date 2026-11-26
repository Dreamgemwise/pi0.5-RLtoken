#pragma once
#include "cartesian_protocol.hpp"
#include <limits>

namespace fr3 {
enum class RltOwner : std::uint8_t { Hold, Policy, Human };
enum class RltKind : std::uint8_t { Handoff, Policy, Teleop, Heartbeat, Stop, Reset };
enum class RltGripperIntent : std::uint8_t { Hold, Open, Close };
inline const char* rlt_gripper_intent_name(RltGripperIntent x) noexcept {
  return x==RltGripperIntent::Open?"open":x==RltGripperIntent::Close?"close":"hold";
}
inline bool rlt_gripper_intent_changes(RltGripperIntent intent,bool known,bool closed) noexcept {
  return intent!=RltGripperIntent::Hold && (!known || (intent==RltGripperIntent::Close)!=closed);
}
inline const char* rlt_owner_name(RltOwner x) noexcept {
  return x==RltOwner::Policy?"policy":x==RltOwner::Human?"human":"hold";
}
inline RltOwner rlt_parse_owner(const std::string& s) {
  if(s=="hold")return RltOwner::Hold;
  if(s=="policy")return RltOwner::Policy;
  if(s=="human")return RltOwner::Human;
  throw std::invalid_argument("Unknown RLT owner");
}
struct RltEnvelope {
  RltKind kind=RltKind::Heartbeat;
  RltOwner owner=RltOwner::Hold;
  RltGripperIntent gripper_intent=RltGripperIntent::Hold;
  std::uint64_t session=0,epoch=0,id=0,planner_recovery_ack=0;
  double sent=0,lease=.25;
  std::array<float,8>pose{};
  CartesianChunk chunk{};
};
inline std::uint64_t rlt_positive(const msgpack::object& o) {
  if(o.type!=msgpack::type::POSITIVE_INTEGER || o.as<std::uint64_t>()==0)
    throw std::invalid_argument("RLT IDs must be positive uint64");
  return o.as<std::uint64_t>();
}
inline RltEnvelope unpack_rlt_envelope(const char* data,std::size_t size) {
  const auto handle=msgpack::unpack(data,size);const auto& o=handle.get();
  if(require_key(o,"version").as<std::string>()!="fr3_base40k_chunk_rlt_v2")
    throw std::invalid_argument("RLT protocol version mismatch");
  RltEnvelope r;
  r.session=rlt_positive(require_key(o,"session_id"));r.epoch=rlt_positive(require_key(o,"epoch"));
  r.id=rlt_positive(require_key(o,"command_id"));r.sent=require_key(o,"sent_ts").as<double>();
  r.owner=rlt_parse_owner(require_key(o,"owner").as<std::string>());
  const auto k=require_key(o,"kind").as<std::string>();
  if(k=="handoff")r.kind=RltKind::Handoff;else if(k=="policy")r.kind=RltKind::Policy;
  else if(k=="teleop")r.kind=RltKind::Teleop;else if(k=="heartbeat")r.kind=RltKind::Heartbeat;
  else if(k=="stop")r.kind=RltKind::Stop;else if(k=="reset")r.kind=RltKind::Reset;
  else throw std::invalid_argument("Unknown RLT command kind");
  if(!std::isfinite(r.sent) || r.sent<=0)throw std::invalid_argument("Invalid RLT timestamp");
  if(r.kind==RltKind::Reset){
    if(r.owner!=RltOwner::Hold || require_key(o,"target_id").as<std::string>()!="insert_123eps_episode109_start_v1")
      throw std::invalid_argument("Reset requires hold ownership and the fixed insert dataset profile");
  }
  if(r.kind==RltKind::Handoff){r.lease=require_key(o,"lease_sec").as<double>();
    if(!std::isfinite(r.lease) || r.lease<.05 || r.lease>.25)throw std::invalid_argument("Invalid RLT lease");
    const auto& ack=require_key(o,"planner_recovery_ack");
    if(ack.type!=msgpack::type::POSITIVE_INTEGER)throw std::invalid_argument("Invalid planner recovery acknowledgement");
    r.planner_recovery_ack=ack.as<std::uint64_t>();}
  if(r.kind==RltKind::Policy){
    if(r.owner!=RltOwner::Policy)throw std::invalid_argument("Policy owner mismatch");
    msgpack::sbuffer b;msgpack::pack(b,require_key(o,"chunk"));
    r.chunk=unpack_cartesian_chunk(b.data(),b.size());
    if(r.chunk.action_id!=r.id || r.chunk.stop_requested)
      throw std::invalid_argument("RLT policy chunk ID/stop mismatch");
  }
  if(r.kind==RltKind::Teleop){
    if(r.owner!=RltOwner::Human)throw std::invalid_argument("Teleop owner mismatch");
    const auto intent=require_key(o,"gripper_intent").as<std::string>();
    if(intent=="hold")r.gripper_intent=RltGripperIntent::Hold;
    else if(intent=="open")r.gripper_intent=RltGripperIntent::Open;
    else if(intent=="close")r.gripper_intent=RltGripperIntent::Close;
    else throw std::invalid_argument("Unknown teleop gripper intent");
    const auto& a=require_key(o,"pose");
    if(a.type!=msgpack::type::ARRAY || a.via.array.size!=8)throw std::invalid_argument("Teleop pose requires 8 values");
    for(std::size_t i=0;i<8;++i){r.pose[i]=a.via.array.ptr[i].as<float>();
      if(!std::isfinite(r.pose[i]))throw std::invalid_argument("Nonfinite teleop pose");}
    cartesian_pose_from_row(r.pose);
    double n=0;for(std::size_t i=3;i<7;++i)n+=r.pose[i]*r.pose[i];
    if(std::abs(std::sqrt(n)-1.)>1e-5 || r.pose[7]<0 || r.pose[7]>1)
      throw std::invalid_argument("Teleop quaternion/gripper contract mismatch");
  }
  return r;
}

// Sole servo-owned state. Pure bounded operations: no allocation, locks or I/O.
// Packet structural checks run on receiver. Clock freshness is checked again
// here so a command delayed in a mailbox cannot revive an expired lease.
class RltControl {
 public:
  bool expire(double steady) noexcept {
    if(session_ && !stop_ && live_ && steady>deadline_){
      live_=false;owner_=RltOwner::Hold;planner_hold_=false;
      if(epoch_==std::numeric_limits<std::uint64_t>::max())stop_=true;else ++epoch_;
      return true;}
    return false;
  }
  bool apply(const RltEnvelope& c,double wall,double steady) noexcept {
    expire(steady);
    if(stop_ || !std::isfinite(wall) || wall-c.sent<-.1 || wall-c.sent>.25 ||
       (session_ && c.session!=session_) || (c.id<=last_id_ && c.kind!=RltKind::Stop))return reject(c.id);
    if(c.kind==RltKind::Handoff){
      // Even a future-epoch handoff queued before the solver failure cannot
      // resume motion: the client must have observed this recovery counter.
      if((!session_ && c.owner!=RltOwner::Hold) || c.epoch<=epoch_ ||
         c.planner_recovery_ack!=planner_recoveries_)return reject(c.id);
      session_=c.session;epoch_=c.epoch;owner_=c.owner;lease_=c.lease;live_=true;planner_hold_=false;
    }else{
      if(!session_ || c.epoch!=epoch_ || c.owner!=owner_ || (!live_ && c.kind!=RltKind::Stop))return reject(c.id);
      if(c.kind==RltKind::Policy && owner_!=RltOwner::Policy)return reject(c.id);
      if(c.kind==RltKind::Teleop && owner_!=RltOwner::Human)return reject(c.id);
      if(c.kind==RltKind::Reset && owner_!=RltOwner::Hold)return reject(c.id);
      if(c.kind==RltKind::Stop){stop_=true;owner_=RltOwner::Hold;live_=false;planner_hold_=false;}
    }
    // A correctly owned stop cannot be swallowed by a newer heartbeat ID.
    last_id_=std::max(last_id_,c.id);deadline_=steady+lease_;return true;
  }
  // A verified planner synchronization failure revokes every old motion
  // packet but leaves the process, telemetry and collection alive. Only a
  // subsequent explicit handoff can resume; heartbeats just maintain hold.
  bool planner_recovery(double steady,int error_code) noexcept {
    if(!session_ || stop_ || !live_ || !std::isfinite(steady) || error_code!=-111)return false;
    if(epoch_==std::numeric_limits<std::uint64_t>::max() ||
       planner_recoveries_==std::numeric_limits<std::uint64_t>::max()) {fault();return false;}
    ++epoch_;++planner_recoveries_;planner_error_=error_code;
    owner_=RltOwner::Hold;planner_hold_=true;deadline_=steady+lease_;return true;
  }
  void fault() noexcept {stop_=true;owner_=RltOwner::Hold;live_=false;planner_hold_=false;}
  void rejected(std::uint64_t id) noexcept {reject(id);}
  std::uint64_t session()const noexcept{return session_;}
  std::uint64_t epoch()const noexcept{return epoch_;}
  std::uint64_t last_id()const noexcept{return last_id_;}
  std::uint64_t rejected_count()const noexcept{return rejected_;}
  std::uint64_t last_rejected_id()const noexcept{return last_rejected_;}
  RltOwner owner()const noexcept{return owner_;}
  bool fresh()const noexcept{return live_;}
  bool stopped()const noexcept{return stop_;}
  bool planner_recovery_hold()const noexcept{return planner_hold_;}
  std::uint64_t planner_recovery_count()const noexcept{return planner_recoveries_;}
  int planner_last_error_code()const noexcept{return planner_error_;}
 private:
  bool reject(std::uint64_t id) noexcept {++rejected_;last_rejected_=id;return false;}
  std::uint64_t session_=0,epoch_=0,last_id_=0,rejected_=0,last_rejected_=0;
  RltOwner owner_=RltOwner::Hold;
  double lease_=.25,deadline_=0;
  bool live_=false,stop_=false,planner_hold_=false;
  std::uint64_t planner_recoveries_=0;
  int planner_error_=0;
};
} // namespace fr3
