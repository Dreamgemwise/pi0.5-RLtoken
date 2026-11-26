#define main rlt_server_program_main
#include "../src/cartesian_rlt_robot_server.cpp"
#undef main
#include <iostream>
void require(bool x,const char* message){if(!x)throw std::runtime_error(message);}
int main(int argc,char** argv){try{
  if(argc==2){std::ifstream input(argv[1],std::ios::binary);
    if(!input)throw std::runtime_error("Cannot read offline fixture");
    const std::string payload((std::istreambuf_iterator<char>(input)),std::istreambuf_iterator<char>());
    const auto e=fr3::unpack_rlt_envelope(payload.data(),payload.size());
    std::cout<<"{\"robot_connection_created\":false,\"session_id\":"<<e.session<<",\"epoch\":"<<e.epoch
      <<",\"command_id\":"<<e.id<<",\"owner\":\""<<fr3::rlt_owner_name(e.owner)<<"\",\"rows\":"<<e.chunk.rows<<"}\n";
    return 0;}
  // The included production packer is inspected, without constructing Server/Robot.
  Sample s;s.measured=s.generated=s.target_ee=s.flange_ee=fr3::cartesian_array(Eigen::Matrix4d::Identity());
  s.target_ee[14]=.2;s.target_gripper=.8;
  const auto bytes=pack_state(s);const auto handle=msgpack::unpack(bytes.data(),bytes.size());const auto& o=handle.get();
  const auto& status=fr3::require_key(o,"execution_status");const auto& control=fr3::require_key(status,"rlt_control");
  require(status.via.map.size==21,"execution status map count");
  require(fr3::require_key(status,"first_row").as<std::size_t>()==0,"initial first row exported explicitly");
  require(control.via.map.size==31,"control map count");
  require(!fr3::require_key(control,"planner_recovery_hold").as<bool>(),"initial planner recovery hold false");
  require(fr3::require_key(control,"planner_recovery_count").as<std::uint64_t>()==0,"initial planner recovery count");
  require(fr3::require_key(control,"planner_last_error_code").as<int>()==0,"initial planner error code");
  require(fr3::require_key(control,"version").as<std::string>()=="fr3_base40k_chunk_rlt_v2","state version");
  const auto target=fr3::require_key(control,"target_pose_flange").as<std::array<float,8>>();
  require(std::abs(target[2]-.2)<1e-7 && std::abs(target[7]-.8)<1e-7,"actual target telemetry");
  require(fr3::require_key(control,"reset_supported").as<bool>(),"reset feature advertised");
  require(fr3::require_key(control,"reset_state").as<std::string>()=="idle","initial reset idle");
  require(fr3::require_key(control,"reset_execution_mode").as<std::string>()=="CartesianPose+CartesianImpedance","normal policy mode retained");
  s.reset.state=fr3::ResetState::Returning;s.reset.command_id=55;
  const auto reset_bytes=pack_state(s);const auto reset_handle=msgpack::unpack(reset_bytes.data(),reset_bytes.size());
  const auto& reset_control=fr3::require_key(fr3::require_key(reset_handle.get(),"execution_status"),"rlt_control");
  require(fr3::require_key(reset_control,"reset_execution_mode").as<std::string>()=="JointPositions+JointImpedance","temporary reset control mode explicit");
  s.reset=fr3::ResetStatus{};
  // Preserve the actual sampled prefix in telemetry; the Python C10 runtime
  // must reject a nonzero prefix instead of silently defaulting it to zero.
  s.first_row=3;
  const auto prefix_bytes=pack_state(s);const auto prefix_handle=msgpack::unpack(prefix_bytes.data(),prefix_bytes.size());
  require(fr3::require_key(fr3::require_key(prefix_handle.get(),"execution_status"),"first_row").as<std::size_t>()==3,
    "sampled first row is serialized without substitution");
  s.first_row=0;
  // Reset packets are dataset-profile commands, never arbitrary joint goals.
  for(int variant=0;variant<4;++variant){
    msgpack::sbuffer payload;msgpack::packer<msgpack::sbuffer> out(payload);out.pack_map(8);
    out.pack("version");out.pack(variant==3?"fr3_rlt_v1":"fr3_base40k_chunk_rlt_v2");
    out.pack("kind");out.pack("reset");out.pack("session_id");out.pack(123);
    out.pack("epoch");out.pack(2);out.pack("command_id");out.pack(7);out.pack("sent_ts");out.pack(100.);
    out.pack("owner");out.pack(variant==1?"policy":"hold");
    out.pack("target_id");out.pack(variant==2?"other_task_start":fr3::kInsertResetTargetId);
    bool accepted=false;
    try{const auto reset=fr3::unpack_rlt_envelope(payload.data(),payload.size());accepted=reset.kind==fr3::RltKind::Reset;}
    catch(const std::invalid_argument&){}
    require(accepted==(variant==0),"reset parser validates owner/profile/protocol");
  }
  // Tool lever arm is removed exactly when reporting nominal flange targets.
  s.flange_ee[14]=.1034;
  const auto tool_bytes=pack_state(s);const auto tool_handle=msgpack::unpack(tool_bytes.data(),tool_bytes.size());
  const auto& tool_control=fr3::require_key(fr3::require_key(tool_handle.get(),"execution_status"),"rlt_control");
  const auto tool_target=fr3::require_key(tool_control,"target_pose_flange").as<std::array<float,8>>();
  require(std::abs(tool_target[2]-(.2-.1034))<1e-7,"F_T_EE removed from target telemetry");
  // Recovery feedback is produced by the real packet serializer, without
  // constructing a Robot. A new epoch stays live in hold and is not a fault.
  fr3::RltEnvelope claim;claim.session=123;claim.epoch=1;claim.id=1;claim.sent=100.;
  claim.kind=fr3::RltKind::Handoff;claim.owner=fr3::RltOwner::Hold;
  require(s.control.apply(claim,100.,0.),"recovery serializer claim");
  claim.epoch=2;claim.id=2;claim.owner=fr3::RltOwner::Human;
  require(s.control.apply(claim,100.,.01),"recovery serializer manual owner");
  require(s.control.planner_recovery(.02,-111),"recovery serializer transition");s.braking=true;
  const auto recovery_bytes=pack_state(s);const auto recovery_handle=msgpack::unpack(recovery_bytes.data(),recovery_bytes.size());
  const auto& recovery_control=fr3::require_key(fr3::require_key(recovery_handle.get(),"execution_status"),"rlt_control");
  require(fr3::require_key(recovery_control,"planner_recovery_hold").as<bool>(),"serialized protected hold");
  require(fr3::require_key(recovery_control,"planner_recovery_count").as<int>()==1,"serialized recovery counter");
  require(fr3::require_key(recovery_control,"planner_last_error_code").as<int>()==-111,"serialized recovery cause");
  require(fr3::require_key(recovery_control,"epoch").as<int>()==3 &&
          fr3::require_key(recovery_control,"owner").as<std::string>()=="hold" &&
          fr3::require_key(recovery_control,"lease_fresh").as<bool>() &&
          !fr3::require_key(recovery_control,"stop_latched").as<bool>(),"serialized live recoverable ownership");
  // Real parser rejects malformed protocol/IDs/teleop quaternion and accepts a typed pose.
  for(int trial=0;trial<6;++trial){msgpack::sbuffer b;msgpack::packer<msgpack::sbuffer> p(b);p.pack_map(9);
    p.pack("version");p.pack(trial==1?"fr3_rlt_v1":"fr3_base40k_chunk_rlt_v2");p.pack("kind");p.pack("teleop");
    p.pack("session_id");if(trial==2)p.pack(true);else p.pack(123);
    p.pack("epoch");p.pack(1);p.pack("command_id");p.pack(2);p.pack("sent_ts");p.pack(100.);
    p.pack("owner");p.pack("human");p.pack("gripper_intent");p.pack(trial==5?"invalid":"hold");p.pack("pose");
    std::array<float,8>pose{.5,.1,.2,0,0,0,1,0};if(trial==3)pose[6]=0;if(trial==4)pose[7]=2;p.pack(pose);
    bool accepted=false;try{const auto e=fr3::unpack_rlt_envelope(b.data(),b.size());accepted=e.id==2;}catch(const std::exception&){}
    require(accepted==(trial==0),"packet structural checks");}
  // Parse a complete C10 nested policy packet using the production parser.
  msgpack::sbuffer chunk;msgpack::packer<msgpack::sbuffer> p(chunk);p.pack_map(14);
  for(const auto& item:std::array<std::pair<const char*,const char*>,6>{{
      {"action_space","absolute_cartesian_pose"},{"pose_kind","nominal_model_base_to_flange_fk"},
      {"base_frame","fr3_link0"},{"target_frame","fr3_link8"},{"position_units","m"},{"orientation","quaternion_xyzw"}}}){
    p.pack(item.first);p.pack(item.second);}
  p.pack("actions_shape");p.pack(std::array<int,2>{10,8});p.pack("capture_ts");p.pack(100.);
  p.pack("trajectory_start_ts");p.pack(100.);p.pack("policy_dt");p.pack(1./15);p.pack("action_id");p.pack(42);
  p.pack("stop_requested");p.pack(false);p.pack("chunk_clock");p.pack("adoption");
  std::array<std::array<float,8>,10> actions{};for(auto& a:actions)a={.5,.1,.2,0,0,0,1,.9};
  p.pack("actions");p.pack_bin(sizeof(actions));p.pack_bin_body(reinterpret_cast<const char*>(actions.data()),sizeof(actions));
  const auto chunk_handle=msgpack::unpack(chunk.data(),chunk.size());msgpack::sbuffer wrap;msgpack::packer<msgpack::sbuffer> q(wrap);q.pack_map(8);
  q.pack("version");q.pack("fr3_base40k_chunk_rlt_v2");q.pack("kind");q.pack("policy");q.pack("session_id");q.pack(123);
  q.pack("epoch");q.pack(2);q.pack("command_id");q.pack(42);q.pack("sent_ts");q.pack(100.);
  q.pack("owner");q.pack("policy");q.pack("chunk");q.pack(chunk_handle.get());
  const auto nested=fr3::unpack_rlt_envelope(wrap.data(),wrap.size());
  require(nested.chunk.rows==10 && nested.chunk.action_id==42 && std::abs(nested.chunk.actions[9][7]-.9)<1e-6,"native C10 nested payload retained");
  // A structurally valid old DROID H15 proposal must fail on the Base-only
  // horizon contract before any payload is used or robot object constructed.
  const auto& shape=fr3::require_key(chunk_handle.get(),"actions_shape");
  shape.via.array.ptr[0]=msgpack::object(15);
  msgpack::sbuffer old_chunk;msgpack::pack(old_chunk,chunk_handle.get());
  bool rejected_h15=false;
  try{fr3::unpack_cartesian_chunk(old_chunk.data(),old_chunk.size());}
  catch(const std::invalid_argument& e){rejected_h15=std::string(e.what()).find("C10")!=std::string::npos;}
  require(rejected_h15,"Base-only parser rejects old DROID H15 horizon explicitly");
  // The C10 parser rejects the historical H50 shape and an absent/incorrect clock.
  shape.via.array.ptr[0]=msgpack::object(50);
  msgpack::sbuffer h50;msgpack::pack(h50,chunk_handle.get());
  bool rejected_h50=false;try{fr3::unpack_cartesian_chunk(h50.data(),h50.size());}catch(const std::exception&){rejected_h50=true;}
  require(rejected_h50,"historical H50 payload refused by C10 controller");
  shape.via.array.ptr[0]=msgpack::object(10);
  auto& clock=const_cast<msgpack::object&>(fr3::require_key(chunk_handle.get(),"chunk_clock"));
  clock=msgpack::object(true);
  msgpack::sbuffer bad_clock;msgpack::pack(bad_clock,chunk_handle.get());
  bool rejected_clock=false;try{fr3::unpack_cartesian_chunk(bad_clock.data(),bad_clock.size());}catch(const std::exception&){rejected_clock=true;}
  require(rejected_clock,"clock must be a typed adoption string");
  // Serialize all fields except chunk_clock to ensure absence is refused.
  msgpack::sbuffer missing;msgpack::packer<msgpack::sbuffer> no_clock(missing);no_clock.pack_map(13);
  for(std::size_t i=0;i<chunk_handle.get().via.map.size;++i){const auto& kv=chunk_handle.get().via.map.ptr[i];
    if(kv.key.as<std::string>()=="chunk_clock")continue;no_clock.pack(kv.key);no_clock.pack(kv.val);}
  bool missing_rejected=false;try{fr3::unpack_cartesian_chunk(missing.data(),missing.size());}catch(const std::exception&){missing_rejected=true;}
  require(missing_rejected,"adoption clock is mandatory");
  // The production adoption helper ignores inference transport age, preserving
  // the real observation stamp while scheduling every row from zero.
  Command adopted;adopted.rows=10;adopted.dt=1./15;adopted.capture=100.;adopted.start=100.;
  adopted.seq=7;adopted.id=42;adopted.envelope.kind=fr3::RltKind::Policy;
  fr3::CartesianVector origin{.5,.1,.2,0,0,0};
  for(std::size_t i=0;i<10;++i){adopted.targets[i]=origin;adopted.targets[i][0]+=.0001*(i+1);}
  fr3::CartesianCurve adopted_curve;
  const auto first=adopt_policy_chunk(adopted,adopted_curve,origin,100.230);
  require(first==0 && adopted.start==100.230 && adopted.capture==100.,"adoption never rewrites observation or skips prefix");
  require(adopted_curve.count==11 && adopted_curve.times[0]==0.,"anchor plus all ten targets scheduled");
  for(std::size_t i=0;i<10;++i){
    require(std::abs(adopted_curve.times[i+1]-(i+1)/15.)<1e-12,"every row follows original 15Hz clock");
    require(fr3::cartesian_completed_rows(10,1./15,i/15.)==i,"each due row accounted");}
  require(!policy_slot_available(adopted,9) && policy_slot_available(adopted,10),"new policy cannot replace unfinished chunk");
  require(fr3::cartesian_completed_rows(10,1./15,10./15)==10,"all ten rows consumed at deadline");
  s.id=42;s.row=s.total_rows=10;s.adoption=100.230;s.completion_stamp=100.230+10./15;
  s.chunk_completion=ChunkCompletion::HorizonConsumed;s.braking=true;
  const auto completed_bytes=pack_state(s);const auto completed_h=msgpack::unpack(completed_bytes.data(),completed_bytes.size());
  const auto& completed_status=fr3::require_key(completed_h.get(),"execution_status");
  const auto& completion=fr3::require_key(completed_status,"rlt_control");
  require(fr3::require_key(completed_status,"completed_rows").as<int>()==10,"completion rows ack retained");
  require(fr3::require_key(completed_status,"first_row").as<int>()==0,"completion retains full zero-based prefix");
  require(fr3::require_key(completion,"chunk_completion").as<std::string>()=="horizon_consumed","time consumption explicit, no actual-arrival claim");
  require(fr3::require_key(completion,"chunk_clock").as<std::string>()=="adoption","completion clock advertised");
  require(std::abs(fr3::require_key(completion,"adoption_ts_unix").as<double>()-100.230)<1e-12,"adoption clock exported");
  s.chunk_completion=ChunkCompletion::Interrupted;
  const auto interrupted_bytes=pack_state(s);const auto interrupted_h=msgpack::unpack(interrupted_bytes.data(),interrupted_bytes.size());
  require(fr3::require_key(fr3::require_key(fr3::require_key(interrupted_h.get(),"execution_status"),"rlt_control"),
      "chunk_completion").as<std::string>()=="interrupted","interrupted execution is not a consumed chunk");
  Ring<Command,8> normal;Ring<Command,2> urgent;Command command;
  for(int i=0;i<8;++i)require(normal.push(command),"normal queue fill");
  require(!normal.push(command),"normal queue full");
  require(urgent.push(command),"independent stop queue remains available");
  require(urgent.pop(command),"stop queue dispatch independent of heartbeats");
  // Exercise the production worker-final dispatch boundary without a gripper
  // object. A handoff during a join/log must leave command history unknown.
  std::atomic<bool> pending{true};
  bool known=false,closed=false,api_called=false;
  std::uint64_t command_epoch=7,current_epoch=8;
  const auto commit=[&]{known=true;closed=true;};
  const auto api=[&]{api_called=true;};
  require(!rlt_dispatch_gripper(pending,[&]{return command_epoch==current_epoch;},commit,api),
    "worker refuses command revoked after dequeue");
  require(!pending.load() && !known && !closed && !api_called,
    "cancelled deferred call clears pending without committing command state");
  // An explicitly authorized first manual open still dispatches even though
  // its startup closed boolean was false/unknown; state commits at the API.
  pending.store(true);current_epoch=command_epoch;
  require(rlt_dispatch_gripper(pending,[&]{return command_epoch==current_epoch;},
    [&]{known=true;closed=false;},[&]{require(known && !closed,"intent commits at actual dispatch");api_called=true;}),
    "current owned call dispatches");
  require(!pending.load() && known && !closed && api_called,"successful call releases pending");
  // A real API exception remains an attempted intent, but cannot strand the
  // pending flag and prevent all later explicit commands.
  pending.store(true);bool failed=false;
  try{rlt_dispatch_gripper(pending,[]{return true;},commit,[]{throw std::runtime_error("API failure");});}
  catch(const std::runtime_error&){failed=true;}
  require(failed && !pending.load() && known && closed,"API exception clears pending after dispatch");
  std::cout<<"RLT production state packet and malformed wire checks passed; robot_connection_created=false\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
