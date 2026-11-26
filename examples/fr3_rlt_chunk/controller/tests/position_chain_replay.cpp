// Offline replay of recorded policy proposals through the production queue and
// limiter. No franka::Robot/Gripper is constructed; this is not a physics rollout.
#include "common.hpp"
#include "joint_position_limiter.hpp"
#include "joint_position_trajectory.hpp"
#include "joint_position_reference.hpp"
#include "position_reference_prediction.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>

struct Command {
  double accepted = 0;
  fr3::ActionChunk chunk;
};

fr3::JointPositionReference::Limits replay_limits(const fr3::PositionTarget& q) {
  // Offline fallback FR3 velocity envelope, recalculated at every position.
  // The live server uses Robot::get*JointVelocityLimits (loaded robot model).
  auto upper=franka::computeUpperLimitsJointVelocity(q);
  auto lower=franka::computeLowerLimitsJointVelocity(q);
  auto acceleration=franka::kMaxJointAcceleration;
  auto jerk=franka::kMaxJointJerk;
  for(int j=0;j<7;++j) {upper[j]*=.2;lower[j]*=.2;acceleration[j]*=.2;jerk[j]*=.2;}
  return {upper,lower,acceleration,jerk,fr3::kJointLimitsLow,fr3::kJointLimitsHigh};
}

int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 5) throw std::runtime_error("Usage: position_chain_replay fixture.msgpack output-prefix queue|direct|otg [brake|hold]");
    const bool otg = std::string(argv[3]) == "otg";
    const bool queue = otg || std::string(argv[3]) == "queue";
    if (!queue && std::string(argv[3]) != "direct") throw std::runtime_error("Unknown replay mode");
    const bool hold = argc == 5 && std::string(argv[4]) == "hold";
    if (argc == 5 && !hold && std::string(argv[4]) != "brake") throw std::runtime_error("Unknown finish mode");
    std::ifstream input(argv[1], std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto handle = msgpack::unpack(data.data(), data.size());
    const auto& fixture = handle.get();
    const auto initial = fr3::require_key(fixture,"initial_q").as<fr3::PositionTarget>();
    const double begin = fr3::require_key(fixture,"start_ts").as<double>();
    const double stop = fr3::require_key(fixture,"stop_ts").as<double>();
    const auto& objects = fr3::require_key(fixture,"commands");
    std::vector<Command> commands;
    for (std::size_t i=0;i<objects.via.array.size;++i) {
      const auto& object=objects.via.array.ptr[i];
      const auto payload=fr3::require_bin(object,"payload");
      commands.push_back({fr3::require_key(object,"accepted_ts").as<double>(),
                          fr3::unpack_action_chunk(payload.first,payload.second)});
    }
    fr3::JointPositionTrajectory trajectory;
    fr3::JointPositionLimiter limiter;
    limiter.reset(initial);
    fr3::JointPositionReference reference;
    reference.reset(initial);
    auto q=initial;
    double active_start=begin;
    std::size_t cursor=0;
    double maximum_jump=0;
    double stop_movement=0;
    fr3::PositionTarget stop_q{};
    bool stopped=false;
    fr3::PositionTarget previous_v{}, previous_a{}, last_min{}, last_max{};
    last_min.fill(INFINITY); last_max.fill(-INFINITY);
    double velocity_ratio=0,acceleration_ratio=0,jerk_ratio=0;
    std::vector<double> calculation_us;
    fr3::PositionReference prediction;
    std::size_t prediction_seed_tick=0,prediction_row=1;
    bool prediction_ready=false;
    double prediction_error=0.,prediction_ms=0.;
    // Hold the final complete H50 plan to completion, then another eight
    // seconds. Brake mode instead exercises explicit cancellation immediately.
    const double end=hold ? std::max(stop, commands.back().chunk.trajectory_start_ts+
        commands.back().chunk.rows*commands.back().chunk.policy_dt)+8. : stop+2.;
    std::ofstream output(std::string(argv[2])+".csv");
    output << std::setprecision(17) << "time,action_seq,stopping";
    for (const auto* label : {"target","reference","velocity","acceleration"})
      for(int j=0;j<7;++j) output << ',' << label << '_' << j;
    output << '\n';
    for(std::size_t tick=0;tick<static_cast<std::size_t>((end-begin)/.001);++tick) {
      const double now=begin+tick*.001;
      while(cursor<commands.size() && commands[cursor].accepted<=now) {
        const auto& command=commands[cursor];
        const auto prior=trajectory.step(0,q);
        std::vector<fr3::PositionTarget> positions;
        for(std::size_t row=0;row<command.chunk.rows;++row) {
          fr3::PositionTarget p{};
          for(int j=0;j<7;++j)p[j]=command.chunk.action(row,j);
          positions.push_back(p);
        }
        active_start=command.chunk.trajectory_start_ts;
        if(queue) trajectory.set_blended_command(positions,command.chunk.policy_dt,
            command.chunk.origin_joint_position,active_start,now,q,otg?reference.velocity():limiter.velocity());
        else trajectory.set_command(positions,command.chunk.policy_dt,
            command.chunk.origin_joint_position,now-active_start);
        const auto adopted=trajectory.step(0,q);
        for(int j=0;j<7;++j) maximum_jump=std::max(maximum_jump,std::abs(adopted[j]-prior[j]));
        ++cursor;
        if(queue && !otg) {
          // Export the actual production feedback bytes for a Python cross-
          // language clock/interpolation check. Original grip schedule stays.
          fr3::RobotStateMsg feedback;
          feedback.has_execution_status=true;
          feedback.has_action_space=true;
          feedback.action_space=fr3::ActionSpace::kJointPosition;
          feedback.has_position_plan=true;
          feedback.capture_ts=now;
          feedback.action_id=command.chunk.action_id;
          feedback.position_plan=trajectory.curve();
          feedback.position_plan.start_ts=now-trajectory.elapsed();
          feedback.position_plan_dt=command.chunk.policy_dt;
          feedback.position_gripper_count=command.chunk.rows;
          for(std::size_t row=0;row<command.chunk.rows;++row)
            feedback.position_gripper_targets[row]=command.chunk.action(row,7);
          const auto bytes=fr3::pack_robot_state(feedback);
          std::ofstream state(std::string(argv[2])+"_feedback_"+std::to_string(cursor)+".msgpack",std::ios::binary);
          state.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
          std::ofstream probes(std::string(argv[2])+"_samples_"+std::to_string(cursor)+".csv");
          probes << std::setprecision(17);
          for(int k=0;k<50;++k) {
            const double when=now+(k+1)*command.chunk.policy_dt;
            probes << when;
            const auto sample=trajectory.curve().sample(when-feedback.position_plan.start_ts);
            for(double x:sample.q)probes << ',' << x;
            probes << '\n';
          }
        }
      }
      const auto bounds=replay_limits(q);
      const auto& upper=bounds.upper_velocity;
      const auto& lower=bounds.lower_velocity;
      const auto& acceleration=bounds.max_acceleration;
      const auto& jerk=bounds.max_jerk;
      const auto target=trajectory.step(.001,q);
      const auto previous_q=q;
      const auto calculation_begin=std::chrono::steady_clock::now();
      if(now>=stop && !hold) {
        if(!stopped){stopped=true;stop_q=q;}
        if(otg) q=reference.brake({upper,lower,acceleration,jerk,fr3::kJointLimitsLow,fr3::kJointLimitsHigh});
        else q=limiter.brake(upper,lower,acceleration,jerk);
        for(int j=0;j<7;++j)stop_movement=std::max(stop_movement,std::abs(q[j]-stop_q[j]));
      } else if(otg) {
        auto curve=trajectory.curve();
        if(!curve.count) {curve.count=2;curve.times[1]=5.;curve.positions[0]=q;curve.positions[1]=q;}
        q=reference.step(curve,trajectory.elapsed(),{upper,lower,acceleration,jerk,fr3::kJointLimitsLow,fr3::kJointLimitsHigh});
      } else q=limiter.update(target,upper,lower,acceleration,jerk);
      calculation_us.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-calculation_begin).count());
      if(otg && hold && cursor==commands.size() && !prediction_ready) {
        fr3::ReferenceSeed seed;
        seed.valid=true;seed.capture_ts=now;seed.action_id=commands.back().chunk.action_id;
        seed.action_seq=cursor;seed.phase=trajectory.elapsed();seed.policy_dt=commands.back().chunk.policy_dt;
        seed.curve=trajectory.curve();seed.reference=reference.state();
        const auto prediction_begin=std::chrono::steady_clock::now();
        prediction_ready=fr3::predict_position_reference(seed,reference.config(),replay_limits,[](){return false;},prediction);
        prediction_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-prediction_begin).count();
        prediction_seed_tick=tick;
        fr3::RobotStateMsg feedback;
        feedback.capture_ts=now;feedback.action_id=seed.action_id;feedback.action_seq=cursor;
        feedback.has_execution_status=true;feedback.has_action_space=true;
        feedback.action_space=fr3::ActionSpace::kJointPosition;feedback.position_reference_backend="otg";
        feedback.has_position_reference=true;feedback.position_reference=prediction;
        const auto bytes=fr3::pack_robot_state(feedback);
        std::ofstream fixture(std::string(argv[2])+"_reference.msgpack",std::ios::binary);
        fixture.write(bytes.data(),static_cast<std::streamsize>(bytes.size()));
      }
      if(prediction_ready && prediction_row<prediction.count &&
          tick-prediction_seed_tick==static_cast<std::size_t>(std::llround(prediction.times[prediction_row]/.001))) {
        for(int j=0;j<7;++j) prediction_error=std::max(prediction_error,std::abs(q[j]-prediction.positions[prediction_row][j]));
        ++prediction_row;
      }
      fr3::PositionTarget v{},a{};
      for(int j=0;j<7;++j) {
        v[j]=(q[j]-previous_q[j])/.001;
        a[j]=(v[j]-previous_v[j])/.001;
        const double jerk_value=(a[j]-previous_a[j])/.001;
        velocity_ratio=std::max(velocity_ratio,std::abs(v[j])/(v[j]>=0?upper[j]:-lower[j]));
        acceleration_ratio=std::max(acceleration_ratio,std::abs(a[j])/acceleration[j]);
        jerk_ratio=std::max(jerk_ratio,std::abs(jerk_value)/jerk[j]);
        if(q[j]<fr3::kJointLimitsLow[j] || q[j]>fr3::kJointLimitsHigh[j]) throw std::runtime_error("Output exceeds joint position limits");
        if(now>=end-1.) {last_min[j]=std::min(last_min[j],q[j]);last_max[j]=std::max(last_max[j],q[j]);}
      }
      previous_v=v;previous_a=a;
      output << now-begin << ',' << cursor << ',' << stopped;
      for(const auto& value:{target,q,v,a})
        for(double x:value)output << ',' << x;
      output << '\n';
    }
    double last_velocity=0;
    double span=0,final_error=0;
    const auto goal=trajectory.step(0,q);
    for(int j=0;j<7;++j) {
      last_velocity=std::max(last_velocity,std::abs(previous_v[j]));
      span=std::max(span,last_max[j]-last_min[j]);
      final_error=std::max(final_error,std::abs(q[j]-goal[j]));
    }
    std::sort(calculation_us.begin(),calculation_us.end());
    std::cout << std::setprecision(17) << "{\"mode\":\"" << argv[3]
              << "\",\"finish\":\"" << (hold?"hold":"brake")
              << "\",\"chunks\":" << cursor << ",\"maximum_adoption_jump_rad\":" << maximum_jump
              << ",\"maximum_reference_braking_movement_rad\":" << stop_movement
              << ",\"final_reference_speed_rad_s\":" << last_velocity
              << ",\"last_second_span_rad\":" << span << ",\"final_target_error_rad\":" << final_error
              << ",\"velocity_bound_ratio\":" << velocity_ratio << ",\"acceleration_bound_ratio\":" << acceleration_ratio
              << ",\"jerk_bound_ratio\":" << jerk_ratio
              << ",\"calculation_p99_us\":" << calculation_us[static_cast<std::size_t>(calculation_us.size()*.99)]
              << ",\"calculation_max_us\":" << calculation_us.back()
              << ",\"prediction_calculation_ms\":" << prediction_ms
              << ",\"prediction_max_error_rad\":" << prediction_error
              << ",\"robot_commands_sent\":0}\n";
    if(queue && maximum_jump>1e-8)throw std::runtime_error("Queue replacement is discontinuous");
    if((!hold || otg) && last_velocity>1e-8)throw std::runtime_error("Reference failed to stop");
    if(otg && hold && (span>1e-4 || final_error>1e-4)) throw std::runtime_error("Final hold did not converge");
    if(otg && hold && (prediction_row!=prediction.count || prediction_error>1e-8)) throw std::runtime_error("Future reference disagrees with replayed outgoing commands");
    if(velocity_ratio>1.00001 || acceleration_ratio>1.00001 || jerk_ratio>1.00001) throw std::runtime_error("Discrete output derivatives exceed bounds");
  } catch(const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
