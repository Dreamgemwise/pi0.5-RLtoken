#include "joint_position_reference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Reference=fr3::JointPositionReference;
using Array=Reference::JointArray;

void require(bool condition,const char* text) { if(!condition)throw std::runtime_error(text); }
Array constant(double value) {Array a{};a.fill(value);return a;}
Array initial() {return {.1,.2,.3,-2.2,.1,2.2,1.1};}
Reference::Limits limits() {
  return {constant(.6),constant(-.6),constant(2.),constant(200.),constant(-4.),constant(4.)};
}
fr3::PositionCurve hold(Array q) {
  fr3::PositionCurve c;c.count=2;c.times[0]=0;c.times[1]=20;c.positions[0]=q;c.positions[1]=q;return c;
}
fr3::PositionCurve ramp() {
  fr3::PositionCurve c;c.count=5;
  const Array base=initial();
  for(int i=0;i<5;++i) {
    c.times[i]=i;
    for(int j=0;j<7;++j) c.positions[i][j]=base[j]+(j%2?1:-1)*(.15*std::min(i,3));
  }
  for(int i=0;i<4;++i)for(int j=0;j<7;++j)c.velocities[i][j]=c.positions[i+1][j]-c.positions[i][j];
  return c;
}
void fixed_targets_reverse_and_converge() {
  Reference r;r.reset(initial());auto b=limits();
  double last_span_min=INFINITY,last_span_max=-INFINITY;
  for(int tick=0;tick<16000;++tick) {
    auto q=initial();const double move=tick<2000?.22:tick<4000?-.18:tick<6000?.12:0;
    for(int j=0;j<7;++j)q[j]+=(j%2?1:-1)*move;
    try {r.step(hold(q),0,b);} catch(const std::exception& e) {
      std::cerr << "fixed tick=" << tick << " v=" << r.velocity()[0] << " a=" << r.acceleration()[0] << '\n'; throw;
    }
    if(tick>15000) {last_span_min=std::min(last_span_min,r.position()[0]);last_span_max=std::max(last_span_max,r.position()[0]);}
  }
  require(last_span_max-last_span_min<1e-9,"Held target has persistent reference oscillation");
  for(int j=0;j<7;++j)require(std::abs(r.position()[j]-initial()[j])<1e-9,"Held target did not converge");
  std::cout << "Fixed/reversed target: final-second span=" << last_span_max-last_span_min << " rad\n";
}
void moving_target_continues_without_per_row_stops() {
  Reference r;r.reset(initial());const auto curve=ramp();const auto b=limits();
  double worst_error=0;int stopped_in_middle=0;double min_velocity=1.;
  for(int tick=0;tick<8000;++tick) {
    const double t=(tick+1)*.001;
    r.step(curve,t,b);
    if(t>1&&t<2.8) {
      worst_error=std::max(worst_error,std::abs(r.position()[1]-curve.sample(t).q[1]));
      min_velocity=std::min(min_velocity,r.velocity()[1]);
      if(std::abs(r.velocity()[1])<1e-3)++stopped_in_middle;
    }
  }
  require(stopped_in_middle==0,"Moving queue repeatedly stops at rows");
  require(worst_error<.03,"Moving reference lags excessively");
  require(min_velocity>0,"Monotone ramp acquired unnecessary reversals");
  for(int j=0;j<7;++j)require(std::abs(r.position()[j]-curve.positions[4][j])<1e-9,"Ramp endpoint failed to settle");
  std::cout << "Moving ramp: worst error=" << worst_error << " rad, minimum forward velocity=" << min_velocity << " rad/s\n";
}
void restore_predicts_exact_position_history() {
  Reference r;r.reset(initial());auto c=ramp();auto b=limits();
  for(int i=0;i<250;++i)r.step(c,(i+1)*.001,b);
  Reference clone(r.config());clone.restore(r.state());
  for(int i=250;i<1100;++i) {
    r.step(c,(i+1)*.001,b);clone.step(c,(i+1)*.001,b);
    for(int j=0;j<7;++j)require(r.position()[j]==clone.position()[j],"Restored reference prediction differs");
  }
}
void recorded_microradian_endpoint_converges_without_reset() {
  // Seed 3.92423 s / seq 6 from the 1.5Hz, overlap=5 odd-plan replay.
  // Time-synchronized zero-terminal-velocity position calculation returned
  // -111 with every target within 7.25e-7rad of the current state.
  // Full 17-digit round-trip values were captured by replaying the original
  // failing fixture. The solver's default 16-digit diagnostic rounds away the
  // synchronization failure, so retain these exact binary double values.
  const Array q{.11187638202711793, .40220879623695716, .1154210777024875,
      -2.3057050616483243, -.11506419023469582, 2.5111904055814409, 1.2161608845929663};
  const Array v{.00077853993918147724, .00077853994022007201, .00077853994026890762,
      -.00077853992091064274, .0007785399402200281, .0007785399396639716,
      .00077853992045769874};
  const Array a{-.55804623691961386, -.55804623678285248, -.55804623679766596,
      .55804625586429879, -.55804623678175769, -.55804623668507647,
      -.55804625570200195};
  const Array target{.11187710613012314, .40220952033996582, .11542180180549622,
      -2.3057057857513428, -.11506346613168716, 2.5111911296844482, 1.2161616086959839};
  constexpr double margin = .999999;
  auto b=limits();
  b.upper_velocity = {.5237994762/margin, .49586616131153116/margin,
      .5237994762/margin, .5237994762/margin, 1.0517989481999999/margin,
      .83579916419999989/margin, 1.0517989481999999/margin};
  b.lower_velocity = {-.5237994762/margin, -.5237994762/margin,
      -.5237994762/margin, -.42720738999717611/margin, -1.0517989481999999/margin,
      -.83579916419999989/margin, -1.0517989481999999/margin};
  b.max_acceleration.fill(.9998990001000001/margin);
  b.max_jerk.fill(199.99976000003997/margin);
  Reference::State seed;
  seed.initialized=true;seed.position=q;seed.velocity=v;seed.acceleration=a;
  seed.discrete_acceleration=a;
  for(std::size_t j=0;j<7;++j)
    seed.discrete_velocity[j]=v[j]-.5*Reference::kDt*a[j];
  Reference reference, prediction;
  reference.restore(seed);prediction.restore(seed);
  const auto curve=hold(target);
  Array settled{};
  for(int tick=0;tick<4200;++tick) {
    const auto before=reference.state();
    reference.step(curve,tick*Reference::kDt,b);
    prediction.step(curve,tick*Reference::kDt,b);
    const auto& after=reference.state();
    const auto& predicted=prediction.state();
    require(after.position==predicted.position && after.velocity==predicted.velocity &&
        after.acceleration==predicted.acceleration &&
        after.discrete_velocity==predicted.discrete_velocity &&
        after.discrete_acceleration==predicted.discrete_acceleration,
        "Near-endpoint prediction changed outgoing state history");
    for(std::size_t j=0;j<7;++j) {
      require(std::abs(after.acceleration[j]-before.acceleration[j]) <= b.max_jerk[j]*Reference::kDt+1e-8,
          "Near-endpoint recovery reset acceleration or violated jerk continuity");
      require(std::abs(after.velocity[j]-before.velocity[j]) <= b.max_acceleration[j]*Reference::kDt+1e-8,
          "Near-endpoint recovery reset velocity history");
      require(after.discrete_velocity[j] == (after.position[j]-before.position[j])/Reference::kDt,
          "Near-endpoint recovery did not retain position-difference history");
    }
    if(tick==0) {
      require(std::abs(reference.velocity()[0])>1e-6 && std::abs(reference.acceleration()[0])>.1,
          "Near-endpoint calculation snapped continuous state to rest");
    }
    if(tick==3199)settled=reference.position();
    if(tick>=3200)
      for(std::size_t j=0;j<7;++j)
        require(std::abs(reference.position()[j]-settled[j])<1e-12,
            "Near-endpoint target has persistent holding motion");
  }
  for(std::size_t j=0;j<7;++j) {
    require(std::abs(reference.position()[j]-target[j])<2e-12,
        "Microradian endpoint did not converge to its original target");
    require(std::abs(reference.velocity()[j])<1e-9 && std::abs(reference.acceleration()[j])<1e-7,
        "Microradian endpoint failed to settle");
  }
  std::cout << "Recorded microradian endpoint: continuous state preserved, converged and held\n";
}
void nonzero_initial_history_and_brake() {
  Reference r;r.reset(initial(),constant(.1),constant(.2));auto b=limits();
  double final_min=INFINITY,final_max=-INFINITY;
  for(int tick=0;tick<4000;++tick) {
    r.brake(b);
    if(tick>3000) {final_min=std::min(final_min,r.position()[0]);final_max=std::max(final_max,r.position()[0]);}
  }
  require(final_max-final_min<1e-10,"Brake failed to hold");
  for(double x:r.velocity())require(std::abs(x)<1e-9,"Brake left velocity");
}
void dynamic_bounds_and_position_braking() {
  Reference r;r.reset(initial());auto c=ramp();auto b=limits();
  for(int tick=0;tick<3500;++tick) {
    // Slowly varying bounds remain above this ramp speed; validate that new
    // bounds are consumed at every tick, rather than frozen at startup.
    const double vmax=.5-.1*std::sin(tick*.001);
    b.upper_velocity.fill(vmax);b.lower_velocity.fill(-vmax);
    r.step(c,(tick+1)*.001,b);
  }
  auto unsafe=b;unsafe.upper_position[0]=r.position()[0]+1e-6;
  auto s=r.state();s.velocity[0]=.2;s.acceleration[0]=0;s.discrete_velocity[0]=.2;s.discrete_acceleration[0]=0;r.restore(s);
  bool rejected=false;try {r.brake(unsafe);}catch(const std::runtime_error&){rejected=true;}
  require(rejected,"Unsafe braking near joint limit was not rejected");
  auto bad=b;bad.max_jerk[1]=0;rejected=false;
  try {r.brake(bad);}catch(const std::invalid_argument&){rejected=true;}
  require(rejected,"Invalid derivative limit not rejected");
}
void physical_position_bounds_and_infeasible_shrink() {
  auto b=limits();
  b.lower_position={-2.85,-1.76,-2.85,-3.04,-2.85,.4,-2.85};
  b.upper_position={2.85,1.76,2.85,-.15,2.85,3.65,2.85};
  Reference r;r.reset(initial());
  for(int i=0;i<100;++i)r.step(hold(initial()),0,b);
  r.reset(initial(),constant(.1));
  for(int i=0;i<1000;++i)r.brake(b);
  for(double v:r.velocity())require(std::abs(v)<1e-9,"Brake under physical bounds failed");
  r.reset(initial(),constant(.2));
  b.upper_velocity.fill(.1);
  const auto before=r.state();
  bool rejected=false;
  try {r.brake(b);}catch(const std::runtime_error&){rejected=true;}
  require(rejected,"Infeasible dynamic limit shrink was silently clipped");
  require(r.position()==before.position && r.velocity()==before.velocity,"Failed planning mutated outgoing history");
}
void prediction_runtime() {
  Reference r;r.reset(initial());const auto c=ramp();const auto b=limits();
  const auto begin=std::chrono::steady_clock::now();
  for(int tick=0;tick<4200;++tick)r.step(c,(tick+1)*.001,b);
  const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
  std::cout << "4200 prediction ticks: " << ms << " ms; mean=" << ms/4.2 << " us/tick\n";
}
}

int main() {
  try {
    fixed_targets_reverse_and_converge();
    moving_target_continues_without_per_row_stops();
    restore_predicts_exact_position_history();
    recorded_microradian_endpoint_converges_without_reset();
    nonzero_initial_history_and_brake();
    dynamic_bounds_and_position_braking();
    physical_position_bounds_and_infeasible_shrink();
    prediction_runtime();
    std::cout << "Constrained joint position reference tests passed\n";
  }catch(const std::exception& e){std::cerr << e.what()<<'\n';return 1;}
}
