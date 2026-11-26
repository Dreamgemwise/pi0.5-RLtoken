"""Offline Python -> production C++ Cartesian msgpack contract check.

Uses saved H15/H50 actions. It never opens a socket, camera, GPU or robot.
The small decoder includes the same cartesian_protocol.hpp as the real server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import msgpack
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO / "examples/fr3_realtime"))
from cartesian_action_plan import CartesianActionChunk

CHECKER = r'''
#include "cartesian_protocol.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <vector>

static void quoted(const std::string& value) {
  std::cout << '"';
  for(unsigned char c:value) {
    if(c=='"' || c=='\\')std::cout << '\\' << c;
    else if(c=='\n')std::cout << "\\n";
    else if(c=='\r')std::cout << "\\r";
    else if(c=='\t')std::cout << "\\t";
    else if(c<32)std::cout << "?";
    else std::cout << c;
  }
  std::cout << '"';
}
int main(int argc,char** argv) {
  try {
    if(argc!=2)throw std::invalid_argument("Expected one msgpack fixture path");
    std::ifstream stream(argv[1],std::ios::binary);
    if(!stream)throw std::runtime_error("Cannot open fixture");
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)),{});
    const auto chunk=fr3::unpack_cartesian_chunk(bytes.data(),bytes.size());
    const auto packet=msgpack::unpack(bytes.data(),bytes.size());
    const auto& object=packet.get();
    std::cout << std::setprecision(17) << "{\"status\":\"passed\",\"rows\":" << chunk.rows
      << ",\"shape\":[" << chunk.rows << ",8],\"capture_ts\":" << chunk.capture_ts
      << ",\"trajectory_start_ts\":" << chunk.start_ts
      << ",\"policy_dt\":" << chunk.policy_dt
      << ",\"action_id\":" << chunk.action_id
      << ",\"stop_requested\":" << (chunk.stop_requested?"true":"false");
    for(const char* key:{"action_space","pose_kind","base_frame","target_frame","position_units","orientation"}) {
      std::cout << ',';quoted(key);std::cout << ':';
      quoted(fr3::require_key(object,key).as<std::string>());
    }
    std::cout << ",\"first_pose_xyzw\":[";
    for(int i=0;i<7;++i){if(i)std::cout << ',';std::cout << chunk.actions[0][i];}
    std::cout << "],\"first_gripper_closed_fraction\":" << chunk.actions[0][7];
    std::cout << ",\"last_pose_xyzw\":[";
    for(int i=0;i<7;++i){if(i)std::cout << ',';std::cout << chunk.actions[chunk.rows-1][i];}
    std::cout << "],\"last_gripper_closed_fraction\":" << chunk.actions[chunk.rows-1][7];
    std::cout << ",\"decoded_actions_hex\":\"";
    const auto* raw=reinterpret_cast<const unsigned char*>(chunk.actions.data());
    for(std::size_t i=0;i<chunk.rows*8*sizeof(float);++i)
      std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(raw[i]);
    std::cout << "\"}\n";
    return 0;
  }catch(const std::exception& error) {
    std::cout << "{\"status\":\"rejected\",\"error\":";quoted(error.what());std::cout << "}\n";
    return 2;
  }
}
'''


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction",type=Path,
        default=REPO / "tmp/cartesian_local_setup/native_recorded_ep109_frame0_prediction.npz")
    parser.add_argument("--output-dir",type=Path,default=REPO / "tmp/cartesian_local_setup")
    parser.add_argument("--conda-prefix",type=Path,
        default=Path.home() / "miniforge3/envs/fr3-realtime-libfranka")
    parser.add_argument("--cxx",default=shutil.which("g++") or shutil.which("c++"))
    args=parser.parse_args()
    if args.cxx is None:raise RuntimeError("No C++ compiler available")
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    report={"status":"running","robot_connections":0,"robot_actions_sent":0,
            "socket_connections":0,"gpu_connections":0,"camera_connections":0,
            "source_prediction":str(args.prediction.resolve()),"cases":[],
            "fixture_clock_source":"synthetic fixed fixture timestamp, not a live measurement"}
    report_path=out / "native_wire_validation.json"
    try:
        with np.load(args.prediction,allow_pickle=False) as stored:
            actions=np.array(stored["normalized_cartesian_actions"],dtype=np.float32,copy=True)
        if actions.ndim != 2 or actions.shape[0] not in (15,50) or actions.shape[1] != 8:
            raise ValueError("Expected saved H15/H50 Cartesian actions")
        horizon=int(actions.shape[0])
        report["action_horizon"]=horizon
        source=out / "native_cartesian_wire_checker.cpp"
        binary=out / "native_cartesian_wire_checker"
        source.write_text(CHECKER)
        includes=[REPO / "examples/fr3_realtime_libfranka/src",
                  args.conda_prefix / "include",args.conda_prefix / "include/eigen3"]
        command=[args.cxx,"-std=c++17","-O2","-pthread",str(source),"-o",str(binary)]
        for directory in includes:command += ["-I",str(directory)]
        subprocess.run(command,check=True,capture_output=True,text=True,timeout=120)
        report["compiler_command"]=command
        report["production_header_sha256"]=hashlib.sha256(
            (includes[0] / "cartesian_protocol.hpp").read_bytes()).hexdigest()
        for stop in [False,True]:
            # A large uint64 deliberately checks that IDs never pass through a
            # lossy JSON float conversion on either side of the production wire.
            chunk=CartesianActionChunk(actions,1794760000.125,1/15,2**63+17+int(stop),stop_requested=stop)
            expected=chunk.to_msg()
            fixture=out / ("native_wire_stop.msgpack" if stop else "native_wire_prediction.msgpack")
            fixture.write_bytes(msgpack.packb(expected,use_bin_type=True))
            result=subprocess.run([str(binary),str(fixture)],check=True,
                                  capture_output=True,text=True,timeout=10)
            decoded=json.loads(result.stdout)
            (fixture.with_suffix(".decoded.json")).write_text(json.dumps(decoded,indent=2)+"\n")
            for key in ["capture_ts","trajectory_start_ts","policy_dt","action_id","stop_requested",
                        "action_space","pose_kind","base_frame","target_frame","position_units","orientation"]:
                if decoded[key] != expected[key]:
                    raise AssertionError(f"Python/C++ wire mismatch {key}: {decoded[key]!r} != {expected[key]!r}")
            if decoded["shape"] != [horizon,8] or decoded["rows"] != horizon:
                raise AssertionError("Python/C++ wire shape mismatch")
            decoded_bytes=bytes.fromhex(decoded.pop("decoded_actions_hex"))
            if decoded_bytes != expected["actions"]:
                raise AssertionError(f"C++ did not recover all {horizon*8} float32 values byte-for-byte")
            if decoded["first_pose_xyzw"] != actions[0,:7].astype(float).tolist():
                raise AssertionError("First pose differs")
            if decoded["first_gripper_closed_fraction"] != float(actions[0,7]):
                raise AssertionError("First gripper differs")
            if decoded["last_pose_xyzw"] != actions[-1,:7].astype(float).tolist():
                raise AssertionError("Last pose differs")
            if decoded["last_gripper_closed_fraction"] != float(actions[-1,7]):
                raise AssertionError("Last gripper differs")
            report["cases"].append({"case":"stop" if stop else "normal","status":"passed",
                "fixture":str(fixture),"all_float32_values_byte_identical":True,
                "float32_values_checked":horizon*8,
                "action_bytes_sha256":hashlib.sha256(decoded_bytes).hexdigest(),"cpp_decoded":decoded})
        bad=dict(expected,target_frame="fr3_hand_tcp")
        fixture=out / "native_wire_wrong_frame.msgpack"
        fixture.write_bytes(msgpack.packb(bad,use_bin_type=True))
        result=subprocess.run([str(binary),str(fixture)],capture_output=True,text=True,timeout=10)
        rejection=json.loads(result.stdout)
        if result.returncode==0 or rejection.get("status")!="rejected" or "target_frame" not in rejection.get("error",""):
            raise AssertionError("Production C++ parser did not reject the wrong target frame")
        report["cases"].append({"case":"wrong_frame_rejected","status":"passed","cpp_decoded":rejection})
        for name,changes in [
            ("shape_bytes_mismatch_rejected",{"actions_shape":[50 if horizon==15 else 15,8]}),
            ("unsupported_horizon_rejected",{"actions_shape":[16,8]}),
            ("truncated_actions_rejected",{"actions":expected["actions"][:-4]}),
        ]:
            fixture=out / f"native_wire_{name}.msgpack"
            fixture.write_bytes(msgpack.packb(dict(expected,**changes),use_bin_type=True))
            result=subprocess.run([str(binary),str(fixture)],capture_output=True,text=True,timeout=10)
            rejection=json.loads(result.stdout)
            if result.returncode==0 or rejection.get("status")!="rejected":
                raise AssertionError(f"Production C++ parser accepted {name}")
            report["cases"].append({"case":name,"status":"passed","cpp_decoded":rejection})
        report["status"]="passed"
    except Exception as error:
        report.update(status="failed",error_type=type(error).__name__,error=str(error))
        if isinstance(error,subprocess.CalledProcessError):
            report["subprocess_stdout"]=error.stdout;report["subprocess_stderr"]=error.stderr
        raise
    finally:
        report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"status":report["status"],"cases":len(report["cases"]),
                      "report":str(report_path),"robot_connections":0,"robot_actions_sent":0}))


if __name__=="__main__":main()
