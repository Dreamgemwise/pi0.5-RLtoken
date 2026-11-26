"""Customize only the copied Base40k RL control tree, never the original tree."""
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "deployments/base40k_rlt"
CPP = ROOT / "examples/fr3_realtime_libfranka/src"


def configure():
    for name in ["cartesian_rlt_robot_server.cpp", "rlt_control.hpp"]:
        p = CPP / name
        content = p.read_text().replace("fr3_rlt_v1", "fr3_base40k_rlt_v1")
        if name == "cartesian_rlt_robot_server.cpp" and "int state_port" not in content:
            content = content.replace("bool no_gripper=false,check_config=false;", "int state_port=5575, action_port=5576;\n  bool no_gripper=false,check_config=false;")
            content = content.replace('else if(k=="--diagnostic-log")',
                'else if(k=="--state-port")a.state_port=std::stoi(value());\n    else if(k=="--action-port")a.action_port=std::stoi(value());\n    else if(k=="--diagnostic-log")')
            content = content.replace('if(a.robot_ip.empty())',
                'if(a.state_port!=5575 || a.action_port!=5576)throw std::invalid_argument("Base40k RL ports must be 5575/5576");\n  if(a.robot_ip.empty())')
            content = content.replace('pub_.bind("tcp://"+a.bind+":5555");pull_.bind("tcp://"+a.bind+":5556");',
                'pub_.bind("tcp://"+a.bind+":"+std::to_string(a.state_port));pull_.bind("tcp://"+a.bind+":"+std::to_string(a.action_port));')
            content = content.replace('[--bind HOST] [--no-gripper]', '[--bind HOST] [--state-port 5575] [--action-port 5576] [--no-gripper]')
        p.write_text(content)
    # A Base-only protocol rejects DROID H15 chunks even if a wrong client
    # accidentally reaches the otherwise isolated action port.
    math = CPP / "cartesian_pose_math.hpp"
    s = math.read_text().replace('std::array<std::size_t,2> kCartesianSupportedHorizons{15,50}',
                                 'std::array<std::size_t,1> kCartesianSupportedHorizons{50}')
    # The source uses whitespace formatting; retain a checked, exact match.
    import re
    s = re.sub(r'std::array<std::size_t,\s*2>\s+kCartesianSupportedHorizons\s*\{\s*15\s*,\s*50\s*\}',
               'std::array<std::size_t,1> kCartesianSupportedHorizons{50}', s)
    s = s.replace('return rows==15 || rows==50;', 'return rows==50;')
    s = s.replace('return rows==kCartesianSupportedHorizons[0] || rows==kCartesianSupportedHorizons[1];',
                  'return rows==50;')
    math.write_text(s)
    server = CPP / "cartesian_rlt_robot_server.cpp"
    server.write_text(server.read_text().replace('[15,50]', '[50]'))
    common = ROOT / "examples/fr3_realtime/common.py"
    common.write_text(common.read_text().replace('STATE_PUB_PORT = 5555', 'STATE_PUB_PORT = 5575')
                      .replace('ACTION_PULL_PORT = 5556', 'ACTION_PULL_PORT = 5576'))
    for p in (ROOT / "examples/fr3_realtime_libfranka/tests").glob("*rlt*.cpp"):
        p.write_text(p.read_text().replace("fr3_rlt_v1", "fr3_base40k_rlt_v1"))
    print("Configured independent Base40k H50 RL protocol and ports; original code untouched.")


if __name__ == "__main__":
    configure()
