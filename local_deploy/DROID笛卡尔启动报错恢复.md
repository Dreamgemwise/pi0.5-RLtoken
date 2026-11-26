# DROID笛卡尔启动报错恢复

2026-11-19本次排查：模型服务已运行，第一次1.5Hz客户端实际执行了两个chunk，第三次输出因重规划姿态差5.053°超过5°而退出并发送显式制动；随后只重启客户端，收到上一轮停止动作ID，因此报`Active Cartesian execution is not owned by this client`。

这不是模型没下载好、H15协议失败或1.5Hz参数不支持。不能通过删所有权检查或放宽5°阈值来修复启动问题。

## 当前核对结果

- 8013由已运行的DROID笛卡尔40k模型服务监听；只读握手确认H15×8、`pi05_droid`、40000更新、RTC关闭。
- 新模型服务两次重复启动均因8013被占用而在加载前退出。
- 最新控制端已经在12:11:27退出；本次宿主只读检查时5555/5556均空闲，无机器人控制端和推理客户端进程。
- 因此保留正确的终端3，按以下顺序重新启动终端2、终端4即可。此次排查没有启动机器人动作。

如果是在以后再次出现这个错误：先停止旧终端4，再停止旧终端2，等待退出后重启；模型服务相同且仍正常时可保留终端3。
每次客户端已发送退出制动后，控制端的停止状态都会锁定，仅重启终端4无法开始新实验。

## 终端2：重新启动一个原生笛卡尔控制服务

```bash
cd /home/mscape/new_pro/pi0.5

ROBOT_FCI_IP=172.16.0.2 \
FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local \
CARTESIAN_MAX_TRANSLATION_VELOCITY=0.05 \
CARTESIAN_MAX_TRANSLATION_ACCELERATION=0.15 \
CARTESIAN_MAX_TRANSLATION_JERK=1.0 \
CARTESIAN_MAX_ROTATION_VELOCITY=0.3 \
CARTESIAN_MAX_ROTATION_ACCELERATION=0.8 \
CARTESIAN_MAX_ROTATION_JERK=4.0 \
CARTESIAN_LOOKAHEAD_SEC=0.08 \
GRIPPER_STATE_TIMEOUT=0.25 \
./local_deploy/start_robot_cartesian_policy_local.sh
```

等待终端2显示`Native CartesianPose + CartesianImpedance`并保持运行，再启动终端4。

## 终端4：1.5Hz普通推理并发送动作

```bash
cd /home/mscape/new_pro/pi0.5

PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 \
WRIST_CAMERA=/dev/video2 \
FRONT_TRANSFORM=none \
WRIST_TRANSFORM=none \
ROBOT_HOST=127.0.0.1 \
POLICY_HOST=127.0.0.1 \
CARTESIAN_POLICY_PORT=8013 \
REQUEST_HZ=1.5 \
CAMERA_FRAME_TIMEOUT=0.25 \
GRIPPER_STATE_TIMEOUT=0.25 \
ROBOT_STATE_TIMEOUT=0.25 \
MAX_CHUNK_AGE=0.5 \
CARTESIAN_MAX_ORIENTATION_START_DEG=5.0 \
CARTESIAN_MAX_ORIENTATION_STEP_DEG=5.0 \
CARTESIAN_MAX_ORIENTATION_REPLAN_DEG=5.0 \
CARTESIAN_ORIENTATION_REPLAN_WINDOW_SEC=0.5 \
NO_SEND=0 \
./local_deploy/start_cartesian_inference_local.sh
```

1.5Hz对应每块约0.667秒、10个15Hz动作时间周期，不表示10个位姿都物理到达。模型依旧输出真实15×8，RTC、输出EMA与队列平均关闭。

若终端4再次出现`Cartesian orientation ... > 5deg`，那是新的模型输出检查失败，重启只恢复新会话，不会消除该输出异常。保留当次新日志分析，结束后仍按先4后2的顺序关闭。

## 启动前检查改进

客户端在读取模型metadata后先等候并检查控制端状态，再创建动作发送端和相机。
遇到上一轮动作/停止状态会报告具体动作ID、序号和制动标记，并明确提示重启终端2；不会自动接管旧会话。
姿态检查、动作所有权、夹爪新鲜度及退出制动语义保持。

原始证据：`logs/cartesian_droid40k_h15_39999_3hz/terminal4_cartesian_inference_121111_984988/`（两个正常块后姿态拒绝）、`terminal4_cartesian_inference_121118_c0b609/`、`terminal4_cartesian_inference_121123_ca16d5/`（停止后直接重启客户端）、`terminal2_cartesian_robot_121053_33423f/`、两次终端3的`121021_9cd46c`和`121037_b5e84f`。
