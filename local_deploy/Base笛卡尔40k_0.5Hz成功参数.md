# Base笛卡尔40k：0.5Hz成功参数

记录日期：2026-11-19。按用户反馈，将本组成功运行参数单独保存。以下仅整理命令，不修改启动脚本默认值，也不覆盖其他成功案例。

模型为原始`pi05_base`初始化的视觉全量＋动作专家全量＋语言LoRA16模型，最终检查点39999。
输出为50×8绝对法兰位姿与夹爪，动作时钟15Hz，完整预测约3.33秒。
控制链：模型法兰位姿 → 法兰转EE → 连续笛卡尔OTG → CartesianPose＋CartesianImpedance。
请求频率0.5Hz；RTC、模型输出EMA与新旧队列平均关闭；三项姿态角差限制保留5°。

## 启动顺序

先停止旧终端4客户端，再停止旧终端2控制服务；更换模型时停止旧终端3。
然后依次启动 **终端3 → 终端2 → 终端4**。以下命令不执行复位。

## 终端3：Base视觉全量笛卡尔40k模型服务

```bash
cd /home/mscape/new_pro/pi0.5

CARTESIAN_POLICY_PORT=8013 \
CARTESIAN_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_base_vision_full_action_full_language_lora_40k_v1/39999 \
./local_deploy/start_cartesian_vision_full40k_policy_local.sh
```

等待模型服务监听8013，再启动后续终端。

## 终端2：原生笛卡尔控制服务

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

等待控制服务启动并保持运行，再启动终端4。

## 终端4：0.5Hz推理并发送动作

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
REQUEST_HZ=0.5 \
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

## 参数记录

| 项目 | 本组设置 |
|---|---|
| 基模／模型版本 | pi05_base，视觉全量40k，39999 |
| 模型服务端口 | 8013 |
| 请求频率 | 0.5Hz |
| 模型动作时间轴 | H50，15Hz，每块预测约3.33秒 |
| 每块通常采用时间 | 约2秒，约30个动作时间周期；不表示逐行物理到位 |
| 平移速度／加速度／jerk参数 | 0.05m/s、0.15m/s²、1.0m/s³ |
| 旋转速度／加速度／jerk参数 | 0.3rad/s、0.8rad/s²、4.0rad/s³ |
| OTG前视 | 0.08秒 |
| 相机／夹爪／机器人状态新鲜度 | 各0.25秒 |
| 动作块最大年龄 | 0.5秒 |
| 起始／相邻步／重规划姿态角差限制 | 各5° |
| 重规划姿态检查窗口 | 0.5秒 |
| 前视／腕部图像变换 | none／none |
| 动作发送 | NO_SEND=0 |

上述运动边界为传入控制程序的参数；实际逐轴边界和参考轨迹由现有控制程序计算。
0.5Hz是申请新块的频率，不改变模型每行动作的15Hz时间轴。

退出时先停止终端4，等待制动确认，再停止终端2。客户端已发送退出制动后，再次实验需重启终端2清除停止状态。

本文件记录用户反馈成功的配置，不据单次结果推定重复成功率。
