# 无 RTC 关节运动尺度对照

2026-11-16 增加显式 `POSITION_ACTION_SCALE`，默认 `1.0`，不改变原来的幅度。非 1.0 时只允许 `POSITION_QUEUE_MODE=blend` 且客户端带 `--no-rtc`，避免悄悄改变 RTC 生成后动作的语义。这里只改变客户端的关节位置目标，不修改模型、控制服务或夹爪逻辑。

## 缩放定义

每块先校验原始模型输出、做原有双向 EMA，然后按本轮输入观测的原始硬件关节角 `q_obs` 缩放：

```text
q_send[k] = q_obs + s × (q_after_EMA[k] − q_obs)
gripper_send[k] = gripper_after_EMA[k]
```

`k` 为块中的行。七个关节共用 `s`，同一块共用固定 `q_obs`，不对逐行差分再次积分。第七轴锚点使用硬件原始角，不使用模型输入减 π/4 后的值。绝不能直接把绝对关节角乘 `s`，否则例如 -2.2rad 会被改成 -1.54rad，产生错误的大幅移动。

| 参数 | 效果 |
| --- | --- |
| `1.0` | 完全保留原始幅度；默认路径不重算缩放，维持既有浮点目标 |
| `0.7` | 每个模型目标相对该块观测关节角的位移保留 70% |
| `0.5` | 位移保留 50% |

允许范围 `(0,1]`；拒绝零、负数、放大、非有限值及越界预测。先验原始模型限位，不靠缩小洗掉越界目标。

该值不是速度上限或时长系数。模型仍输出 50 行、15Hz，申请新块仍为 2Hz，C++ blend 和连续 OTG 的设置保持不变。新块通常执行约 0.5 秒后被下一块替换，缩放不会增加一块的执行行数。它可能减小接近接触位置时的位移，但不能保证多执行多少块、降低接触力或避免 `cartesian_reflex`。

夹爪第八列保留 EMA 后的原值及时间轴。机械臂位移变小后，可能在尚未到达原抓取位置时就收到闭合指令，因此先用 0.7 作为单项对照，检查抓取位置与夹爪时序。若要研究纯粹减速而保留所有空间目标和抓取对应关系，需要另外做整条轨迹重定时，不能用本参数等同代替。

## 测试命令

保持终端 2 原来的 `joint + blend + otg`、速度／加速度／jerk 因子 `0.2/0.1/0.04`；控制端上轮已因反射退出，需要在排除接触并恢复可运行状态后按原命令重启。终端 3 继续使用原 8012 位置模型。新参数不需要重新编译 C++ 或重启模型服务。

终端 4：

```bash
cd /home/mscape/new_pro/pi0.5

PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 \
WRIST_CAMERA=/dev/video2 \
FRONT_TRANSFORM=none \
WRIST_TRANSFORM=none \
ROBOT_HOST=127.0.0.1 \
POLICY_HOST=127.0.0.1 \
POSITION_POLICY_PORT=8012 \
REQUEST_HZ=2.0 \
POSITION_QUEUE_MODE=blend \
POSITION_REFERENCE_MODE=otg \
GRIPPER_STATE_TIMEOUT=0.25 \
POSITION_EMA_ALPHA=0.35 \
POSITION_EMA_BLEND=0.35 \
POSITION_ACTION_SCALE=0.7 \
BOUNDARY_BLEND_STEPS=0 \
NO_SEND=0 \
./local_deploy/start_position_inference_local.sh --no-rtc
```

先只检查图像和推理时，把 `NO_SEND=0` 改为 `NO_SEND=1`。恢复原幅度只需设置 `POSITION_ACTION_SCALE=1.0`，其余参数照旧。不要在同一组对照中同时改 EMA、请求频率或控制边界。

## 日志与离线验证

`position_session_start` 和请求／发送事件记录 `action_scale`；每次发送记录 `raw_actions`、`post_ema_actions`、`sent_actions`、`action_scale_anchor_joints_rad`，锚点时刻是同条日志的 `capture_ts`。环境参数也保存到 `process.json`。

离线已用最新关闭 RTC 的 25 块实际预测检查 `1.0/0.7/0.5`：归一化夹爪目标及时间戳不变，缩放后目标仍在关节范围内。整块最大关节偏移分别约 `0.290762/0.203533/0.145381rad`。这是完整 50 行目标的偏移统计，不能当作半秒内的真实执行位移。

详见 [离线缩放验收](../tmp/analysis/20261116_no_rtc_action_scale/offline_scale_validation.json)。这些是固定记录输入上的数值检查；真机反馈会改变后续预测，尚未验证实际块数或插入效果提升。
