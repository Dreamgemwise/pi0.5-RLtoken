# 关节模型 scale=0.7：完整多终端启动命令

本文件对应这组配置：**关节位置模型19999、JointImpedance、连续关节OTG、blend队列、请求2Hz、EMA .35/.35、动作尺度 .7、RTC关闭**。模型服务使用8012端口。

```text
前视＋腕部图像＋实际关节角＋夹爪状态
→ π0.5关节位置模型：50行绝对关节角＋夹爪，15Hz
→ 双向EMA（alpha=.35，blend=.35）
→ 七轴关节位移缩放0.7，夹爪列不缩放
→ C++按时间对齐融合新旧队列（blend）
→ 连续关节OTG（速度／加速度／jerk因子 .2/.1/.04）
→ JointPositions＋JointImpedance
```

## 一、启动顺序

先退出旧终端4动作客户端、旧终端2控制服务，以及准备替换的GPU策略服务。机器人控制服务共用5555／5556端口，不能同时启动两套。依次运行终端3、终端2、终端4；每段命令都可以独立复制。

### 终端3：加载关节位置模型

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/new_log_run.sh joint_position_scale07_no_rtc_20k

POSITION_POLICY_PORT=8012 \
POSITION_CONFIG=pi05_fr3_insert_joint_position_rtc \
POSITION_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_joint_position_server/insert_joint_position_pi05_base_server_20k_v1/19999 \
./local_deploy/start_position_policy_local.sh
```

等待策略服务监听8012。这里明确使用关节位置模型，不是8013的末端位姿模型。

如果同一模型、同一配置的8012服务已经运行，可以直接复用。策略配置虽具备RTC能力，本文件终端4通过 `--no-rtc` 关闭本轮RTC采样引导；不能仅看服务 metadata 的 `rtc_enabled=true` 判断请求用了RTC。

### 终端2：关节OTG与关节阻抗

```bash
cd /home/mscape/new_pro/pi0.5

ROBOT_FCI_IP=172.16.0.2 \
FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local \
CONTROLLER_MODE=joint \
POSITION_QUEUE_MODE=blend \
POSITION_REFERENCE_MODE=otg \
DYNAMICS_FACTOR=0.2 \
POSITION_ACCELERATION_FACTOR=0.1 \
POSITION_JERK_FACTOR=0.04 \
POSITION_LOOKAHEAD_SEC=0.08 \
POSITION_OVERLAP_STEPS=0 \
POSITION_MIN_OVERLAP_STEPS=4 \
GRIPPER_STATE_TIMEOUT=0.25 \
./local_deploy/start_robot_position_server_local.sh
```

核对启动输出：

```text
Action space: joint_position
Internal controller: joint impedance
```

展开命令应包含：

```text
--position-reference-mode otg
--position-queue-mode blend
--dynamics-factor 0.2
--position-acceleration-factor 0.1
--position-jerk-factor 0.04
```

`POSITION_OVERLAP_STEPS=0` 表示自动选择可重叠部分，不是关闭C++队列融合。必须显式设置 `POSITION_QUEUE_MODE=blend`，覆盖启动脚本的默认 `rtc_suffix`。

### 终端4：推理、缩放并发送动作

下面保留所选终端4命令的参数：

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

首次推理可能包含十余秒的编译预热，过期结果会丢弃，不会发送。后续重点核对实际推理耗时、观测年龄、chunk采纳和机器人状态。

## 二、缩放公式

对每块先校验模型输出、执行原有EMA，然后计算：

```text
q_send[k] = q_obs + 0.7 × (q_after_EMA[k] − q_obs)
gripper_send[k] = gripper_after_EMA[k]
```

- `q_obs` 是本次输入观测的七轴原始硬件角度，整块共用同一个锚点。
- 相对锚点的关节位移保留70%，不是将绝对关节角直接乘0.7，也不做速度积分。
- 模型输入第7轴有训练约定的π/4偏置；缩放锚点与输出均使用原始硬件角度，不对它们应用模型输入偏置。
- 夹爪不参与尺度缩放，但仍经过原有EMA及控制端首次闭合锁等处理。因此“不缩放夹爪”不代表取消已有夹爪后处理。
- 频率、动作时间戳和关节OTG边界不因尺度参数自动改变。

缩小关节位移可能延长某一阶段的运行，但不保证多执行多少个chunk、降低接触力或提高插入成功率。夹爪时间轴保持原样，手臂位移变小时可能尚未到达原抓取位置就收到闭合指令，需要通过日志和图像核对。

## 三、参数速查

| 参数 | 本文件设置 | 含义 |
| --- | ---: | --- |
| 模型 | 关节位置19999 | 输出绝对关节角，不是关节速度或法兰位姿 |
| 模型端口 | 8012 | 与末端模型8013区分 |
| 模型动作时钟 | 15Hz，H50 | 每行约66.67ms，完整预测约3.33秒 |
| `REQUEST_HZ` | 2.0 | 每约0.5秒申请新块，非同步逐行等待到位 |
| `POSITION_EMA_ALPHA` | 0.35 | 双向EMA的更新系数 |
| `POSITION_EMA_BLEND` | 0.35 | 原始动作与EMA结果的混合比例 |
| `POSITION_ACTION_SCALE` | 0.7 | 缩小七轴相对观测的位移 |
| `POSITION_QUEUE_MODE` | blend | 控制端仍融合新旧计划 |
| `POSITION_REFERENCE_MODE` | otg | 连续受约束关节参考 |
| `CONTROLLER_MODE` | joint | 内部关节阻抗 |
| `DYNAMICS_FACTOR` | 0.2 | 关节速度边界因子 |
| 加速度／jerk因子 | 0.1／0.04 | 独立关节动态边界 |
| `POSITION_LOOKAHEAD_SEC` | 0.08 | OTG跟踪前视，不是推理提前申请时间 |
| `BOUNDARY_BLEND_STEPS` | 0 | 关闭客户端边界融合，C++ blend仍保留 |
| `--no-rtc` | 已传入 | 本轮普通模型采样，不传执行前缀 |

单块实际执行几行由推理、采纳和换块时间决定。2Hz不代表每次执行完整50行，也不代表每个目标都实际到位。关节OTG及融合会进一步改变实际参考轨迹。

## 四、预览、恢复与退出

**只预览：** 将终端4中的 `NO_SEND=0` 改为 `NO_SEND=1`，其余参数保持不变。仍需终端2提供实时状态，预览只推理和记录，不发送动作。没有图形界面时可另设 `DISPLAY_IMAGES=0`。

**恢复原幅度：** 停止终端4，将 `POSITION_ACTION_SCALE=0.7` 改为 `POSITION_ACTION_SCALE=1.0` 后重新启动，其余参数不变。1.0只恢复EMA后目标的原始幅度，不会关闭EMA、C++ blend或OTG。恢复时仍保留 `--no-rtc`，避免同时改变对照条件。

**退出：** 先停止终端4，再停止终端2；终端3可按需停止。如果机器人已因反射保护退出，客户端可能随后报告状态陈旧，这属于后续现象。下一次实验重启终端2，以清除旧客户端的动作所有权。

本文件使用原有碰撞保护设置及已有阻抗刚度，不修改20N阈值，也不会自动复位或清除机器人错误。

## 五、日志与核验

启动终端3前的 `new_log_run.sh` 为本轮选择日志目录。各终端重启会生成独立组件子目录，主要查看：

| 组件 | 文件 | 关注内容 |
| --- | --- | --- |
| 终端3策略服务 | `position_policy.jsonl`、`terminal.log` | 模型加载、输入状态、原始动作、推理耗时 |
| 终端2控制服务 | `robot_state.csv`、`.events.jsonl`、`.actions.csv`、`terminal.log` | 实际采纳、参考与实测位置、外力、保护原因 |
| 终端4推理客户端 | `position_inference.jsonl`、`position_inference_images/` | 原始／EMA后／发送动作、尺度锚点、保存图像、观测年龄 |
| 每个组件 | `process.json` | 展开命令、环境参数、起止时间与退出码 |

每次发送事件应记录 `action_scale=0.7`，并包含 `raw_actions`、`post_ema_actions`、`sent_actions`、`action_scale_anchor_joints_rad`。尺度锚点时刻是同条日志的 `capture_ts`。判断真实执行块数应查看控制端采纳和servo记录，不能只数客户端发送行。

最初开发时已有81项相关检查和25块预测的离线尺度核验；本次只是整理文档，没有重新运行这些测试。原记录中“尚未做真机测试”是当时状态，之后已有scale=.7真机实验：13:07一轮实际采纳30块，最后卡在孔口／边缘并触发 `cartesian_reflex`，因此目前不能声称该参数已经改善插入成功率。

相关记录：

- [缩放定义与原始离线核验](无RTC运动尺度对照.md)
- [离线尺度核验数据](../tmp/analysis/20261116_no_rtc_action_scale/offline_scale_validation.json)
- [13:07 scale=.7实验分析](../tmp/analysis/20261116_130723_latest/本轮分析.md)

本次仅新增这份Markdown，没有启动模型、相机或机器人服务。
