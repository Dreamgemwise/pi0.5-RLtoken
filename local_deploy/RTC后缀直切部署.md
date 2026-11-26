# RTC 后缀直切：Joint＋连续 OTG

当前入口（2026-11-13）：服务器 20k 关节位置模型，位置链使用 `rtc_suffix` 模式。旧长平均基线仍可显式选择 `blend`。

```text
实际关节状态＋两路图像
→ RTC 生成 50×8 绝对位置动作
→ 按 capture 时间戳跳过已过期部分
→ 切换新块后缀，不平均新旧位置目标
→ 保留当前 q/v/a 状态的连续 OTG
→ JointImpedance
```

新链路禁用生成后 EMA：`POSITION_EMA_BLEND=0`；alpha=0.35 在 blend=0 时不起作用。保留 RTC 引导和原物理动态边界。`rtc_suffix` 要求控制端 `joint`、两端 `otg`、开启 RTC、无有效生成后 EMA。控制端与客户端必须成套重启并选择相同队列模式。

## 构建与离线核验

先退出旧终端4，再退出旧终端2。下面构建不连接机器人：

```bash
cd /home/mscape/new_pro/pi0.5
source ./local_deploy/env_local.sh

conda run --no-capture-output -n fr3-realtime-libfranka \
  cmake -S examples/fr3_realtime_libfranka \
  -B examples/fr3_realtime_libfranka/build-local \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON

conda run --no-capture-output -n fr3-realtime-libfranka \
  cmake --build examples/fr3_realtime_libfranka/build-local -j4

conda run --no-capture-output -n fr3-realtime-libfranka \
  ctest --test-dir examples/fr3_realtime_libfranka/build-local --output-on-failure
```

只核对控制配置、不连接机器人的命令：

```bash
cd /home/mscape/new_pro/pi0.5
POSITION_QUEUE_MODE=rtc_suffix \
CONTROLLER_MODE=joint \
POSITION_REFERENCE_MODE=otg \
DYNAMICS_FACTOR=0.2 \
POSITION_ACCELERATION_FACTOR=0.1 \
POSITION_JERK_FACTOR=0.04 \
./local_deploy/start_robot_position_server_local.sh --check-config
```

## 完整三终端命令

以下从本轮已准备好的机器人与物体状态开始，不自动调用复位或开爪脚本。夹爪反馈、新鲜度检查及既有首次闭合锁保持有效。可先创建新日志目录：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/new_log_run.sh rtc_suffix_server_20k
```

终端2：新后缀控制服务。速度/加速度/jerk 因子显式保持 `0.2/0.1/0.04`，前瞻保持80 ms。

```bash
cd /home/mscape/new_pro/pi0.5

ROBOT_FCI_IP=172.16.0.2 \
FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local \
POSITION_QUEUE_MODE=rtc_suffix \
CONTROLLER_MODE=joint \
POSITION_REFERENCE_MODE=otg \
DYNAMICS_FACTOR=0.2 \
POSITION_ACCELERATION_FACTOR=0.1 \
POSITION_JERK_FACTOR=0.04 \
POSITION_LOOKAHEAD_SEC=0.08 \
GRIPPER_STATE_TIMEOUT=0.25 \
./local_deploy/start_robot_position_server_local.sh
```

终端3：同一个服务器20k、19999 checkpoint，端口8012。已有对应策略服务可以复用；模型和 RTC 引导15/0.3不变。重启时先退出原策略服务，脚本不会自动停止旧服务或另选端口。

```bash
cd /home/mscape/new_pro/pi0.5

POSITION_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_joint_position_server/insert_joint_position_pi05_base_server_20k_v1/19999 \
POSITION_POLICY_PORT=8012 \
RTC_EXECUTE_HORIZON=15 \
RTC_GUIDANCE=0.3 \
./local_deploy/start_position_policy_local.sh
```

终端4：相机＋RTC推理，生成后 EMA 关闭。`NO_SEND=0` 表示发送动作；只预览时改成 `NO_SEND=1`。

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
POSITION_QUEUE_MODE=rtc_suffix \
POSITION_REFERENCE_MODE=otg \
GRIPPER_STATE_TIMEOUT=0.25 \
REQUEST_HZ=3.0 \
POSITION_EMA_ALPHA=0.35 \
POSITION_EMA_BLEND=0 \
BOUNDARY_BLEND_STEPS=0 \
RTC_EXECUTE_HORIZON=15 \
RTC_GUIDANCE=0.3 \
NO_SEND=0 \
./local_deploy/start_position_inference_local.sh
```

相机编号变化时，用 `python3 examples/fr3_realtime/camera_preflight.py --list` 查询视频节点，再修改上述相机路径。

## 执行含义与核验范围

- 动作目标时间轴仍为15 Hz、H=50；第 i 行截止时间是 `t_capture+(i+1)/15`。不会把新块第0行移到到达时刻重新执行。
- 重规划约3 Hz，一个块正常驻留约 `0.333 s≈5` 个动作时间间隔。这是异步滚动执行，不是等待5个 waypoint 到位或停稳后再推理。
- `RTC_EXECUTE_HORIZON=15` 暂时保留既有语义：当前采样器的旧前缀引导结束边界，不表示强制执行15行。
- 过期部分按实际采纳时刻跳过，新后缀不再经过43–44结点的 C++ 旧目标平均；上述命令也关闭了生成后 EMA。
- 块切换不重置 OTG q/v/a。期望目标允许变化，发送参考仍受速度、加速度、jerk、关节位置及故障检查约束。采用新目标不表示已按原时戳到达目标。
- 端到端年龄及采纳时刻仍需用本轮日志核验。取消平均不是不可达近端点的补偿，也不是插入成功的保证。

构建和离线测试核验软件语义及动态边界，不等于已完成新链路的真机插入实验。

## 本次已完成的验证与日志标记

2026-11-13 已在本机重新编译 `build-local/robot_server`；16/16 项 CTest、61/61 项相关客户端/启动参数 pytest 通过。真实启动脚本的 `--check-config` 运行成功，输出 `position_queue_mode=rtc_suffix`、`joint`、`otg` 和 `robot_connection_created=false`。

另用最近三次及15:51完整实验的61个块的原始模型输出，复用生产后缀构造和OTG代码，运行保持最终目标/中途制动两种离线回放，8/8通过。核验了新后缀结点保持原值、融合时长为0、采纳不改变OTG q/v/a及差分历史，发送参考的速度/加速度/jerk不越配置边界；保持模式最终收敛，制动模式速度最终归零。完整记录见 `tmp/analysis/20261113_rtc_suffix/verification.json`。

回放按原日志接收时刻近似采纳，采用SDK离线速度边界，不重跑模型或模拟接触；它不证明实际孔口可以插入。新目标曲线在换块时允许跳变，记录中最大约3.19°，实际发送参考由连续OTG接入。这也意味着取消长平均后，OTG仍可能需要时间追赶目标。

启动后应看到：

```text
Trajectory: queue_mode=rtc_suffix; ... no old/new averaging; OTG q/v/a preserved
position chunk ... queue=rtc_suffix ema=False ...
```

控制端每块 `position_plan_adopted` 事件包含 `queue_mode`、`overlap_sec=0`、真实 `adoption_ts`、`adoption_age_ms` 和零基 `first_row`；CSV新增 `position_queue_mode`、`position_adoption_ts_unix`、`position_adoption_age_sec`、`position_first_row`。客户端另记观测到发送的年龄和带10 ms传输/采纳余量的延迟预算；它是估计值，不冒充真实采纳时刻。下一次请求的冻结行数可因完整年龄变为3，生成软引导终点15保持原值。

## 恢复旧长平均对照

重启终端2时，将上述命令中的队列模式改成 `POSITION_QUEUE_MODE=blend`，并明确加入 `POSITION_OVERLAP_STEPS=0`、`POSITION_MIN_OVERLAP_STEPS=4`。

重启终端4时，也改成 `POSITION_QUEUE_MODE=blend`，将 EMA 改回显式 `POSITION_EMA_ALPHA=0.35`、`POSITION_EMA_BLEND=0.35`。其余参数保持一致，不能只改一端队列模式。

`POSITION_OVERLAP_STEPS=0` 在旧 blend 模式仍表示自动长重叠，不表示关闭平均。旧1.5 Hz启动 wrappers通过 profile 显式选择 `blend`，保留原1.5 Hz＋5结点融合实验含义。
