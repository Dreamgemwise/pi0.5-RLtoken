# Base40k 完整动作 Chunk RLT 独立部署

> 本文保留原机现场命令与初始化状态。源码克隆不包含这些环境和资产；请先按仓库中 `deployments/base40k_rlt/SOURCE_SETUP.md` 重建，再把下方绝对目录换成自己的部署目录。新机器必须初始化自己的 Actor。

本入口冻结已经微调成功的 **Base40k H50 笛卡尔 VLA** 和已有视觉 Token，使用原始 `Yyshadow/openpi-RLT` 的 ChunkActor / TwinCritic 训练完整动作。Actor 直接生成 **10×8 绝对法兰位置、xyzw 四元数、夹爪闭合比例**，不与 Base 动作相加，也不经过旧 XYZ 残差 Actor。

网络源码固定在上游 commit `c1e40ac360185778c98cf20da2820e22d2d415e7`，保留来源记录和许可证。FR3 适配包括8维绝对位姿的分位数归一化、30维控制状态、C10执行确认和终止前缀mask；没有照搬上游仅适用于关节动作的 delta penalty。这是原始完整动作 RLT 方法的 FR3 适配。

唯一运行根目录：

```text
/home/mscape/new_pro/pi0.5/deployments/base40k_rlt
```

请使用该目录中的脚本。开发目录中的入口没有完整部署资产，会主动拒绝运行。以下操作复用独立环境、冻结模型和 Token；不启动旧残差控制器，不修改纯 Base / DROID 测试链路。本文命令仅经过离线检查，尚未执行本次新链路的真机动作。

## 模型到执行

```text
最新双目左目图像 + 实际关节状态 + 当前控制参考状态
  → 冻结 Base40k：H50×8 参考动作 + 冻结视觉 Token：z_rl[2048]
  → warmup：直接选择 Base 前10行
    ready后：ChunkActor(z_rl, proprio[30], Base前10行) 直接生成10×8
  → 四元数归一化、工作空间及25°姿态连续性检查
  → 法兰目标转EE目标
  → 连续笛卡尔受约束轨迹，保留当前位置/速度/加速度
  → CartesianPose + CartesianImpedance
  → C++确认10行时间轴消费完毕
  → 重新采集新鲜图像/状态，开始下一次推理
```

- 每块实际选择 **10 行，15 Hz，时间轴约 0.6667 秒**。没有 RTC 冻结区、输出 EMA、新旧队列平均或动作残差相加。Base 原始 H50 后40行不在这一块执行。
- `completed_rows=10 / horizon_consumed` 确认的是10行对应时间已经过去，**不代表实际机械臂已经精确到达第10个目标，也不代表夹爪机械动作完成**。下一次推理还会带来采图、网络、模型延迟，因此块间决策频率低于1.5 Hz，不能再用旧 `REQUEST_HZ` 理解本入口。
- 底层轨迹保留 **80 ms lookahead** 和已有速度、加速度、jerk限制；它仍可能改变实际跟踪时序。这次没有实现逐目标到位等待。
- 夹爪沿当前行发出指令：第0行在块开始时就可下发，而该行位置目标位于第一个15 Hz区间末端，因此相对于这一目标时间可能提前约 **66.7 ms**；实际跟踪滞后还会增加位置和夹取之间的差异。这次没有取消该继承行为。
- **继承首次闭爪后不自动松开的锁**；模型可直接输出完整8维，但自动执行的开爪命令仍受该锁约束。正常复位会开爪、清理锁，再返回数据集初始位置。
- 仍保留机器人保护、反馈新鲜度、所有权租约和轨迹限制。完整8维输出不等于绕过这些限制。

## 首次初始化：终端1

先停止旧机器人控制器和旧推理客户端，使用新日志批次。以下脚本默认批次均为 `base40k_chunk_rlt_v1`，不能把旧残差 episode 放进这个目录。

**本机已在2026-11-25完成初始化与恢复入口检查，当前0个有效块、0次更新、`ready=False`。现在只运行下面的状态查询，然后从终端3开始；不要重复初始化。**

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt

./local_deploy/base40k_rlt/train_chunk.sh --check-status
```

仅在未来创建全新空输出目录时运行 `./local_deploy/base40k_rlt/train_chunk.sh --initialize`。初始化只在 CPU 创建随机 Actor、随机 Critic、优化器和绑定信息，不加载随机 Actor 执行机器人动作。已有目录不会覆盖；重启请使用下方的恢复训练命令。

新输出目录：

```text
checkpoints/rlt_chunk/base40k_c10_v1/
  actor.npz          # 原子发布的独立完整动作Actor
  learner.npz        # Actor/Critic/target/优化器/RNG/步数/回放摘要/更新预算
  contract.json      # 冻结Base来源SHA身份和Token SHA身份
  initialization.json
```

## 终端3：冻结 Base40k + Token 特征服务

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt

BASE40K_RLT_RUN_ID=base40k_chunk_rlt_v1 \
./local_deploy/base40k_rlt/start_features.sh
```

等待监听 **127.0.0.1:8024**。沿用已有训练好的 `checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz`。本入口仅复用其冻结 VLA/Token 特征服务；不会加载旧残差 Actor。首次编译可能较慢。

## 终端2：独立 C10 笛卡尔控制器

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt

ROBOT_FCI_IP=172.16.0.2 \
CARTESIAN_MAX_TRANSLATION_VELOCITY=0.05 \
CARTESIAN_MAX_TRANSLATION_ACCELERATION=0.15 \
CARTESIAN_MAX_TRANSLATION_JERK=1.0 \
CARTESIAN_MAX_ROTATION_VELOCITY=0.3 \
CARTESIAN_MAX_ROTATION_ACCELERATION=0.8 \
CARTESIAN_MAX_ROTATION_JERK=4.0 \
./local_deploy/base40k_rlt/start_chunk_robot.sh
```

专用二进制为 `examples/fr3_realtime_libfranka/build-chunk-rlt-base40k/cartesian_chunk_rlt_robot_server`，状态/动作端口 **5575/5576**，协议 `fr3_base40k_chunk_rlt_v2`。不会接受旧 H50/旧残差控制报文。

## 终端4：显示双相机并自主收集 / 执行

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt

PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 \
WRIST_CAMERA=/dev/video2 \
ROBOT_HOST=127.0.0.1 \
POLICY_HOST=127.0.0.1 \
DISPLAY_IMAGES=1 \
NO_SEND=0 \
./local_deploy/base40k_rlt/start_chunk_rollout.sh
```

默认 `task_mode=full_task`：整条抓取和插入任务均标为训练有效阶段。等待显示就绪后按 **手柄 START** 开始；也可以在终端4输入 **`o` 后回车**。启动后不会自行开始动作。

本版本只自主执行，**RB不会接管，摇杆不发送人工动作**。如果只用键盘，在命令结尾附加 `--no-gamepad`。`DISPLAY_IMAGES=0` 会明确传 `--no-display`。本入口没有 `NO_SEND` 预览功能，设为1会直接拒绝启动，不会发送动作。

| 操作 | 手柄 | 终端4输入后回车 / 相机窗口按键 |
|---|---|---|
| 开始一条 | START | `o` |
| 成功标签并停止本条 | Y | `s` |
| 失败标签并停止本条 | X | `f` |
| 中断、保持，不标成功/失败终态 | Back | `p` |
| 本条结束后复位 | B | `r` |
| 切换训练有效阶段 | LB | `c` |
| 退出客户端 | — | `q` |

默认 `full_task` 请保持有效阶段开启，不需要按 LB。只有明确希望仅对插入阶段学习时，改用 `BASE40K_CHUNK_TASK_MODE=critical_phase`，到插入阶段再按 LB/c 开启。Y/X是人工结果标签，系统不会根据按键自动验证是否真正插入。

Y/X后先请求保持、等待控制器确认停止，再采集真实终态和冻结模型参考，最后将本条 `.pending` 原子改名为 `episode_*.jsonl`。等待 `Episode saved` 再复位或开始下一条。中途停止时，只有有控制器确认、停止确认、新鲜终态的末块已执行前缀可带终态奖励；未执行尾部不虚构成功奖励。

## 终端5：CPU在线学习 / 恢复

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt

./local_deploy/base40k_rlt/train_chunk.sh
```

该命令实际调用新 `examples.fr3_rlt_chunk.learn --watch --resume`。只扫描 `logs/base40k_chunk_rlt_v1/` 下原子完成的新格式 episode；旧残差格式、不同 VLA/Token 身份和修改过的已导入 episode 会被拒绝。

默认训练设置：C10×8；Actor/Critic隐藏层256×2；Actor和Critic学习率 `1e-4`；标准差 `0.002`（归一化动作空间）；整块参考 dropout `0.5`；`gamma=0.99`；target `tau=0.005`；每2次Critic更新1次Actor；batch128；每新增有效块增加5次更新预算。Actor目标为 BC参考约束减Q值，warmup权重 `10 / 0.1`，之后 `5 / 0.1`。

必须同时满足 **至少600个有效chunk，且完成20,000次warmup更新** 才 `ready=True`。此前机器人全部执行冻结Base前10行；随机或未完成warmup的Actor不会执行。每行按确认执行前缀mask计算奖励、BC和Q；完整块按 `gamma^10`，已确认终态的n行前缀按 `gamma^n`。

600是有效块数，不是episode数。当前训练入口默认总更新上限100,000；不够数据或持久化预算用尽就等待新episode。训练保存导入文件摘要、预算、优化器和RNG，重复重启不会给同一数据重复发预算。

训练文件会持续更新，但**终端4只在episode之间重新加载Actor**，同一条任务中保持版本不变。状态可在终端1查看：

```bash
./local_deploy/base40k_rlt/train_chunk.sh --check-status
```

确定性测试时在终端4命令末尾附加 `--eval`，关闭Actor采样噪声；该选项不会跳过600块/20k门槛。

## 终端1：同一服务中一键复位

本条结束并显示 `Episode saved` 后：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt

./local_deploy/base40k_rlt/reset_chunk.sh
./local_deploy/base40k_rlt/reset_chunk.sh status
```

命令仅通过独立 **`run/chunk_control.sock`** 联系已运行的终端4；不启动第二个FCI控制器。复位先保持、开爪、清理闭爪锁，抬升脱离，然后返回123条insert数据统计选出的 **episode109 / frame0** 原始关节位置，等待稳定确认。不是只抬升5cm。无需关闭模型服务或终端2/4。

```text
[0.09255766123533249, 0.01652565412223339, 0.23077096045017242,
 -2.3538546562194824, -0.030089683830738068, 2.2036571502685547,
 1.3130764961242676]
```

正在episode中会拒绝复位，先Y/X或Back/p结束。复位中按Back/p或运行 `reset_chunk.sh cancel` 可请求取消；等待复位状态 `complete` 后重新摆好物体，再按START/o开始下一条。

## 日志和退出

本轮五个终端日志都位于独立部署的 `logs/base40k_chunk_rlt_v1/`。终端4下 `session/episodes/episode_*.jsonl` 是学习输入；`session/observations/` 保存无损双相机和观测，`session/rollout.jsonl` 保存主流程。终端2保存目标行、执行时钟、测量位姿、控制参考、夹爪反馈和异常。

退出先在终端4按q，等待保持/制动，再结束终端2；模型服务和CPU训练可按需要独立停止。后续恢复无需重新初始化Actor，按本文终端3、2、4、5重新启动即可。
