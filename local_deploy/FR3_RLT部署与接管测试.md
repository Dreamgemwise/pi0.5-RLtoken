# FR3 DROID 笛卡尔 H15：RLT 部署与接管测试

实现日期：2026-11-19。以当前成功的 DROID 笛卡尔 40k/39999 为冻结基线，RLT 适配放在 `examples/fr3_rlt`；原成功入口、模型目录和控制程序保留。

## 当前已完成的部分

- 独立 Python 依赖覆盖环境 `.venv-fr3-rlt`，只读复用已安装依赖，没有在原 `openpi-dev` 内安装/升级包。
- 独立 C++ `build-rlt/cartesian_rlt_robot_server`，模型仍为 H15/15Hz、原生笛卡尔 OTG＋CartesianImpedance。
- 可恢复 Xbox 接管、session/epoch 确认、在途旧推理作废、250ms 租约、明确夹爪意图和退出停止确认。
- 冻结 VLA 特征服务、Stage1 缓存/训练/核验、2048 维 token、XYZ 残差 Actor、Replay 和独立 Learner。
- 实际 5090 录制图验证、固定采样噪声的动作数值对照和临时 WebSocket 往返；没有执行真机动作。

**Stage1 已完成5000步，选用第4750步的最佳 token；当前没有完成本任务在线训练的 Actor。** `tmp/analysis` 的合成 Actor 和只训练两步的 token 是早期接口测试产物，不进入真机命令。下面第一组命令测试的是“原成功模型＋新接管链”，用于先验证接管和采集数据。

完整留出集13个episode、52帧的 token 重建 MSE 为 **0.26697**；该指标衡量特征压缩，不是动作损失或插入成功率。冻结模型的动作在固定噪声下逐元素一致，最大差0；带完整 token 的共享前缀推理约67～69ms。

本轮通过41项Python检查、2项C++检查及9个有效／9个畸形包跨语言校验。实际启动脚本及客户端往返已测试，首个普通请求约72ms；测试服务已关闭，尚未执行真机动作。原先固定噪声预热未覆盖普通请求的编译路径，已补齐两条路径。

验证汇总：[verification.json](../tmp/analysis/20261119_fr3_rlt_deploy/verification.json)；曲线：[Stage1重建损失](../tmp/analysis/20261119_fr3_rlt_deploy/stage1_loss.png)。

## 一次性准备

本机已执行过，重新构建时也可再次运行：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/prepare_fr3_rlt.sh
```

它只准备环境、构建和运行离线测试，不连接机器人或相机。使用独立 `build-rlt`，不覆盖 `build-local` 的原成功控制程序。

## 第一轮：原模型＋Xbox 接管

先退出旧终端4，再停止旧终端2；旧 GPU 模型服务也退出，避免重复占显存。新服务使用 **8014**，机器人仍只允许一个服务占用5555/5556。

### 终端3：原成功模型的独立包装服务

```bash
cd /home/mscape/new_pro/pi0.5

DEPLOY_RUN_ID=fr3_rlt_droid_h15_v1 \
RLT_POLICY_PORT=8014 \
RLT_TOKEN_CHECKPOINT=/home/mscape/new_pro/pi0.5/checkpoints/fr3_rlt_stage1/droid_cartesian_h15_39999_full5000_v2/token_best.npz \
./local_deploy/start_rlt_features_local.sh
```

这组命令加载已训练 token，返回原基线动作和2048维特征；未加载 Actor 时不会修正动作。去掉 `RLT_TOKEN_CHECKPOINT` 可单独对照原基线，metadata 的 `rlt_features_ready=false`。服务会用录制的 episode109 预热后监听端口，不通过真机采图预热。

### 终端2：独立 RLT 笛卡尔控制服务

```bash
cd /home/mscape/new_pro/pi0.5

DEPLOY_RUN_ID=fr3_rlt_droid_h15_v1 \
ROBOT_FCI_IP=172.16.0.2 \
CARTESIAN_MAX_TRANSLATION_VELOCITY=0.05 \
CARTESIAN_MAX_TRANSLATION_ACCELERATION=0.15 \
CARTESIAN_MAX_TRANSLATION_JERK=1.0 \
CARTESIAN_MAX_ROTATION_VELOCITY=0.3 \
CARTESIAN_MAX_ROTATION_ACCELERATION=0.8 \
CARTESIAN_MAX_ROTATION_JERK=4.0 \
./local_deploy/start_rlt_robot_local.sh
```

`F_T_EE` 换算、OTG前视0.08秒和底层阻抗模式沿用原链。只需要离线检查配置时，在脚本末尾加 `--check-config`，不会连接 FCI。

### 终端4：手柄、模型和采集客户端

```bash
cd /home/mscape/new_pro/pi0.5

DEPLOY_RUN_ID=fr3_rlt_droid_h15_v1 \
PROMPT="Insert the red block into the green block" \
XBOX_DEVICE=/dev/input/by-id/usb-BEITONG_BEITONG_D2Z_XINPUT_GAMEPAD-event-joystick \
FRONT_CAMERA=/dev/video0 \
WRIST_CAMERA=/dev/video2 \
ROBOT_HOST=127.0.0.1 \
POLICY_HOST=127.0.0.1 \
RLT_POLICY_PORT=8014 \
REQUEST_HZ=1.5 \
XBOX_LINEAR_SPEED=0.03 \
XBOX_ANGULAR_SPEED=0.20 \
DISPLAY_IMAGES=1 \
CARTESIAN_MAX_ORIENTATION_START_DEG=25.0 \
CARTESIAN_MAX_ORIENTATION_STEP_DEG=25.0 \
CARTESIAN_MAX_ORIENTATION_REPLAN_DEG=25.0 \
./local_deploy/start_rlt_rollout_local.sh
```

图像变换固定为成功配置的 `none/none`。RLT入口三项姿态角差限制现为 **25°**，重规划比较窗口仍为0.5秒；原普通入口的5°设置未修改。客户端启动时释放手柄所有键、摇杆和扳机。上面是本机已只读验证的北通 XInput 手柄路径；更换设备时可省略 `XBOX_DEVICE` 让客户端自动识别。

默认显示 `FR3 RLT - FRONT | WRIST` 窗口，左前视、右腕部，等待开始与推理期间持续刷新。窗口上标明当前IDLE/AUTO/MANUAL与所有者；窗口聚焦时按 `o` 开始、`q`/ESC或关闭窗口退出。也可在终端输入 `o` 回车，或手柄按START。远程无GUI运行时设置 `DISPLAY_IMAGES=0`。

客户端就绪后先保持不动：

| 操作 | 行为 |
|---|---|
| 空闲时按住 RB | 开始纯人工测试；松开后保持，不自动运行模型 |
| START，或终端输入 `o` 回车 | 从空闲开始自动模型 episode |
| 自动运行时按住 RB | 接管；旧计划和在途结果失效 |
| 自动 episode 松开 RB | 受约束减速，冷却0.25秒，再使用新观测恢复策略 |
| 十字键上/下、左/右 | 基坐标 X、Y |
| 右摇杆上/下、左/右 | Z、Yaw |
| 左摇杆左右、上下 | Roll、Pitch |
| LT / RT | 明确闭爪 / 开爪；仅人工控制权有效时生效 |
| 不按扳机 | 保持夹爪，不用实测持物宽度猜测开合意图 |
| LB，或输入 `c` 回车 | 切换插入精修阶段；同时作废旧计划/推理并重新观测 |
| Y / X，或输入 `s` / `f` 回车 | 成功 / 失败并结束当前 episode，保持当前位置 |
| Back，或输入 `p` 回车 | 暂停并结束当前 episode，记录为截断 |
| 输入 `q` 回车、Ctrl+C | 发送永久退出停止并等待确认 |

建议先用空闲 RB 测试纯手动：移动小距离、松杆、松 RB、LT/RT，然后 X 结束；再用 START 运行自动实验。

退出时先停终端4，观察停止确认及终端2制动状态后再停终端2。再次实验重启终端2。Y/X 结束 episode 仅进入可恢复保持，不会自动复位或开爪。

2026-11-20补充：17:59:22那轮因起始10.328°、重规划10.063°超过旧5°阈值停止，现25°不会因这两个数值拦截。随后18:04:04的最新退出是旧控制会话所有权冲突，需要重启终端2和终端4；模型服务已正常运行时可保留终端3。修改客户端文件不会热更新已经运行的旧进程。

本次显示／25°修改通过46项Python检查，并用保存的真实双图在本机桌面实际打开、刷新和关闭预览窗口；没有打开实时相机或发送真机动作。验证记录位于 `tmp/analysis/20261120_rlt_preview_25deg/`。

### 2026-11-20：RB接管闪退修复

11:03和13:18的停止均由人工接管期间的 Ruckig `-111` 位置同步求解失败触发；随后控制端退出，客户端才报夹爪反馈过期和ZMQ发送失败。

修复后，人工目标直接进入连续受约束参考，不再构造66.7ms短曲线，也不使用模型80ms前视。手柄跟踪使用逐轴受约束规划，不要求各轴同时抵达目标；每次更新仍保留参考位置、速度、加速度及离散历史。模型策略保留原时间轴、前视和非故障执行行为。

若位置求解再次返回 `-111`，从尚未提交的同一参考状态执行受约束制动，撤销旧epoch及未发夹爪任务，进入 `PLANNER HOLD`。窗口、状态发布、当前episode及插入阶段标记继续保留；不会把这次保持直接标为任务失败。

- 恢复人工：先松开RB，再重新按住RB。
- 恢复自动：松开RB后，按START或窗口 `o`。
- RB一直按住、旧推理返回或单纯心跳都不能自动恢复运动。
- 切换命令必须确认当前恢复计数；故障前排队的更高epoch切换也会拒绝。推理结果同时校验恢复计数，防止epoch重新使用时误采纳旧结果。
- 其他错误、非法边界、制动本身失败、夹爪故障与租约失效仍按原检查处理；没有放宽25°限制或运动边界。

**修复需重启终端2和终端4才能生效**，模型服务终端3可保留。先退出终端4并等待制动，再停止终端2，按本文原命令重启两者。已完成本机独立编译；需要自行重建时运行 `./local_deploy/prepare_fr3_rlt.sh`。客户端发现旧控制服务缺少恢复反馈会在开始前拒绝运行并提示重启终端2。

本次离线验证包括现场两组连续状态输入、13:18的12个手柄目标、移动/保持/反向、同步失败注入、制动边界、旧包拒绝和显式恢复。现场精确浮点失败尚未自然复现，故障回退使用测试专用注入验证；生产入口没有故障注入选项。尚未通过真机实验验证这次修复。

最终检查：59项Python检查、4项C++检查、9个有效和13个畸形数据包校验全部通过。生产二进制已重新编译，实际入口 `--check-config` 通过且未连接FCI。验证记录：[RB修复verification.json](../tmp/analysis/20261120_rlt_rb_fix/verification.json)。这些离线检查不等同于真机验证。

## 日志和原始数据

默认总目录：

```text
/home/mscape/new_pro/pi0.5/logs/fr3_rlt_droid_h15_v1/
```

每个终端重启都有独立子目录。终端4的 `session/` 包含：

- `rollout.jsonl`：全部请求、接管、采纳确认、实际目标和退出事件。
- `rollout_images/`：两路模型输入图，便于查看。
- `observations/*.npz`：无损双图、原始模型输入、prompt、执行状态和原始时间戳，用于离线特征补齐。
- `episodes/episode_XXXX.jsonl`：已完整结束的独立 episode；写入中为 `.pending`，学习器不读取。
- `rlt_contract.json`：基模与 token 身份；训练和部署必须匹配。

控制端同时记录目标、OTG参考、实测轨迹、夹爪和控制权确认。`last_command_id` 只表示命令被控制端采纳，不表示机械臂物理到位。

## Stage1：训练新的 token

本轮已用当前成功模型完成新的 token 训练，旧关节速度模型的 token 未复用。下列命令用于日后重训；默认输出已存在时会拒绝覆盖，应通过 `RLT_STAGE1_OUTPUT=/新目录` 指定新实验。

完整训练前退出本机 GPU 模型服务。原尺寸 Stage1 在本机24GB显卡实测约18.6GB，不能与VLA推理同卡并行。

```bash
cd /home/mscape/new_pro/pi0.5

RLT_STAGE1_STEPS=5000 \
RLT_FRAMES_PER_EPISODE=4 \
./local_deploy/train_rlt_stage1_local.sh
```

脚本先按 episode 划分训练/验证并缓存特征；缓存进程退出释放 VLA 后，只训练 Encoder/Decoder，不更新 SFT。默认输出：

```text
checkpoints/fr3_rlt_stage1/droid_cartesian_h15_39999_full5000_v2/token_best.npz
```

默认5000步是训练起点，不代表自动获得任务成功能力。检查验证集重建曲线，结合后续 Actor 任务表现评估。完整 token 文件约3GiB；训练目录存在时拒绝覆盖。当前训练时每次评估使用16个验证帧选择 best，训练结束后又独立评估全部52个留出帧，结果如文首。

训练后使用录制数据核验：

```bash
cd /home/mscape/new_pro/pi0.5
source ./local_deploy/rlt_env.sh

"$RLT_PYTHON" examples/fr3_rlt/stage1.py check \
  --token-checkpoint checkpoints/fr3_rlt_stage1/droid_cartesian_h15_39999_full5000_v2/token_best.npz \
  --websocket-port 18014 \
  --output tmp/analysis/fr3_rlt_stage1_verified.json
```

该核验不连接机器人或相机。实际特征服务可加 `RLT_TOKEN_CHECKPOINT=.../token_best.npz` 启动。没有 Actor 时仍按原模型控制，但会返回真实 token 特征。

## Stage2：补齐数据、BC，再评估 Q 学习

短人工接管可能发生在模型推理期间。无损原始输入仍会保存，训练前用新 token 离线补齐特征；这一步不执行任何预测动作。BASE 原计划保留，HUMAN 命令以 C++ 实际采纳目标为准。

采集需要学习的插入纠正前，按 LB 或输入 `c` 标记精修阶段；非精修段不进入首版训练。人工 `hold` 意图不会被误解为开爪，即便其第8维为初始未知意图占位；旋转和明确开合仍按实际记录单独处理。

离线补齐命令如下，输入是终端4真实记录的 `session/episodes`，不能使用历史 JPEG 日志冒充无损输入：

```bash
cd /home/mscape/new_pro/pi0.5

RLT_EPISODES_DIR=/实际终端4目录/session/episodes \
RLT_BACKFILL_OUTPUT=/home/mscape/new_pro/pi0.5/datasets/rlt_insert_corrected_v1 \
./local_deploy/backfill_rlt_episodes_local.sh
```

补齐结果写到新目录，不覆盖原始 episode。模型/特征训练、离线补齐使用GPU，不能与另一个大模型训练进程并行争用本机显存。

完成特征补齐后，用该目录的身份文件和已结束 episode 训练：

```bash
cd /home/mscape/new_pro/pi0.5

RLT_EPISODES_DIR=/实际的补齐后episode目录 \
RLT_CONTRACT_JSON=/该目录/rlt_contract.json \
RLT_ACTOR_OUTPUT=/home/mscape/new_pro/pi0.5/checkpoints/fr3_rlt_actor/insert_xyz_v1 \
RLT_ACTOR_UPDATES=1000 \
RLT_Q_WEIGHT=0 \
./local_deploy/train_rlt_actor_local.sh
```

先用 BC（`RLT_Q_WEIGHT=0`）确认能学习人工纠正；在线 Q 学习需显式指定正的 Q 权重。`--watch` 在独立 CPU 学习进程中读取新完成的数据，`--resume` 恢复优化器和 Critic。不能只根据 Critic loss 下降判断插入成功。当前 tick Critic 使用局部执行状态和采样目标，仍是局部动力学近似；跨新计划/接管边界的数据不拼接，尚未通过本任务在线回报验证。

首版 Actor 每行只在原计划附近修正 XYZ，默认每轴±3mm，姿态与夹爪仍取原 VLA。需要旋转、重抓或超过其范围的人工纠正会记录并排除出这个 XYZ 头的监督；不要通过混入这些标签强行训练。

部署训练好的 Actor 时，终端3设置匹配 token，终端4额外设置：

```bash
RLT_ACTOR_CHECKPOINT=/实际Actor训练目录/actor.npz
```

它需要与同一次启动命令连用。Actor 只在 LB/c 标记的插入阶段启用；新快照只在下一 episode 加载。身份不匹配时拒绝运行。

## 回到原成功版本

先退出新的终端4和终端2；再停止新的8014模型服务，按照 [原成功参数](./DROID笛卡尔40k_1.5Hz成功参数.md) 启动8013与 `build-local` 控制链。

新接口需要独立 RLT 控制服务，普通客户端不能向它发送裸 chunk；RLT 客户端也不能向原普通控制服务发送接管消息。

## 参考与实现边界

主要参考：Yyshadow/openpi-RLT，提交 `c1e40ac360185778c98cf20da2820e22d2d415e7`。Encoder/Decoder 来源说明保留在 `rl_token.py`；机器人适配、XYZ残差、时间对齐Replay和手柄执行器为本项目新增。

次要参考：Xuan-waves/ur3e_rl 的插入阶段 gate 和 XYZ 残差设计。没有引入其 SmolVLA、UR RTDE 或 ROS 执行链。旧 `/home/mscape/pick/rlt-openpi-zhshen_jax` 仅参考手柄交互，没有复用旧模型、DIK、关节速度协议和旧 Replay。

实现检查证明的是接口、数值一致性及离线逻辑；真实接管手感、自主插入提升和在线RL收敛仍需本任务实验验证。
