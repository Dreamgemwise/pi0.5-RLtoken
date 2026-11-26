# Base40k 在线 RLT 独立入口

运行目录固定为 `/home/mscape/new_pro/pi0.5/deployments/base40k_rlt`。开发目录中的这些脚本仅作为源文件保存，不能直接启动。独立目录内有自己的 Python、模型权重、源码、控制二进制、token、Actor、录制数据及日志；启动前核验封存清单。旧 DROID 入口与本目录分别维护。

模型固定为 Base40k 视觉全量＋动作专家全量＋语言 LoRA16，检查点39999，输入是当前关节状态＋夹爪＋双相机，输出50×8绝对法兰位姿与夹爪。`0.5Hz` 是请求频率；动作时间轴仍为15Hz。控制是法兰转换EE、连续笛卡尔OTG、CartesianPose＋CartesianImpedance，保留q/v/a连续性；RTC、输出EMA和队列平均关闭。

| 部件 | 本目录设置 |
|---|---|
| 特征/模型服务 | 8024 |
| 机器人状态/动作 | 5575 / 5576 |
| wire版本 | `fr3_base40k_rlt_v1` |
| 请求频率 | 默认0.5Hz |
| 姿态起始/步间/重规划检查 | 默认25° |
| 纯Base成功链路 | 位于另一个 `deployments/base40k_baseline`，不用本目录 |
| 共享硬件互斥锁 | `/tmp/fr3_fci_172_16_0_2.lock` |

旧 `RLT_*` 资产变量及不匹配的模型配置/端口变量会被拒绝。若之前在终端export过它们，应先unset，再启动这里的命令。

启动脚本的模型、端口、数据与输出路径由本目录配置；命令行不能覆盖这些参数。直接运行本目录Python入口也不接受参数名缩写，并拒绝本目录之外的资产路径（包括指向外部的符号链接）。需要选用另一套本目录内训练资产时，使用下面的 `BASE40K_RLT_*` 环境变量。

动作生成直接调用普通Base的 `base.infer`，Token特征另外提取；部署入口显式关闭共享前缀采样优化，避免维护两套动作采样实现。

## 清空旧在线修正后，从纯Base自主采集开始

2026-11-20已将旧在线session与Actor/Critic/优化器/metrics移到本部署的`archives/online_reset_20261120_202826/`，归档位于学习器默认扫描的`logs/`之外。原Actor路径重新初始化为0步、零残差；原Base40k、123集训练数据、Stage1 Token和控制参数保留。本轮先采集，不启动终端5学习器。

终端2仍使用`start_robot.sh`，可设置`BASE40K_RLT_RUN_ID=base40k_base_collect_v2`把新日志归到同一轮。终端4改用下面的入口；它显式清空继承的Actor检查点变量，因此只发送Base输出：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 WRIST_CAMERA=/dev/video2 \
REQUEST_HZ=0.5 DISPLAY_IMAGES=1 NO_SEND=0 \
./local_deploy/base40k_rlt/start_base_collection.sh
```

按START自主开始，成功按Y、失败按X，结束后按B复位。当前采集不做人工动作纠正；成功和失败原始记录均保存，后续再筛选自主成功轨迹。窗口预览、结果按键和一键复位继续使用；此入口不启动训练。后文的Actor与在线训练命令保留供修复回放、另行验证后使用。

## 三终端启动

先退出上一轮推理与控制服务。以下命令本身不复位，终端4启动后等待明确按键才开始动作。

终端3：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
./local_deploy/base40k_rlt/start_features.sh
```

等待服务就绪。Base专用token默认路径是 `checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz`。该token缺失时，只能运行冻结Base与接管采集；日志明确记录token未就绪，不能加载Actor产生RL残差。采集保存原始模型输入，之后可补算特征。

终端2：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
ROBOT_FCI_IP=172.16.0.2 \
./local_deploy/base40k_rlt/start_robot.sh
```

控制默认参数与成功Base链路相同：平移速度0.05m/s、加速度0.15m/s²、jerk1.0m/s³；旋转0.3rad/s、0.8rad/s²、4.0rad/s³；前视0.08秒。服务检查所有旧机器人端口及独立硬件锁，防止两个服务同时控制同一台机器人。

终端4：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 WRIST_CAMERA=/dev/video2 \
REQUEST_HZ=0.5 DISPLAY_IMAGES=1 \
./local_deploy/base40k_rlt/start_rollout.sh
```

相机沿用已封存的HD720、YUYV、LEFT参数名与裁切代码；没有改动左右目映射。窗口持续显示FRONT和WRIST，预览频率独立于0.5Hz推理请求。

加载本目录训练得到的Actor时，在终端4增加：

```bash
BASE40K_RLT_ACTOR_CHECKPOINT=/home/mscape/new_pro/pi0.5/deployments/base40k_rlt/checkpoints/rlt_actor/base40k_h50_v1/actor.npz \
./local_deploy/base40k_rlt/start_rollout.sh
```

Actor必须同时匹配本目录Base权重身份与token身份。文件不存在、旧DROID格式或契约不匹配均退出，不会换模型继续运行。Actor只在显式开启插入阶段后生效；未设置Actor时始终是冻结Base输出。

## 手柄与数据

- START / 窗口`o`：开始一条自动episode。
- 按住RB：人工接管；松开后保持0.25秒，再读取新观测重新推理。
- LB / `c`：切换插入关键阶段；只有此阶段Actor可施加XYZ残差。
- Y / `s`：人工标记成功，结束并保存本条。
- X / `f`：人工标记失败，结束并保存本条。
- B / 窗口`r` / 终端输入`r`回车：当前条结束后，一键返回insert数据集初态。
- 下一条按START / `o`开始；没有自动复位。
- Back / `p`：中断当前条并保持；复位中则取消复位，等待控制端制动确认；`q` / ESC退出。

按Y才标记成功；不会用“走到某个高度”自动给成功标签。人工修正、实际执行时间、相机输入、source/token身份均随episode保存。正常结束的episode由`.pending`原子改名为`.jsonl`；异常退出会尽可能保存中断条，未完成的pending文件不参与训练。

数值规划保护保持保留旧修复：取消旧epoch和在途结果，采集与预览继续；先松RB，再重新按RB恢复人工，或按START / `o`明确恢复自动。不会用旧视角生成的缓存chunk续跑。

## 一键复位，不更换服务

按Y/X结束并保存本条后，按手柄B或窗口`r`（终端输入`r`回车也可）。还可在另一个终端执行：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
./local_deploy/base40k_rlt/reset.sh
```

该命令只通过本部署的`run/control.sock`通知正在运行的终端4，由原控制会话请求终端2复位。它不新建FCI连接，不重启模型服务或学习器，不覆盖录制文件。

复位先等待hold交接与制动，然后开爪，沿机器人基座+Z上升5cm，返回insert123数据集代表起始姿态，最后核对实际关节到位。目标来源固定为本部署内的 `datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position` 独立副本，与开发目录 `INSERT_DATASET_DIR=..._joint_position TIME_TO_GO=12.0 RESET_OPEN_GRIPPER=1 NO_GRIPPER=0 ./local_deploy/go_insert_start_local.sh` 统计出的七关节目标完全相同：episode109/frame0，采用原始硬件关节角，不加模型J7偏置。返回轨迹时长至少12秒，并确认实际到位；模型推理仍使用原来的笛卡尔数据与配置。客户端不能下发任意复位关节角。终端4相机预览持续显示复位阶段。

上升阶段的5cm是参考目标。考虑笛卡尔阻抗的稳态偏差，切换到关节返回要求：参考和SDK位置均距上升目标不超过0.5mm，实际净上升至少40mm，实际横向漂移及实际目标误差均不超过10mm，并在原有停稳检查通过后连续保持0.25秒。20秒上升超时保留。最终返回初态仍检查实际七关节误差不超过0.003rad、速度不超过0.005rad/s并稳定0.5秒，恢复笛卡尔控制后才报告`complete`；只有`lifting`不代表复位完成。CSV和阶段日志记录净上升量、横向偏移、参考/SDK/实际目标误差，用于区分上升交接与最终返回失败。

录制尚未结束时，复位请求会被拒绝；先Y/X结束，或Back/p中断。复位过程不作为新episode写入训练数据；旧的在途模型结果已通过新epoch失效。完成后保持原地，摆好物体后再按START开始下一条。

查看阶段或取消：

```bash
./local_deploy/base40k_rlt/reset.sh status
./local_deploy/base40k_rlt/reset.sh cancel
```

取消会撤销复位epoch并等待受约束制动；开爪API已在途时会等待其自然结束，不能把已开始的开爪瞬间撤回。确认完成或取消后才允许下一条START/RB。更新此功能需要一次重启新版终端2和终端4，终端3模型与终端5学习器可保留；旧控制端没有`reset_supported`时只拒绝复位，不会中断已有录制会话。

## Base token与在线Actor训练

本次Base token已单独训练，DROID token没有继承。日常运行无需重训。若要另开一次Token训练，使用新的输出目录：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
BASE40K_RLT_STAGE1_OUTPUT="$PWD/checkpoints/rlt_stage1/base40k_h50_new_run" \
./local_deploy/base40k_rlt/train_stage1.sh
```

训练及真实离线推理检查结束后再运行：

```bash
./local_deploy/base40k_rlt/check_features.sh
```

若旧的本目录采集发生在token就绪前，先补算；输入和输出都必须在本独立目录内：

```bash
BASE40K_RLT_EPISODES_DIR=/home/mscape/new_pro/pi0.5/deployments/base40k_rlt/logs/本次运行 \
BASE40K_RLT_BACKFILL_OUTPUT=/home/mscape/new_pro/pi0.5/deployments/base40k_rlt/datasets/rlt_episodes/base40k_h50_v1 \
./local_deploy/base40k_rlt/backfill.sh
```

输入可以是本目录的一次运行日志目录；补算会递归读取已完成的 `episode_*.jsonl`，跳过`.pending`及普通日志。新输出保存在指定的独立目录中。

本次已初始化绑定Base token的零残差Actor与学习器。下面命令供新建训练目录时使用；目标目录已存在时会拒绝覆盖：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
JAX_PLATFORMS=cpu PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD:$PWD/examples/fr3_realtime" \
./runtime/bin/python -m examples.fr3_rlt_base40k.init_actor \
  --token-checkpoint checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz \
  --output checkpoints/rlt_actor/base40k_h50_v1
```

初始化Actor输出零XYZ残差，因此未训练时保持冻结Base动作。终端4显式设置该 `BASE40K_RLT_ACTOR_CHECKPOINT` 后运行；Actor只在LB开启关键阶段时生效。

终端5持续读取本目录新完成的episode，首先按人工修正进行BC：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
BASE40K_RLT_Q_WEIGHT=0 \
./local_deploy/base40k_rlt/train_actor.sh --watch --resume
```

启用在线Q项引导时，改为：

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
BASE40K_RLT_Q_WEIGHT=0.1 \
./local_deploy/base40k_rlt/train_actor.sh --watch --resume
```

默认读取本目录 `logs/` 下已经结束并原子保存的episode；契约与输出都在 `checkpoints/rlt_actor/base40k_h50_v1/`。可用 `BASE40K_RLT_EPISODES_DIR` 指定本目录内已补算的回放目录。训练保持VLA和token冻结，更新Actor/critic；终端4在新episode开始时重载Actor，当前episode内不会突然更换权重。默认Q权重是0，只有显式设置非零值才引入Q项；零残差初始化本身不代表已经训练。

学习器先核验契约中的source身份属于本目录Base40k权重，token身份属于默认的本目录token。若另训了本目录token，给特征服务、补算与学习器统一设置 `BASE40K_RLT_TOKEN_CHECKPOINT`，并为该token新建匹配的Actor和契约；不同token的数据不能混用。

## 离线检查

```bash
cd /home/mscape/new_pro/pi0.5/deployments/base40k_rlt
./runtime/bin/python local_deploy/verify_isolation.py --verify
./local_deploy/base40k_rlt/start_robot.sh --check-config
```

这些检查不连接FCI或相机。真实执行前必须通过封存核验；源码或关键二进制发生改动会报错，不能静默回落到开发仓库。
