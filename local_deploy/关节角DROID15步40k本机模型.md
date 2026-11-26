# DROID绝对关节角 H15 40k 本机模型

对应服务器 `handsome@192.168.1.88` 的独立实验：

```text
配置：pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k
实验：insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1
最终检查点：39999
```

基模为原始官方 `pi05_droid`。微调范围为视觉全量、动作专家/投影全量、语言LoRA rank16。
123条insert、43210帧、名义15Hz；batch8/累积1，40000次优化器更新。
最后常规loss记录为39990步的 **0.0058**，末100条日志（约1000步）平均 **0.006853**。

输入为当前记录的7个原始关节角＋夹爪、前视和腕部双图，J7仅在输入侧减π/4。
输出为 **15×8**：`[q1,q2,q3,q4,q5,q6,q7,gripper]`。
7个关节目标是绝对原始硬件角，单位弧度；输出J7不加减偏置。
第8维为夹爪闭合比例，8个物理维度全部参与训练；内部额外补到32维的部分不计损失。
归一化专用目录为 `assets/pi05_fr3_joint_droid_h15/`。

本地目标位置：

```text
/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k/insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999
```

下载包含推理参数、归一化资产与提交metadata，未下载优化器状态。
来源和逐文件SHA256保存在检查点下 `download_source_manifest.json` 和 `download_provenance.json`。
本轮校验记录位于 `tmp/analysis/20261119_joint_droid40k_local/`。
此前的base笛卡尔H50、DROID笛卡尔H15以及旧关节模型保留。

只检查本地模型及H15资产，不初始化模型或连接机器人：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/start_joint_droid40k_policy_local.sh --check-assets-only
```

使用已录制episode109双图和关节状态进行本地普通与RTC保存重载验证：

```bash
cd /home/mscape/new_pro/pi0.5
PYTHONPATH=src:packages/openpi-client/src \
OPENPI_DATA_HOME=/home/mscape/new_pro/pi0.5/.cache/openpi \
HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/mscape/miniforge3/envs/openpi-dev/bin/python \
local_deploy/check_joint_droid_policy_offline.py \
  --checkpoint checkpoints/pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k/insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999 \
  --report tmp/analysis/20261119_joint_droid40k_local/offline_reload.json
```

独立模型服务入口为 `local_deploy/start_joint_droid40k_policy_local.sh`。

## 原生关节位置测试命令（2026-11-19）

部署客户端现已补齐H15/H50元数据兼容，动作数组按真实15行校验和发送，没有复制补齐为50行。
关节C++位置链原本按实际行数处理，继续复用原有`robot_server`，本次不改其控制边界或夹爪逻辑。

本次选择：**普通DROID关节模型 → 双向EMA .35/.35 → 原有C++ blend队列 → 连续关节OTG → JointPositions＋JointImpedance**。
RTC关闭，动作尺度1.0；速度/加速度/jerk因子沿用0.2/0.1/0.04，前视0.08秒。
沿用当前1.5Hz测试频率，每块约采用0.667秒、推进10个15Hz动作时间周期；这不表示10个关节目标都物理到位。

先停止旧终端4、旧终端2，以及需要替换的GPU模型服务。机器人状态/动作端口仍共用5555/5556；关节模型服务专用8012，笛卡尔服务8013不是本次入口。
依次启动终端3、2、4。以下命令不执行复位。

### 终端3：DROID关节位置H15模型

```bash
cd /home/mscape/new_pro/pi0.5

./local_deploy/new_log_run.sh joint_droid40k_h15_39999_1p5hz

POSITION_POLICY_PORT=8012 \
JOINT_DROID_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k/insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999 \
./local_deploy/start_joint_droid40k_policy_local.sh
```

必须使用此DROID专用入口；旧`start_position_policy_local.sh`要求base初始化，不能把DROID权重路径塞给旧入口。
等待策略服务监听8012。

### 终端2：关节位置OTG＋关节阻抗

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

`POSITION_OVERLAP_STEPS=0`表示自动选重叠段，不是关闭C++融合。控制端自身`--ema-alpha 1.0`，双向EMA只在客户端应用。
启动应显示`action_space=joint_position`，内部控制器为joint impedance。

### 终端4：1.5Hz普通推理并发送关节目标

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
REQUEST_HZ=1.5 \
POSITION_QUEUE_MODE=blend \
POSITION_REFERENCE_MODE=otg \
GRIPPER_STATE_TIMEOUT=0.25 \
POSITION_EMA_ALPHA=0.35 \
POSITION_EMA_BLEND=0.35 \
POSITION_ACTION_SCALE=1.0 \
BOUNDARY_BLEND_STEPS=0 \
NO_SEND=0 \
./local_deploy/start_position_inference_local.sh --no-rtc
```

必须带`--no-rtc`并显式选择`blend`，避免误用脚本默认的`rtc_suffix`＋RTC模式。
本次普通模型服务不提供RTC采样；`RTC_EXECUTE_HORIZON`等通用脚本默认参数不表示本轮启用了RTC。

客户端日志应显示`N=15`、`queue=blend`、`ema=True`、`scale=1.000`。
这里输出绝对原始硬件关节角，**不做速度积分、不对输出第7轴加减π/4、不传笛卡尔姿态角阈值参数**。

只预览时将`NO_SEND=0`改成`NO_SEND=1`；仍需要控制端实际状态和双相机输入。
首次推理可能包含编译预热，过期结果丢弃；日志中的H15仍按15Hz原观测时钟推进。
退出时先停止终端4，再停止终端2，下一次实验重启终端2清除旧客户端动作所有权。

本次离线验证记录在`tmp/analysis/20261119_joint_droid_h15_deploy/`。
模型此前录制图像离线重载通过；本次只做启动/协议和回归检查，没有连接机器人或相机执行动作。
本次142项相关Python测试通过；生产Python消息到C++解码及轨迹核验通过4个H15/H50普通/停止包与9种错误包拒绝检查。
现有C++关节位置控制程序本就支持动态行数，无需为此模型修改或重新编译。
