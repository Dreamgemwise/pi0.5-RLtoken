# DROID 笛卡尔 H15 40k 本机模型

对应第一台服务器 `mqz@10.10.30.206` 上的独立实验：

```text
配置：pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k
实验：insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1
最终检查点：39999
```

基模为原始官方 `pi05_droid`，视觉全量、动作专家/投影全量、语言LoRA rank16。
insert123条、43210帧，batch8/累积1，40000次优化器更新。
训练于北京时间2026-11-18 10:12完成；最后常规loss日志39990步为0.0094，
末100条日志（约1000步）平均0.00930。

输入是记录的当前7关节角和夹爪、前视/腕部两幅图；J7仅在模型输入侧减π/4。
输出 **15×8**：绝对 `[x,y,z,qx,qy,qz,qw,gripper]`，位置单位米，
标称URDF `fr3_link0` 到 `fr3_link8` 法兰位姿，动作时间间隔1/15秒。
第8维是真实夹爪闭合比例。专用统计目录为 `assets/pi05_fr3_cartesian_droid_h15/`。

本地检查点位置：

```text
/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999
```

仅下载推理参数、归一化和提交metadata，未下载优化器状态。
来源及逐文件SHA256保存在检查点下 `download_source_manifest.json`、`download_provenance.json`。
本轮本机记录位于 `tmp/analysis/20261119_cartesian_droid40k_local/`。
之前下载的base视觉全量H50模型保留。

仅检查下载模型和H15资产，无GPU模型初始化或机器人连接：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/start_cartesian_droid40k_policy_local.sh --check-assets-only
```

仅使用录制的episode109双相机图像及关节状态，验证保存重载、普通/RTC的15×8输出：

```bash
cd /home/mscape/new_pro/pi0.5
PYTHONPATH=src:packages/openpi-client/src \
OPENPI_DATA_HOME=/home/mscape/new_pro/pi0.5/.cache/openpi \
HF_HUB_OFFLINE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/mscape/miniforge3/envs/openpi-dev/bin/python \
local_deploy/check_cartesian_droid_policy_offline.py \
  --checkpoint checkpoints/pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999 \
  --report tmp/analysis/20261119_cartesian_droid40k_local/offline_reload.json
```

## 原生笛卡尔真机测试入口（2026-11-19）

现已补齐Python客户端和C++控制端的真实H15动作协议，同时保留H50支持。
15行按原始观测时钟发送，既不复制为50行，也不复用H50动作归一化。
H15客户端正式发送前要求控制端明确声明支持15行；旧H50二进制不会通过此检查。

链路保持：**DROID微调模型法兰位姿 → 法兰右乘F_T_EE → 连续笛卡尔OTG → CartesianPose＋CartesianImpedance**。
本次使用普通推理，RTC、输出EMA、新旧目标平均均关闭；保留5°姿态检查、夹爪实测反馈及新鲜度检查。
请求频率3Hz、动作时钟15Hz，因此每块预测1秒，通常采用约5个动作时间步后重新规划；这不是等15行全部到位再请求。

新控制端在真实动作时域到期且没有续块时受约束制动，取消未派发的夹爪命令；不会无限追逐过期末点。
该到期制动适用于15/50行，后续新鲜动作块可恢复。显式退出制动与夹爪故障仍按原逻辑锁定，需要重启控制服务。
续块及时到达时不会触发时域到期；3Hz只是请求频率，实际仍受推理延迟和调度影响。H50旧二进制仅为兼容旧客户端保留，并不因此获得新到期处理。

先停止旧终端4客户端，等待制动确认后停止旧终端2和需要替换的终端3。然后按 **终端3 → 终端2 → 终端4** 启动。

### 终端3：DROID笛卡尔H15模型服务

```bash
cd /home/mscape/new_pro/pi0.5

./local_deploy/new_log_run.sh cartesian_droid40k_h15_39999_3hz

CARTESIAN_POLICY_PORT=8013 \
CARTESIAN_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999 \
./local_deploy/start_cartesian_droid40k_policy_local.sh
```

等待服务监听8013。此处必须使用DROID专用入口，它选择DROID H15配置与动作归一化资产。

### 终端2：原生笛卡尔控制服务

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

底层必须使用本次已更新并重新编译的`build-local/cartesian_robot_server`。
同一命令加`--check-config`可离线查看`controller_supported_horizons: [15,50]`，不会连接机器人。

### 终端4：普通推理并发送H15笛卡尔动作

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
REQUEST_HZ=3.0 \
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

客户端根据模型metadata取真实horizon，启动后日志应显示`N=15`。仅预览时将`NO_SEND=0`改成`NO_SEND=1`，仍需控制端提供实际状态与相机输入，但不发动作或退出制动。
首次推理可能需要约十秒编译，过期预热结果会丢弃；运行中输出超时则按已有逻辑退出制动，不放宽0.5秒时效检查。

退出时先停止终端4，等待制动确认，再停止终端2。

如果仅重启终端4后出现`Active Cartesian execution is not owned by this client`，说明控制端保留上一轮动作或停止状态，需先重启终端2。
8013已由同一DROID模型服务监听时保留终端3即可，不要重复加载；1.5Hz恢复命令与本次故障原因见[启动报错恢复](DROID笛卡尔启动报错恢复.md)。

验证记录位于`tmp/analysis/20261119_droid_h15_native_deploy/`。部署适配采用离线协议、状态握手、H15/H50到期/制动与回归检查；这不是插入成功率验证，尚未执行真机动作。

本次部署适配验证：204项相关Python回归、4组C++测试通过；H15/H50的Python→生产C++解码各6项核验通过，包含普通/制动逐字节一致和畸形shape/长度拒绝。
协议核验使用episode109保存的示教动作标签，不是新执行的模型推理。真实DROID资产预检与真实新二进制`--check-config`也已通过，期间没有连接机器人或相机。
