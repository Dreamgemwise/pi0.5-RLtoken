# pi0.5-RLtoken：Franka Research 3 上的完整动作 RLT

基于已经微调的 π0.5 笛卡尔策略，在 Franka Research 3 上接入冻结 VLA、视觉 Token、轻量 ChunkActor / TwinCritic 的在线强化学习。当前主线是 **完整动作 chunk 直接生成**：Actor 输出绝对动作，不使用旧版本的 XYZ 残差相加。

仓库同时保留开发源码和 `deployments/base40k_rlt/` 的轻量精确源码快照，**复现当前实验优先使用该快照**。这是源码交付，模型权重、训练数据、相机视频、运行日志、Conda 环境、编译产物和本机部署存档不随 Git 发布。原机运行命令依赖已经组装的独立部署目录；新机器需要先准备资产、环境和控制器。

## 当前主线

```text
前视左目 RGB + 腕部左目 RGB + 实际关节状态
  → 冻结 Base40k VLA：50×8 参考动作
  → 冻结视觉 Token：z_rl[2048]
  → ChunkActor(z_rl, proprio[30], 参考前10行)
  → 10×8 绝对法兰位姿与夹爪目标
  → 法兰到 EE 换算 + 连续笛卡尔受约束轨迹
  → CartesianPose + CartesianImpedance
  → 控制器确认10行时序消费完成
  → 读取新的图像和状态，再开始下一次推理
```

动作每行包含 `XYZ + quaternion_xyzw + gripper_closed_fraction`，训练数据行频率为 15 Hz。C10 的目标时间轴为约 0.6667 秒；下一次推理还需要采集、网络和模型计算时间。

`horizon_consumed` 只表示目标时间轴消费完成，不能解释为十个目标均已实际到位。底层仍有速度、加速度、jerk限制、80 ms前瞻和 SDK 保护。夹爪继承逐行派发与首次闭爪后保持的逻辑；完整8维输出也仍受执行端约束。

此主线关闭 RTC、输出 EMA、新旧队列平均以及旧 XYZ 残差 Actor。原始 Base / DROID 推理、关节控制、RTC 和旧残差 RLT 代码作为历史实验保留；请不要混用它们的启动脚本、端口或 checkpoint。

## 算法与训练设置

冻结已经微调的 VLA 和已有视觉 Token，只更新完整动作 Actor 与双 Q Critic。Actor 通过 Q 目标提高预期回报，并通过 BC 参考约束保持接近原始 VLA 策略。

| 参数 | 当前默认值 |
|---|---|
| VLA 参考 / RL 输出 | H50×8 / C10×8 |
| 状态 | 视觉特征2048维、proprio30维 |
| Actor / Critic 隐藏层 | 256×2 |
| Actor / Critic 学习率 | `1e-4` / `1e-4` |
| 归一化动作采样标准差 | `0.002` |
| 参考动作整块 dropout | `0.5` |
| 折扣 / target EMA | `gamma=0.99` / `tau=0.005` |
| Actor 更新周期 | 每2次Critic更新1次 |
| Batch / 新数据更新预算 | 128 / 每个有效块5次更新 |
| Warmup门槛 | 600个有效块且20,000次更新 |
| Actor BC / Q 权重 | warmup `10 / 0.1`，之后 `5 / 0.1` |

Warmup期间执行冻结 Base 的前10行。随机初始化的 Actor 不会被下发；只有满足两个门槛后才 `ready=True`。同一个episode内固定Actor版本，在episode边界重新加载。

Y/X是人工成功/失败标签，不是自动插入检测。标签触发后先 HOLD，确认停止，再保存真实终态观测。末块部分执行时，只给确认消费的1～9行前缀训练权重；未执行尾部以mask排除。新格式回放拒绝旧残差日志、缺失执行确认、跨复位和错误VLA/Token身份的数据。

## 目录

| 路径 | 内容 |
|---|---|
| `deployments/base40k_rlt/` | 原机当前Base40k RLT的轻量精确源码快照；环境、资产与二进制需本机重建 |
| `examples/fr3_rlt_chunk/` | 当前完整动作Actor/Critic、CPU learner、C10 rollout、回放与离线测试 |
| `examples/fr3_rlt_chunk/controller/` | 独立C10 C++控制器、协议、轨迹与测试 |
| `examples/fr3_rlt_base40k/` | 冻结Base40k特征服务、视觉Token及旧Base40k实验 |
| `examples/fr3_realtime/` | 相机、观测、状态流、诊断与数据采集工具 |
| `examples/fr3_realtime_libfranka/` | 原FR3控制桥与历史控制方案 |
| `local_deploy/base40k_rlt/` | 完整动作RLT启动、训练、复位脚本及原机操作文档 |
| `src/openpi/` | π0.5模型、训练配置、策略服务与相关适配 |
| `packages/openpi-client/` | WebSocket策略客户端 |
| `local_deploy/`、`docs/`、`docs_Chinese/` | 数据转换、监督微调、部署及历史实验说明 |

当前入口是 `start_chunk_robot.sh`、`start_chunk_rollout.sh`、`train_chunk.sh`、`reset_chunk.sh`。不带 `chunk` 的旧 `start_rollout.sh` / `train_actor.sh` 属于旧实验。

## 环境和外部资产

Python部分使用 **JAX/Flax**；不是PyTorch版本的RLT。仓库也保留OpenPI其他后端代码。基础依赖见 `environment.yml`、`pyproject.toml` 和 `packages/openpi-client/pyproject.toml`。RTX 5090需使用支持该GPU的CUDA/JAX环境；原机运行环境未作为二进制提交。

C++控制器依赖 C++17、CMake、libfranka、Ruckig、Eigen3、cppzmq/ZeroMQ 和 msgpack。相机使用ZED UVC/OpenCV的拼接帧左半边，不依赖ZED SDK；需要正确枚举两台USB相机。

启动前需要自行提供以下资产：

1. 与配置 `pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k` 匹配的 Base40k 检查点 `39999`，包括权重、训练元数据和归一化统计。
2. 与该Base身份绑定的视觉Token checkpoint；原机采用 `rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz`。
3. 对应的15Hz insert数据及笛卡尔转换元数据、工作空间与运动学模型；原机任务包含123个episode。不能随意替换为另一套动作定义。
4. OpenPI tokenizer等模型资产、Python环境、控制运行库和编译好的独立控制器。

资产校验和不是权重本身。仓库不会自动下载用户私有的Base40k、Token或123条数据。

## 从源码到隔离部署

现有启动脚本有意要求独立部署根目录包含自己的 `runtime/`、`control_runtime/`、源码、资产清单及封存校验。它们不会自动回退到开发目录或其他DROID模型。

组装时应保留以下约束：

- 独立目录内的Python状态端口是5575，动作端口是5576；策略特征服务是8024。
- Base40k配置、归一化统计、Token和Actor身份必须一致。
- 使用C10控制器协议 `fr3_base40k_chunk_rlt_v2`，不能向旧H50/H15控制器发送新报文。
- 需要独立环境、实际资产清单、正确的库搜索路径和封存校验；不能把原机绝对路径或旧机器的seal文件当作通用安装结果。

资产准备及隔离构建相关源码包括：

- `local_deploy/prepare_base40k_isolated_assets.py`
- `local_deploy/configure_base40k_rlt_snapshot.py`
- `local_deploy/relocate_base40k_runtime.py`
- `examples/fr3_rlt_chunk/controller/CMakeLists.txt`

这些程序记录了原机准备流程，必须结合自己的资产路径使用。旧snapshot配置程序处理的是H50旧控制树；新C10包和二进制需要另外部署，不能只运行该旧程序后直接连接机器人。

优先按[源码快照重建说明](deployments/base40k_rlt/SOURCE_SETUP.md)准备运行环境和资产，再执行校验。组装完成后，按[完整动作ChunkRLT部署](deployments/base40k_rlt/local_deploy/base40k_rlt/完整动作ChunkRLT部署.md)依次运行初始化/状态查询、冻结特征服务、C10控制器、rollout和CPU learner。该文档中的绝对目录及“已初始化”状态属于原机记录；全新部署需要初始化自己的Actor，已有训练目录不要覆盖。

## 离线验证

安装Python依赖后，在源码根目录运行。测试通过内存模拟替代设备/网络边界，不连接机器人、相机或手柄。

```bash
export JAX_PLATFORMS=cpu
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src"
python -m pytest -q examples/fr3_rlt_chunk/tests
```

安装C++依赖后编译并运行控制器离线测试；`CMAKE_PREFIX_PATH`应指向你安装libfranka/Ruckig等库的位置。

```bash
cmake -S examples/fr3_rlt_chunk/controller -B build/chunk-rlt \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/chunk-rlt -j2
ctest --test-dir build/chunk-rlt --output-on-failure

# 只输出配置，不连接机器人
./build/chunk-rlt/cartesian_chunk_rlt_robot_server --robot-ip 172.16.0.2 --check-config
```

2026-11-25原机记录为92项Python检查和5项C++检查通过，覆盖直接动作输出、checkpoint恢复、真实主循环加模拟IO、部分执行mask、执行确认、终止竞态和原子回放保存。该记录是离线验证，不能替代真机插入效果评估；新完整动作RLT尚未据此声称获得插入成功率提升。

## 来源与许可证

- 本项目继承 [Dreamgemwise/pi0.5](https://github.com/Dreamgemwise/pi0.5) 的FR3/OpenPI工作区。
- 基础VLA代码来自 [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)。保留根目录 [Apache-2.0许可证](LICENSE)；Gemma相关限制见 [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt)。
- ChunkActor / TwinCritic网络源码固定于 [Yyshadow/openpi-RLT](https://github.com/Yyshadow/openpi-RLT) commit `c1e40ac360185778c98cf20da2820e22d2d415e7`，保留[来源记录](examples/fr3_rlt_chunk/UPSTREAM_PROVENANCE.json)和[上游许可证](examples/fr3_rlt_chunk/UPSTREAM_LICENSE)。
- FR3适配包括绝对位姿8维归一化、proprio30、C10执行反馈及终止前缀mask；没有照搬上游只适用于关节动作的delta penalty，因此不能将本部署称为未经修改的上游实验复现。
