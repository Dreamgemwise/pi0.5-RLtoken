# DROID 笛卡尔 H15 40k 模型：量化部署交接

核验日期：2026-11-19。任务：Franka FR3 将红块插入绿块。

本文交接的是本机已下载的原始推理权重及其接口。当前参考运行时是 JAX/Flax，检查点为 Orbax/OCDBT；本次没有生成量化权重或 ONNX/TensorRT 等导出产物。

## 1. 模型准确路径与身份

```text
/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999
```

| 项目 | 值 |
| --- | --- |
| 代码仓库 | `/home/mscape/new_pro/pi0.5`，需一同交接当前源码及依赖锁文件 |
| 配置名 | `pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k` |
| 实验名 | `insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1` |
| 初始化基模 | 原始 `pi05_droid` |
| 最终检查点 | `39999`，已完成 40,000 次优化器更新 |
| 微调方式 | 视觉编码器全量；动作专家/投影全量；语言主干冻结、语言 LoRA rank16 |
| 内部结构 | `Pi0Config(pi05=True)`；`gemma_2b_lora`＋`gemma_300m`；`image_lora_rank=0` |
| 模型内部动作形状 | 单样本 `15×32`，批次 1 时 `1×15×32` |
| 对外动作形状 | `15×8`，绝对法兰位姿＋夹爪闭合比例 |
| 原始动作时间间隔 | `1/15` 秒，每块预测 1 秒 |
| 当前普通服务 RTC | 关闭；不要把 RTC 测试配置作为普通推理基线 |
| 训练记录 | 最后记录 step39990 loss=0.0094；末100条日志均值0.00930，并非真机成功率 |

此模型与 `joint_position_droid...` 关节模型、`pi05_base` 初始化的笛卡尔 H50 模型属于不同配置，不可互换加载配置或动作归一化文件。

## 2. 必须交接的文件

整个 `39999/` 目录应保持相对路径完整，尤其不能只拷贝某个 OCDBT 数据分片：

```text
39999/
├── _CHECKPOINT_METADATA
├── params/                       # Orbax 参数树、索引和全部数据分片
├── assets/
│   ├── conversion_policy_metadata.json
│   └── fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/
│       └── norm_stats.json
├── download_source_manifest.json  # 17个推理文件的大小及逐文件SHA256
└── download_provenance.json       # 来源、下载与校验记录
```

已下载推理文件共 **17个、7,156,716,129字节（约6.67GiB）**；两个下载说明 JSON 另计。下载时17个文件 SHA256 均与服务器一致；2026-11-19编写本交接文档时再次逐文件读取并校验，17个全部通过。未下载优化器状态。

参数树中实际包含语言 `lora_a/lora_b`。加载时必须保留匹配的 LoRA 结构；若导出过程合并 LoRA，需要先验证合并前后输出一致，不能丢弃适配器权重。

还需随源码交接以下资产：

- `assets/pi05_fr3_cartesian_droid_h15/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/`：H15专用归一化及来源记录，现有启动预检会读取。
- `.cache/openpi/big_vision/paligemma_tokenizer.model`：当前分词器缓存，约4.07MiB；目标机器可用同一文件配置离线缓存。
- `datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/meta/info.json` 与 `conversion_report.json`：现有启动预检用于校验数据契约；录制图像推理另需数据集视频和对应数据文件。
- 当前 `src/openpi/`、`packages/openpi-client/`、`local_deploy/` 及 `pyproject.toml`、`uv.lock`；仅权重目录不足以复现本项目的自定义接口。

关键校验值：

```text
H15 norm_stats.json SHA256:
dbd6de10231a9e8a7c998152a22058be2b1ea0c91552827ec4408461604b3d0c

paligemma_tokenizer.model SHA256:
8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6
```

## 3. 外部输入接口

当前客户端经 WebSocket 发送单样本字典。图像为 RGB，不能按 BGR 解释。

| 键 | 形状/类型 | 语义 |
| --- | --- | --- |
| `observation/exterior_image_1_left` | `224×224×3`，`uint8` | 前视 RGB |
| `observation/wrist_image_left` | `224×224×3`，`uint8` | 腕部 RGB |
| `observation/joint_position` | `7`，`float32` | 实测关节角，单位rad；第7关节已减去π/4 |
| `observation/gripper_position` | `1`，`float32` | 实测夹爪闭合比例，0表示打开，1表示闭合 |
| `prompt` | 字符串 | 当前任务为 `Insert the red block into the green block` |
| `action_space` | 字符串 | `absolute_cartesian_pose`，用于检查接口是否匹配 |

**输入是关节状态，输出才是笛卡尔位姿。** 不能将笛卡尔数据集的 `observation.state` 位姿列代替模型关节输入；训练从 `observation.joint_state` 读取原始实测关节和夹爪。

J7输入转换只执行一次：

```text
q_model = q_hardware.copy()
q_model[6] -= float32(pi/4)
```

线上 `build_element()` 已完成转换；训练 `FR3CartesianRepack` 对原始数据完成转换。不要把线上字典再经过训练 repack 而重复扣偏置。模型输出没有关节角，因此输出侧不加回J7偏置。

夹爪沿用当前实测反馈的闭合比例，不应改成动作指令、开口米数或未经约定的二值信号。保持第8维连续数值与现有接口一致。

## 4. 预处理与模型内部张量

现有预处理顺序应作为导出/量化基线，入口见 `examples/fr3_realtime/inference_client.py::build_element` 和 `src/openpi/policies/policy_config.py::create_trained_policy`。

1. 客户端对两路RGB分别执行指定视角变换，再用 `image_tools.resize_with_pad` 等比例缩放并补边到224，转为uint8。已保存成功参数为 `FRONT_TRANSFORM=none`、`WRIST_TRANSFORM=none`；不要自行旋转、拉伸或改为中心裁剪。
2. `DroidInputs` 拼接7关节＋夹爪为8维state。图像映射为 `base_0_rgb`、`left_wrist_0_rgb`；额外 `right_wrist_0_rgb` 是全零占位图，其mask为false。实际只有两路相机，mask必须保留。
3. 用本检查点的H15统计对state做分位数归一化；π0.5将归一化后的state离散化，并与任务文本一起分词。分词后截断/补齐到200个token。state先分词，之后才补零到32维；不要改变顺序。
4. 图像在 `Observation.from_dict` 中按 `float32(image)/255*2-1` 转换；JAX分支采用NHWC，批次1时每路为 `1×224×224×3`。
5. 模型层入口的state为 `1×32`，token为 `1×200`，并携带对应token mask、图像mask。分词器及state离散化逻辑见 `src/openpi/models/tokenizer.py::PaligemmaTokenizer`，不要以通用文本分词器替换。

state归一化和动作反归一化分别使用 `state`、`actions` 的独立8维统计。当前分位数公式为：

```text
x_norm = 2 * (x - q01) / (q99 - q01 + 1e-6) - 1
x = (x_norm + 1) / 2 * (q99 - q01 + 1e-6) + q01
```

保留源码对补齐维度的处理，不额外裁剪归一化结果。不得复用H50、关节位置或关节速度模型统计。

## 5. 推理与输出后处理

普通模型入口：`src/openpi/models/pi0.py::Pi0.sample_actions`。默认每次采用 **10次flow去噪迭代**，从高斯噪声生成动作；这10次迭代不是机器人执行10步。π0.5使用独立动作专家以及时间条件，导出时需要保留前缀KV缓存、mask、时间条件和完整采样循环。

模型内部输出 `1×15×32`；参考policy移除批次维，按检查点统计反归一化有效动作维度，最后仅返回前8维：

```text
actions.shape == (15, 8)
actions[i] = [x, y, z, qx, qy, qz, qw, gripper_closed_fraction]
```

- xyz是**绝对位置**，单位米，表示标称模型 `fr3_link0 → fr3_link8` 法兰位姿。
- 四元数顺序是 **xyzw**。现有客户端要求有限、非零，随后归一化并处理等价符号；四元数q和−q表示同一姿态。不要把原始四元数当成保证单位模长的输出。
- 输出不是关节角、关节速度、位置增量，也不是直接的工具TCP位姿。
- 接入真机时由控制链读取实际 `F_T_EE`，完成 `T_base_EE = T_base_flange @ F_T_EE`。不要在模型导出时重复乘工具变换或硬编码另一台机器的工具参数。
- 夹爪是第8维，不参与xyz/旋转尺度换算。量化评估需关注其阈值附近的误差，避免改变开合时机。

**动作时钟15Hz与请求频率不同。** H15每块覆盖1秒；已另存用户报告成功的1.5Hz请求配置。请求频率不改变15行间隔，也不保证每个目标物理到位。

当前真机链为：模型法兰位姿 → 法兰到EE换算 → 连续笛卡尔OTG → `CartesianPose + CartesianImpedance`。普通入口关闭RTC、输出EMA、新旧队列平均。现有5°姿态检查、时间戳/新鲜度、受约束制动属于控制链约束，量化部署替换模型服务时应保留。

## 6. 当前参考环境与模型服务命令

本机环境：`/home/mscape/miniforge3/envs/openpi-dev`，RTX5090。2026-11-19实读版本：Python3.11.15、JAX/JAXLIB0.5.3、Flax0.10.2、orbax-checkpoint0.11.13、NumPy1.26.4、SentencePiece0.2.1。这是现有参考环境记录，并非对其他设备的兼容性保证。

`create_trained_policy` 的JAX分支以bfloat16请求恢复模型参数，`Pi0Config.dtype`也是bfloat16；图像预处理、采样和输出仍包含float32运算。不能将整个参考链简单标注成“所有张量BF16”。本目录没有 `model.safetensors`，不会走PyTorch权重加载分支；PyTorch/其他运行时转换需要单独验证参数映射和LoRA。

只做资产预检，不初始化GPU或连接机器人：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/start_cartesian_droid40k_policy_local.sh --check-assets-only
```

原始参考服务启动命令（只启动模型服务，不发送机器人动作）：

```bash
cd /home/mscape/new_pro/pi0.5

CARTESIAN_POLICY_PORT=8013 \
CARTESIAN_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999 \
./local_deploy/start_cartesian_droid40k_policy_local.sh
```

服务接口为 `ws://127.0.0.1:8013`，使用仓库 `openpi_client.WebsocketClientPolicy` 的MessagePack协议。替换服务还需返回原metadata，包括 `action_horizon=15`、`action_dim=8`、`model_action_dim=32`、坐标系、时间间隔及夹爪约定，不能只暴露无契约的矩阵。

服务启动后可仅用录制图像验证通信和15×8输出，以下程序不连接相机、机器人FCI，也不发送机器人动作：

```bash
cd /home/mscape/new_pro/pi0.5
PYTHONPATH=src:packages/openpi-client/src \
OPENPI_DATA_HOME=/home/mscape/new_pro/pi0.5/.cache/openpi \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/mscape/miniforge3/envs/openpi-dev/bin/python \
  local_deploy/check_cartesian_service_local.py \
  --port 8013 \
  --episode 109 --frames 0 70 120 \
  --report tmp/analysis/droid_cartesian_quantization_handoff/service_check.json
```

此检查验证接口与有限输出，不等同于量化数值精度或插入成功率验收。当前程序不固定采样噪声，不能将它的两次输出直接作为逐元素量化对照。

## 7. 量化对照与验收要求

这些是后续待完成的验收项目，本次只整理资料，尚未执行量化：

1. **固定输入与噪声。** 用完全相同的两路图像、关节、夹爪、prompt、分词结果和mask；在Python原生 `policy.infer(obs, noise=...)` 中传入固定 `15×32` 噪声，并固定10次去噪。比较原始JAX、转换后未量化、量化后三个版本，区分转换误差和量化误差。
2. **保留真实采样分布。** 若量化方案需要校准，样本应覆盖接近、闭爪、抬升、对准、孔口和下插阶段及实际光照。使用原始数据/保存的模型输入图像；近期制作的GIF经过调色板压缩，不用作像素一致性或校准基准。
3. **按物理量比较。** 记录逐行xyz误差（mm）、归一化四元数真实夹角（°）、相邻动作变化与第8维误差。旋转误差可用 `2*acos(clip(abs(dot(q_ref_unit,q_test_unit)),0,1))`；不能直接用四元数分量差解释旋转误差。
4. **检查边界与闭环。** 比较NaN/Inf、近零四元数、姿态限制触发、夹爪阈值跨越、端到端耗时和超时/丢块数量。量化不应顺带改变动作频率、时间戳、归一化、夹爪逻辑或机器人限幅，便于归因。
5. **分别记录编译和稳定耗时。** 原始5090验证记录的加载约5.39秒、首次普通推理约11.30秒、首次RTC验证约10.19秒均含各自初始化/编译影响，不可当作稳定推理延迟。量化收益需预热后测中位数、P95和显存，并最终在相同控制参数下做插入效果对照。

尚未约定可接受的毫米/角度误差门槛；不能仅凭loss低或平均误差小认定部署可替换。量化位宽、校准样本与误差门槛需在部署实现和真实容差明确后记录。

## 8. 现有验证资料与成功参数

- [模型下载、训练结果与录制输入验证](../tmp/analysis/20261119_cartesian_droid40k_local/下载与验证结果.md)：包含下载时17文件SHA256核验与5090普通/RTC有限15×8输出记录。
- `../tmp/analysis/20261119_cartesian_droid40k_local/offline_reload.json`：模型配置、归一化校验及首次推理耗时原始记录。其RTC配置用于离线检查，不代表当前普通服务启用RTC。
- `../tmp/analysis/20261119_droid_h15_native_deploy/verification.json`：后续原生笛卡尔H15/H50协议适配验证。下载完成记录中“当时客户端尚未适配”的说明是历史状态。
- [DROID笛卡尔40k 1.5Hz成功参数](DROID笛卡尔40k_1.5Hz成功参数.md)：用户报告成功的完整多终端配置，供部署保持同一控制基线；不代表已统计重复成功率。
- [DROID H15 40k本机模型说明](笛卡尔DROID15步40k本机模型.md)：原始加载与真机入口说明，其中较早3Hz示例与1.5Hz成功参数分别保留。

本次交接没有启动模型、相机或机器人服务，没有修改权重、归一化及控制参数。
