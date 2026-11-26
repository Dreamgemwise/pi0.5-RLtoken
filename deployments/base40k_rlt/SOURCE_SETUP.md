# 从源码快照重建 Base40k 完整动作 RLT 部署

本仓库发布 `deployments/base40k_rlt/` 的轻量源码快照。它保留原机隔离配置，**不包含能够直接启动的环境、权重、数据、运行库和二进制**。这里记录重建顺序与检查条件，不是已经完成验证的一键bootstrap。

## 1. 使用快照，不覆盖为开发目录源码

进入仓库根目录后：

```bash
PI05_REPO_ROOT="$PWD"
PI05_BUNDLE_ROOT="$PI05_REPO_ROOT/deployments/base40k_rlt"
```

快照相对于开发目录有必要差异：

- `examples/fr3_realtime/common.py` 使用状态5575、动作5576。
- `src/openpi/training/config.py` 的配置注册表限定为指定Base40k。
- `local_deploy/terminal_log.py` 记录部署seal摘要。
- `local_deploy/verify_isolation.py` 只存在于隔离快照，负责检查模型身份、代码、二进制和运行库。

不要使用旧 `configure_base40k_rlt_snapshot.py` 覆盖已经发布的快照。该程序是历史H50复制流程，不负责新C10部署。

## 2. 重建两个环境

目标目录必须分别是：

```text
<bundle>/runtime/bin/python
<bundle>/control_runtime/lib/
<bundle>/control_runtime/lib/x86_64-linux-gnu/
```

Python环境需要安装仓库和 `packages/openpi-client` 的依赖，以及相机、ZeroMQ、msgpack、evdev、pytest等包。源文件 `environment.yml` 是开发环境参考；它不是导出后的完整隔离环境锁文件，安装时需要对应当前平台处理CUDA和编译依赖。

完整版本参考清单位于 `metadata/python_runtime_versions.txt` 与 `metadata/control_runtime_packages.json`。这些是原机已安装版本记录，不是跨平台安装锁文件。

原机只读记录的部分版本如下，仅作为版本排查参考：

| 包 | 原机版本 |
|---|---|
| Python | 3.11 |
| jax / jaxlib | 0.5.3 / 0.5.3 |
| flax / optax | 0.10.2 / 0.2.8 |
| numpy | 1.26.4 |
| orbax-checkpoint | 0.11.13 |
| torch | 2.7.1 |
| opencv-python | 4.11.0.86 |
| msgpack / pyzmq | 1.1.2 / 27.1.0 |
| evdev | 1.9.3 |

Torch保留于OpenPI环境依赖；当前RLT Actor/Critic使用JAX/Flax。复制Conda环境时不要保留指向另一份源码的editable导入入口。`env.sh`通过快照自己的 `src`、client和工作根目录构造 `PYTHONPATH`。

控制环境需要 libfranka **0.21.1**、Ruckig、Eigen3、cppzmq/ZeroMQ、msgpack、编译器和CMake。`verify_isolation.py`当前要求库文件存在于以下位置：

```text
control_runtime/lib/libfranka.so.0.21.1
control_runtime/lib/x86_64-linux-gnu/libruckig.so
```

本机 `relocate_base40k_runtime.py` 记录了旧Conda克隆后的ELF路径修正流程；它包含原机前缀。请先检查源路径，再决定是否适用于你的重建环境。不要把其他机器的 `runtime_relocation.json` 当作本机检查结果。

## 3. 准备外部资产

冻结VLA、Token、归一化统计和训练数据必须相互匹配。完整动作RL改变动作生成器，不改变VLA训练时的输入和动作坐标定义。

快照期望的目标结构：

```text
checkpoints/base40k/39999/
  params/...
  assets/conversion_policy_metadata.json
  assets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/norm_stats.json
checkpoints/rlt_stage1/base40k_h50_39999_full5000_v1/token_best.npz
datasets/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/
  meta/...
  data/...
  videos/...
  kinematics/...
  conversion_report.json
datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position/...
assets/pi05_fr3_insert_cartesian_flange/...
.cache/openpi/...
```

仓库的 `metadata/asset_metadata/` 保留了原机归一化统计、来源信息及数据集复位统计，可核对来源后复制到 `assets/` 的对应路径。`metadata/reference_asset_manifest.json` 是外部文件哈希参考，不能直接充当新机器清单。

模型配置名称：`pi05_fr3_insert_cartesian_flange_vision_full_action_full_language_lora_40k`，初始化模型 `pi05_base`，最终监督微调checkpoint `39999`，H50×8法兰绝对位姿，15Hz。输入关节第7轴包含训练时约定的偏移；不能换成DROID H15或关节输出模型的元数据。

`local_deploy/prepare_base40k_isolated_assets.py` 从开发目录约定路径独立复制权重、数据、norm与big_vision缓存，并生成 `asset_manifest.json`。它只处理资产：不会创建Python环境、不会构建控制器，也不会重新训练视觉Token。使用前检查脚本中的源路径。Token由来源明确的外部checkpoint提供，或使用仓库stage1流程重新训练；其SHA绑定会随训练结果改变。

需要模型tokenizer等资源时，应使用对应模型的授权获取流程。Git仓库内若保留big_vision的Python源文件，其用途是模型实现依赖，不等于模型权重或tokenizer已经齐全。

## 4. 编译独立C10控制器

控制环境安装好各个CMake包后，设置自己的前缀并编译。以下命令只编译和运行离线配置检查，不连接机器人：

```bash
cmake -S "$PI05_BUNDLE_ROOT/examples/fr3_rlt_chunk/controller" \
  -B "$PI05_BUNDLE_ROOT/examples/fr3_realtime_libfranka/build-chunk-rlt-base40k" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PI05_BUNDLE_ROOT/control_runtime;$PI05_BUNDLE_ROOT/control_runtime/lib/x86_64-linux-gnu"

cmake --build "$PI05_BUNDLE_ROOT/examples/fr3_realtime_libfranka/build-chunk-rlt-base40k" -j2
ctest --test-dir "$PI05_BUNDLE_ROOT/examples/fr3_realtime_libfranka/build-chunk-rlt-base40k" --output-on-failure
```

原隔离校验器同时登记了旧H50控制器文件，即使本次不运行它，也需要构建对应target供完整快照校验：

```bash
cmake -S "$PI05_BUNDLE_ROOT/examples/fr3_realtime_libfranka" \
  -B "$PI05_BUNDLE_ROOT/examples/fr3_realtime_libfranka/build-rlt-base40k" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PI05_BUNDLE_ROOT/control_runtime;$PI05_BUNDLE_ROOT/control_runtime/lib/x86_64-linux-gnu"

cmake --build "$PI05_BUNDLE_ROOT/examples/fr3_realtime_libfranka/build-rlt-base40k" \
  --target cartesian_rlt_robot_server -j2
```

确认动态库搜索路径来自本部署的 `control_runtime`，没有落回原机绝对前缀。后续移动整个目录时，需要重新处理环境和库搜索路径。

## 5. 重新生成本机清单并封存

部署完成后应具备由本机资产/环境准备流程生成的：

```text
asset_manifest.json
runtime_relocation.json
```

`asset_manifest.json`至少需要与实际模型文件对应的路径、字节数和SHA256。`runtime_relocation.json`记录本机运行库重定位结果。不要修改清单来绕过不存在或不匹配的资产；有源文件变动时先核对实际构建结果。

在快照根目录，用快照自己的解释器封存和检查：

```bash
cd "$PI05_BUNDLE_ROOT"
./runtime/bin/python local_deploy/verify_isolation.py --seal
./runtime/bin/python local_deploy/verify_isolation.py --verify --verify-weights
```

只有所有必要源码、依赖、库和二进制存在且模型契约匹配时，校验才会通过。Git提交的源码引用或历史manifest不构成新机器的通过结果。

## 6. 离线测试、初始化与启动

```bash
cd "$PI05_BUNDLE_ROOT"
JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src" \
./runtime/bin/python -m pytest -q examples/fr3_rlt_chunk/tests

./local_deploy/base40k_rlt/start_chunk_robot.sh --check-config

# 只对全新空输出目录运行一次；已有训练目录请用--check-status/恢复
./local_deploy/base40k_rlt/train_chunk.sh --initialize
./local_deploy/base40k_rlt/train_chunk.sh --check-status
```

随后按[完整动作ChunkRLT部署](local_deploy/base40k_rlt/完整动作ChunkRLT部署.md)的终端3→2→4→5启动。若本文件位于快照根目录，操作文档的实际位置为 `local_deploy/base40k_rlt/完整动作ChunkRLT部署.md`。文档中的原机绝对路径应改为实际部署目录。

原机的“已初始化、0个有效块”是历史状态，新机器不会继承该Actor。600有效块与20k warmup门槛仍然生效；未满足时执行冻结Base前10行，不执行随机Actor。
