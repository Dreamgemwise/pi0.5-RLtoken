# 笛卡尔输入与输出：DROID 40k 独立训练

2026-11-19，按要求在 `mqz@10.10.30.206` 准备新实验。旧Base/DROID的关节状态输入实验与检查点保留，新实验不接续旧任务微调权重。

## 模型与数据契约

```text
当前标称法兰位姿 [x,y,z,qx,qy,qz,qw] ＋ 实测夹爪闭合比例
＋ 前视RGB ＋ 腕部RGB ＋ 任务文本
                        ↓
              原始 pi05_droid 初始化后微调
                        ↓
        15行未来绝对法兰位姿＋夹爪，形状15×8
```

状态和动作均采用米、xyzw四元数、夹爪闭合比例，以及同一标称URDF `fr3_link0 → fr3_link8` 坐标约定。数据中的位姿由记录关节经FK生成，不是经过真实指尖标定的TCP位姿。

- 状态列：`observation.state`，8维；不读取 `observation.joint_state` 作为模型状态，不执行J7减π/4。
- 动作列：`action`，8维，保持原有下一帧笛卡尔标签；H15，时间间隔1/15秒，模型内部补零到32维。
- 线上新输入键：`observation/cartesian_pose`（7维）与 `observation/gripper_position`（1维）。旧的关节输入客户端不能直接用于这个检查点。
- 数据：原insert123条、43,210帧、两路图像、15Hz。新输入表示不改变视频、标签和时间对齐。
- 专用统计：`assets/pi05_fr3_cartesian_pose_state_droid_h15/fr3_insert_red_block_into_green_block_clean_123eps_cartesian_flange/`。
- 统计包含43,210个pose状态与648,150个H15动作向量（包含episode末尾padding）；state与actions分别计算，不复用旧关节状态统计。
- 普通推理与训练契约RTC关闭；本次不新增RTC或其他控制平滑设置。

## 训练参数

| 参数 | 设置 |
| --- | --- |
| 初始化 | 已按官方对象校验的原始 `pi05_droid` |
| 视觉编码器 | 全量微调，图像LoRA rank0 |
| 动作专家及投影 | 全量微调 |
| 语言主干 | 冻结，语言LoRA rank16 |
| 正式训练 | 40,000次优化器更新 |
| batch / 累积 | 8 / 1 |
| seed | 42 |
| 学习率 | warmup2000，峰值5e-5，余弦衰减至40k，末值5e-6 |
| 训练EMA | 关闭 |
| 保存 | 每1000步，最近2份＋每10k，最终39999 |
| GPU | GPU0，`GPU-a14079ef-c7eb-5e20-6602-3ec286a9bb94` |

初查GPU0为RTX PRO 6000 Blackwell、97,887MiB显存，16MiB占用、利用率0%；GPU1有其他满载任务。启动器在真正启动前再次核验GPU0无计算进程，并持有GPU及实验锁。

## 独立目录

```text
服务器项目：
/data/mqz/pi05_fr3_cartesian_pose_state_droid

配置：
pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k

实验：
insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1

最终目标检查点（训练完成后生成）：
/data/mqz/pi05_fr3_cartesian_pose_state_droid/checkpoints/pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k/insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1/39999
```

服务器 `models/`、`datasets/` 引用旧DROID工程的原始基模与数据，只用于读取；源码、统计、缓存、日志和新检查点位于新目录。

## 流水线与查看进度

启动入口为 `local_deploy/launch_cartesian_pose_state_droid_remote.py`，依次执行：

1. CPU审计数据/归一化/实际Loader/官方基模参数形状及可训练范围。
2. 独立的2步试训，保存检查点。
3. 仅用记录图像和pose状态重载，检查普通输出为有限15×8。
4. 丢开试训权重，从原始DROID基模正式训练40k。
5. 对最终39999再次做记录输入保存重载检查。

日志和阶段状态可以通过SSH查看：

```bash
ssh mqz@10.10.30.206
cd /data/mqz/pi05_fr3_cartesian_pose_state_droid

tail -f logs/cartesian_pose_state_training/insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1.pipeline.log
```

```bash
cd /data/mqz/pi05_fr3_cartesian_pose_state_droid
cat tmp/server_setup/insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1.pipeline.json
```

两步试训日志为同一日志目录下实验名加 `_smoke.log`；输入验证、试训重载和最终重载报告写入 `tmp/server_setup/`，文件名对应实验名。

启动记录为 `.job.json`，GPU选择记录为 `.gpu_selection.json`。已存在正式或试训检查点时流水线拒绝覆盖；再次执行启动器前应先检查已有任务状态，避免重复提交。

本次只启动服务器训练，不连接机器人或相机。训练loss与真机成功率需分开评估；新模型完成后还需按新的pose状态输入契约适配部署客户端。

## 实际启动与进度（北京时间2026-11-20 00:03:24实读）

已从206服务器读取当前状态：流水线为 `running`，阶段为 `formal_training`。正式训练阶段于 `2026-11-19T10:05:25.799034Z`（北京时间2026-11-19 18:05:25）开始，重新加载原始官方 `pi05_droid` 初始化，未接续两步试训权重。

- CPU输入与范围审计：`passed`；可训练参数872,771,344，已核验全pose状态输入、不做J7减π/4，以及视觉全量、动作全量、语言LoRA的可训练范围。
- 两步试训：`completed`；普通推理的真实保存重载检查 `passed`，GPU输出形状为 `[15, 8]` 且数值有限。加载耗时4394.916ms，首次推理（含编译）8203.046ms。
- GPU0：训练进程PID `2654688`，约33,450MiB显存占用，利用率100%；GPU1原进程PID `25210` 继续满载。
- 正式训练最新记录：`step 24520 / 40000`，该步 `loss 0.0151`。这是训练中的单步记录，不代表最终训练结果或真机成功率。
- 当前已提交的检查点：`10000`、`20000`、`23000`、`24000`。最终 `39999` 检查点与最终保存重载检查尚未生成，训练仍在进行。
