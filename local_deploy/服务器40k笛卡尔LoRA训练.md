# 笛卡尔策略：语言/视觉 LoRA＋完整动作专家，40k

2026-11-16 按用户要求，将服务器训练方向切换到笛卡尔模型。此前关节角40k实验已停止，检查点保留；本实验使用新的配置、实验名与检查点目录。

2026-11-17 北京时间01:01已完成全部40,000次更新及最终39999的离线重载。最后记录的step39990训练loss为0.0102，最后1000步日志均值0.010319、中位数0.0098，未发现NaN或训练异常。检查点39999已于当日上午下载到本机，19个文件共5.88GiB，SHA256全量匹配，本机5090离线加载和50×8动作输出检查通过。启动入口见[笛卡尔40k模型本机测试](笛卡尔40k模型本机测试.md)。

服务器：`mqz@10.10.30.206`，项目：`/data/mqz/pi05_fr3_cartesian`。北京时间15:25启动检查流程，15:27:55进入正式训练，使用 GPU0；GPU1 的其它任务正常运行。15:29:45确认已记录到Step80，损失和梯度为有限值，训练PID为1291317、pipeline进程组1266094。启动初期损失仍有波动，不能据此评价收敛结果。

## 训练定义

| 项目 | 本次设置 |
| --- | --- |
| 配置 | `pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k` |
| 实验 | `insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1` |
| 初始化 | 校验过的官方原始 `pi05_base`，从头微调 |
| 语言 | `gemma_2b_lora`，rank16 / alpha16，基础权重冻结 |
| 视觉 | SigLIP每层attention的Q/K/V/out及MLP两层LoRA，rank16 / alpha16，基础权重冻结 |
| 动作 | `gemma_300m`完整专家及动作输入/输出投影、时间MLP全量训练 |
| 可训练参数 | 466,662,944 |
| 数据 | 全123集、43,210帧；两路224×224图像；名义15Hz |
| 观察 | 实测七关节角＋夹爪；J7输入沿用减π/4定义 |
| 标签 | 下一帧名义基座到法兰的绝对xyz(m)＋四元数xyzw＋夹爪，共8维 |
| horizon / 模型维度 | 50 / 32；padding不计入有效动作维度损失 |
| batch / 梯度累积 | 8 / 1，有效batch8 |
| 优化器更新 | 40,000，最终检查点索引39999 |
| 学习率 | warmup2000，peak5e-5，cosine周期40000，结束5e-6 |
| 训练权重EMA | 关闭 |
| 保存 | 每1000步，最近2份及每10000步周期节点 |

旧笛卡尔20k配置的视觉编码器是全量训练。本次新增可选视觉LoRA；它默认关闭，不改变旧模型参数树。视觉LoRA新增参数8,695,296，B矩阵零初始化，基础权重路径及形状不变。视觉patch embedding、位置编码、LayerNorm、输出head保持冻结。

## 启动验收与后台流程

本机视觉LoRA与已有LoRA回归共16项通过，已有笛卡尔训练契约2项通过。服务器视觉LoRA及参数范围审核单元测试20项通过；服务器全量数据和模型参数审核通过：全部51个非LoRA参数叶与官方原始基座键、形状一致，只新增22个LoRA参数叶。

后台pipeline依次执行：CPU输入及训练范围审核 → 独立两步训练 → 保存重载并以真实episode109图像推理 → 从原始官方基座重新开始正式40k → 最终检查点重载。前述两步训练、checkpoint1保存和重载已全部通过，真实图像推理得到有限50×8输出，metadata与归一化匹配。两步检查使用独立`_smoke`实验，不计入正式40k，也不以其权重初始化正式训练。

模型、数据和保存重载验收不连接机器人，不证明实际插孔成功率。此处沿用之前审计过的名义法兰标签，没有重新标定历史工具尖端、补回相机曝光时间或新增成功示范。

## 查看进度

```bash
ssh mqz@10.10.30.206
cd /data/mqz/pi05_fr3_cartesian
cat tmp/server_setup/insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1.pipeline.json
tail -f logs/cartesian_training/insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1.log
```

启动检查阶段的训练日志：

```bash
tail -f /data/mqz/pi05_fr3_cartesian/logs/cartesian_training/insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1_smoke.log
```

正式训练的检查点目录：

```text
/data/mqz/pi05_fr3_cartesian/checkpoints/
  pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k/
    insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1/
      <step>/
```

新的视觉LoRA检查点必须搭配本次配置加载，不能用旧20k配置丢弃适配器。离线重载示例（仅在对应检查点保存完成后）：

```bash
cd /data/mqz/pi05_fr3_cartesian
PYTHONPATH=src:packages/openpi-client/src \
CUDA_VISIBLE_DEVICES=0 \
/home/mqz/miniforge3/envs/openpi-dev/bin/python \
local_deploy/check_cartesian_policy_offline.py \
  --config pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k \
  --checkpoint checkpoints/pi05_fr3_insert_cartesian_flange_vlm_lora_action_full_40k/insert_cartesian_flange_pi05_base_vlm_lora_action_full_40k_v1/39999 \
  --report tmp/server_setup/cartesian_lora40k_manual_reload.json
```

## 审计记录

- 本机：`tmp/analysis/20261116_cartesian_lora40k/server_inputs.json`、`training_job.json`、`smoke_reload.json`、`health_snapshot.json`。
- 服务器：`tmp/server_setup/<实验名>.inputs.json`、`.job.json`、`.pipeline.json`、`.smoke_reload.json`，最终`.final_reload.json`在完成后生成。
- 部署前原文件备份：`tmp/server_setup/cartesian_lora40k_backup_20261116/`。
- 独立启动脚本：`local_deploy/train_cartesian_lora40k_server.sh`、`train_cartesian_lora40k_pipeline.sh`。

不要重复启动同名实验或设置overwrite。恢复已有正式训练时需要明确使用相同数据、归一化、模型配置和总40k目标；`STEPS=40000`表示总目标，不是在已有步数上再加40k。
