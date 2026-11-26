# 关节角40k：完整动作专家＋语言和视觉LoRA

2026-11-17按用户要求启动独立微调实验。服务器`mqz@10.10.30.206`，项目`/data/mqz/pi05_fr3_position`，GPU0。此前停止的全参数40k实验保留原状态和检查点；本实验使用新的配置与目录。

**2026-11-17北京时间11:19已按用户要求停止本实验。**最后训练日志到1900步，完整保留1000步检查点。训练、数据加载和pipeline进程均已退出，GPU0显存释放，状态为`user_stopped`，不会自动继续。停止记录：服务器`tmp/server_setup/insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1.user_stop.json`，本机`tmp/analysis/20261117_joint_lora40k/user_stop.json`。后续切换到[笛卡尔SigLIP全量40k实验](服务器40k笛卡尔视觉全量训练.md)。

## 配置

| 项目 | 设置 |
| --- | --- |
| 训练配置 | `pi05_fr3_insert_joint_position_vlm_lora_action_full_40k` |
| RTC推理配置 | `pi05_fr3_insert_joint_position_vlm_lora_action_full_40k_rtc` |
| 实验名 | `insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1` |
| 初始化 | 校验过的官方原始`pi05_base` |
| 动作专家 | `gemma_300m`全量训练，含动作投影和时间MLP |
| 语言 | `gemma_2b_lora`，rank16/alpha16，基础权重冻结 |
| 视觉 | SigLIP attention Q/K/V/out及MLP两层LoRA，rank16/alpha16，基础权重冻结 |
| 可训练参数 | 466,662,944 |
| 数据 | 全123条、43,210帧、246个双视角视频，标称15Hz |
| 观察 | 七关节角＋夹爪、前视和腕部图像；J7输入减π/4 |
| 动作标签 | 下一帧原始硬件七关节角(rad)＋夹爪；J7输出无偏置，末帧保持 |
| horizon/模型维度 | 50/32，真实动作8维 |
| batch/累积 | 8/1，有效batch8 |
| 更新总数 | 40,000；最终检查点索引39999 |
| 学习率 | warmup2000，peak5e-5，cosine总周期40000，结束5e-6 |
| 参数EMA | 关闭 |
| 保存 | 每1000步，最近2份及每10000步周期节点 |

使用关节专用归一化，SHA256为`7f434846cd959b1f4019738fd1efd6095c7d0f481df0dc2dcd4d5f65f2d49956`。不使用笛卡尔标签或其归一化，也不从已有任务微调权重续训。

## 启动流程和验证

北京时间10:48启动独立后台pipeline：全量CPU参数/数据审核 → 独立两步试训 → 保存并重载 → 普通与RTC推理各验证有限50×8输出 → 从官方原始基座重新开始正式40k → 最终重载。

两步试训、checkpoint1提交及普通/RTC重载已全部通过。正式训练于2026-11-17北京时间10:51:15开始；10:52:43核验已记录到Step50，训练loss为0.2109，梯度和输出均为有限值，无训练报错。训练PID为1841064，pipeline进程组1815400；GPU0占用约16.7GiB，GPU1其它任务正常运行。正式训练从官方原始基座重新初始化，不继承两步试训权重。

服务器33项视觉LoRA及新关节审核/重载测试通过；全量审核确认语言和视觉主干均冻结，只有LoRA及完整动作专家可训练。51个非LoRA参数叶与官方基座的键、形状完全匹配，全部关节next-state标签、视频和归一化来源SHA通过。启动检查不连接机器人或相机，不评估插入成功率。

## 查看进度

```bash
ssh mqz@10.10.30.206
cd /data/mqz/pi05_fr3_position
cat tmp/server_setup/insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1.pipeline.json
tail -f logs/position_training/insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1.log
```

两步试训使用独立日志和`_smoke`实验，不计入正式40k更新：

```bash
tail -f /data/mqz/pi05_fr3_position/logs/position_training/insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1_smoke.log
```

检查点保存目录：

```text
/data/mqz/pi05_fr3_position/checkpoints/
  pi05_fr3_insert_joint_position_vlm_lora_action_full_40k/
    insert_joint_position_pi05_base_vlm_lora_action_full_40k_v1/
      <step>/
```

后续重载必须选择新模型配置以保留视觉LoRA；旧20k或已停止的全参数40k配置的参数树不同。

## 记录与脚本

本机审核记录：`tmp/analysis/20261117_joint_lora40k/`，包括`server_inputs.json`、`training_job.json`、`smoke_reload.json`、`health_snapshot.json`；服务器记录：`tmp/server_setup/<实验名>.inputs.json`、`.job.json`、`.pipeline.json`、`.smoke_reload.json`、`.health.json`，最终生成`.final_reload.json`。

新增脚本：`train_position_lora40k_server.sh`、`train_position_lora40k_pipeline.sh`、`verify_position_lora40k_inputs.py`、`check_position_lora40k_policy_offline.py`。

部署前文件备份在服务器`tmp/server_setup/joint_lora40k_backup_20261117/`。不要重复启动同名实验或使用overwrite。
