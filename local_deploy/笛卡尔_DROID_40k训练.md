# 第一个服务器：笛卡尔 DROID H15 40k

服务器 `mqz@10.10.30.206`，独立目录 `/data/mqz/pi05_fr3_cartesian_droid`，
GPU0 固定 UUID `GPU-a14079ef-c7eb-5e20-6602-3ec286a9bb94`。

使用原始官方 `gs://openpi-assets/checkpoints/pi05_droid`，逐对象固定 generation、校验大小、CRC32C 和 MD5。
保留原 `pi05_base` 实验；其他 GPU 任务不做修改。

数据为原 insert 123 条、43210 帧、246 个双相机视频，名义频率 15Hz。
输入是当前真实记录的 7 关节角＋夹爪及两幅图像，J7 仅在输入侧减 π/4。
标签是下一帧的绝对笛卡尔目标 `[x,y,z,qx,qy,qz,qw,gripper]`，H15 即 `15×8`。
位置单位为米，坐标为 `fr3_link0` 到 `fr3_link8` 的标称 URDF FK，未额外叠加工具变换。
这是原始记录关节的标称正运动学结果，不视为已完成真实工具尖端标定。
四元数标签单位长度且在每条 episode 内符号连续。内部补到32维的部分不计损失。

- 微调：SigLIP 全量、动作专家/投影全量、语言 LoRA rank16，872771344 个可训练参数。
- 训练：40000 优化器更新，batch8、累积1、单GPU、seed42，训练 EMA 关闭。
- 学习率：warmup2000、峰值5e-5、余弦衰减40000、末值5e-6。
- 保存：每1000步，保留最近2份及每10000步，最终检查点39999。
- 数据归一化：独立 `assets/pi05_fr3_cartesian_droid_h15/`，不复用旧 H50 统计。
- 流程：严格基础权重/数据/真实Loader检查→独立两步试训→保存重载普通和RTC `15×8`→从原始DROID重新开始正式40k→最终重载核验。

配置：`pi05_fr3_insert_cartesian_flange_droid_vision_full_action_full_language_lora_40k`。
实验：`insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1`。

在服务器项目内查看日志：

```bash
tail -f logs/cartesian_training/insert_cartesian_flange_pi05_droid_vision_full_action_full_language_lora_40k_v1.pipeline.log
```

状态位于 `tmp/server_setup/<实验名>.pipeline.json`、`.job.json`、`.inputs.json`、`.smoke_reload.json`。
本机启动/校验记录在 `tmp/analysis/20261118_cartesian_droid_training_deploy/`。
脚本只启动训练，不连接机器人或相机。
