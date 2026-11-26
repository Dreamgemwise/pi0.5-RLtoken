# 绝对关节角 DROID 40k 实验

该实验在 `handsome@192.168.1.88` 的 GPU1 独立运行，项目为
`/home/handsome/mqz/pi05_joint_droid`。GPU0 的 FIRe 相对末端动作实验继续运行。

- 初始化：校验过对象校验和及固定版本的官方 `gs://openpi-assets/checkpoints/pi05_droid`。
- 数据：insert 123 条、43210 帧、双相机 246 个视频，名义频率 15Hz。
- 标签：下一帧原始硬件关节角 `q1...q7`（弧度）及夹爪闭合比例，共 8 个有效维度；末帧保持。不使用关节速度、末端位姿或旧微调模型。
- 每个 chunk 15 行，即 `15×8`；网络内部补到 32 维，额外维度不计损失。
- J7 的输入按现有 FR3 数据约定减 π/4；输出目标保持原始硬件角，不加偏移。
- SigLIP 全量、动作专家及投影全量、语言模型 LoRA rank16；872771344 个可训练参数。
- 40000 次优化器更新，batch8、累积1、单GPU、seed42、训练 EMA 关闭。
- 学习率 warmup2000、峰值5e-5、余弦衰减40000、末值5e-6。
- 每1000步保存，保留最近2份及每10000步检查点，最终索引39999。
- 独立两步 smoke 后严格核验保存元数据、H15归一化以及普通/RTC输出，再从原始DROID权重新建正式任务。

配置：`pi05_fr3_insert_joint_position_droid_vision_full_action_full_language_lora_40k`。

实验名：`insert_joint_position_pi05_droid_vision_full_action_full_language_lora_40k_v1`。

训练状态记录在服务器 `tmp/server_setup/<实验名>.pipeline.json` 和 `.job.json`；
日志在 `logs/position_training/<实验名>.pipeline.log`，两步试训有单独的 `_smoke.log`。
正式检查点在 `checkpoints/<配置>/<实验名>/`。

启动器 `local_deploy/launch_joint_droid_remote.py` 固定 GPU1 UUID，启动前核对空闲状态并取得任务锁，拒绝覆盖同名任务。
它只启动离线训练，不连接机器人或相机。启动/健康核验记录同步到本机
`tmp/analysis/20261117_joint_droid_training_deploy/`。
