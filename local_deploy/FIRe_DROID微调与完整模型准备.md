# FIRe：DROID基座微调与完整模型准备

最终用户设定：输出`15×8`，前六维末端相对动作、第七维夹爪、第八维固定零；SigLIP全量、动作专家全量、语言LoRA，40,000次优化器更新。

**2026-11-17北京时间17:55:05已在新服务器GPU0正式开始40k训练。**官方DROID的20个对象全部通过固定generation及CRC32C/MD5校验；完整CPU参数、数据、真实loader预检通过，独立两步试训和checkpoint1保存重载通过，重载输出为有限`15×8`动作、末维精确零。17:58:31核验已记录到Step260、训练loss为0.1803，训练PID152171，pipeline进程组127869；GPU0显存约32.6GiB、利用率100%，GPU1空闲。训练阶段JSON为`formal_training`，未发现NaN或训练报错。

两步试训使用独立`_smoke`实验，loss为1.1538、0.8261。正式训练重新从官方`pi05_droid`初始化，不从试训或此前任务权重续训。早期loss不能与旧绝对位姿模型直接比较，两者的动作与归一化语义不同。

## 数据与动作定义

新数据集：`datasets/fr3_insert_red_block_into_green_block_clean_123eps_fire_eef_delta7`，完整123集、43,210帧、246个双视角视频，标称15Hz。原始数据未修改，375个来源文件SHA256前后复核一致。

| 列 | 内容 |
| --- | --- |
| `observation.state` | 9维：名义法兰xyz、四元数wxyz、两个推导的对称手指位置 |
| `action` | 8维审计标签：单步SI局部位移3、相对Euler XYZ(rad)3、下一帧夹爪闭合量、零 |
| `target.eef_pose` | 下一帧绝对名义法兰xyz+wxyz，7维；末帧保持 |
| `target.gripper_position` | 下一帧夹爪闭合量，1维；末帧保持 |
| `observation.joint_state`等来源列 | 原始关节、夹爪、绝对位姿、动作和帧索引的可追溯旁路 |
| `observation.force_available` | false，没有历史真实力标签 |
| `observation.tcp_measured` | false，历史位姿由名义模型FK得到 |

训练不把`action`单步差分拼接成未来chunk。LeRobot以同一未来时钟采样两个target列，所有15行统一相对当前观察锚点计算。设观察位姿为`T_t=(R_t,p_t)`、第k行目标为`t+k+1`：

```text
delta_p[t,k] = R_t.T @ (p[t+k+1] - p_t)
delta_R[t,k] = R_t.T @ R[t+k+1]
action_native[t,k] = [delta_p / 0.05, EulerXYZ(delta_R), gripper[t+k+1]]
```

越界目标保持末帧，并用同一padding mask屏蔽pose和gripper的越界未来行。模型内部维度保留32以兼容官方权重，只对前7个真实通道计损失；推理取这7维，夹爪限至`[0,1]`，再附加一个精确零，得到`15×8`。

输出平移的原生单位为0.05m，旋转为相对Euler XYZ弧度，不是旋转向量，也不是世界Euler角逐元素相减。每行都针对请求锚点解码，不能逐行积分：

```text
p_target = p_ref + 0.05 * R_ref @ action_xyz
R_target = R_ref @ EulerXYZ_to_matrix(action_rpy)
```

数学、padding、夹爪和批次接口测试已通过；真实生产loader验证batch`8×15×32`、前7维loss以及缺失第三相机的`mask=False`。新服务器共82项数据和接口检查通过。

## 初始化与训练

服务器：`handsome@192.168.1.88`。

项目：`/home/handsome/mqz/pi05_fire_insert`。

独立环境：`/home/handsome/mqz/envs/pi05-fire`。从服务器原有OpenPI环境复制，不修改原环境。没有把登录密码写入文件。

| 项目 | 设置 |
| --- | --- |
| 官方基座 | `gs://openpi-assets/checkpoints/pi05_droid`，固定对象generation并校验CRC32C/可用的MD5 |
| 配置 | `pi05_fr3_fire_delta7_droid_vision_full_action_full_language_lora_40k` |
| 实验 | `insert_fire_delta7_pi05_droid_vision_full_action_full_language_lora_40k_v1` |
| SigLIP | 全部414,803,696参数可训练，无视觉LoRA |
| 动作专家及投影/时间MLP | 全部430,098,464参数可训练 |
| 语言 | LoRA rank16/alpha16，27,869,184参数可训练，语言主干冻结 |
| 总可训练参数 | 872,771,344 |
| batch/累积 | 8/1；单张空闲96GB GPU |
| 更新 | 40,000；最终检查点39999 |
| 学习率 | warmup2000，peak5e-5，cosine周期40000，end5e-6 |
| 训练权重EMA | 关闭 |
| 保存 | 每1000步，最近2份及每10000步周期节点 |
| 归一化 | 独立state9/actions7，使用真正共享锚点H15标签，不复用DROID原动作统计 |

后台流程：等待官方DROID完整校验 → 全量参数/数据/生产loader检查 → 选择空闲GPU → 独立两步试训 → checkpoint1重载及真实图像`15×8`推理 → 从官方DROID重新初始化正式40k → 最终重载。试训不计入正式40k，也不作为正式初始化。阶段JSON是当前状态的依据，不能把下载或试训当作正式训练已开始。

检查状态与日志：

```bash
ssh handsome@192.168.1.88
cd /home/handsome/mqz/pi05_fire_insert
cat tmp/server_setup/insert_fire_delta7_pi05_droid_vision_full_action_full_language_lora_40k_v1.pipeline.json
tail -f logs/fire_training/insert_fire_delta7_pi05_droid_vision_full_action_full_language_lora_40k_v1.log
```

模型下载进度在服务器`/home/handsome/mqz/setup_logs/fetch_pi05_droid_proxy48.log`。已下载范围可续传；只有所有官方对象校验通过，才原子发布`models/pi05_droid`。

本次下载现已完成，临时下载网络转发已关闭。原始来源证明位于`models/pi05_droid/base_provenance.json`。本机保留启动和验收记录：`tmp/analysis/20261117_fire_training_deploy/health_snapshot.json`、`server_records/`及`deployment_manifest.json`；新数据摘要见`tmp/analysis/20261117_fire_delta7/dataset_summary.json`。服务器部署的485个代码、数据与统计文件已逐一通过SHA256对照。

## 与原FIRe的对应关系

参考仓库：[RCILab/FIRe](https://github.com/RCILab/FIRe)，固定提交`8a7f52cc2eb8bb0c2f27e49e6e18f22d6887e733`。

原仓库发布的是残差RL及VLA服务/执行接口，未公开π0.5的SFT配置或DROID初始化来源。DROID基座、视觉/动作全量和语言LoRA、40k是本次用户要求及本项目SFT适配，不把PPO参数当作VLA训练参数。H15来自官方OpenPI的`pi05_droid`配置；FIRe的π0.5执行端取8行、第4行预取下一块。

相关原代码：

- [共享观察锚点及相对Euler动作](https://github.com/RCILab/FIRe/blob/8a7f52cc2eb8bb0c2f27e49e6e18f22d6887e733/firelab/tasks/fire/fire_env.py)
- [0.05m单位](https://github.com/RCILab/FIRe/blob/8a7f52cc2eb8bb0c2f27e49e6e18f22d6887e733/firelab/tasks/fire/eef_frame_utils.py)
- [π0.5输入及三个相机](https://github.com/RCILab/FIRe/blob/8a7f52cc2eb8bb0c2f27e49e6e18f22d6887e733/firelab/tasks/fire/vla_env.py)
- [VLA服务依赖外部OpenPI及已微调权重](https://github.com/RCILab/FIRe/blob/8a7f52cc2eb8bb0c2f27e49e6e18f22d6887e733/scripts/vla_server.sh)

## 完整模型的后续阶段

这轮训练生成FIRe的VLA基策略，力觉残差仍需第二阶段训练：冻结VLA，在Isaac Lab建立对应红块/绿孔任务，用末端相对固定件位姿、速度、接触力、参考力阈值和上一指令训练PPO残差，再组合到同一动作坐标系。

已准备`FireBatchPolicy`和`serve_fire_policy.py`兼容FIRe的批量state9、相机和prompt请求，返回`B×15×8`。当前批适配按环境顺序推理，是接口正确性基线，64环境吞吐需后续向量化/性能验收。服务启动前检查所有坐标metadata、提交状态和state9/actions7统计，防止混用旧关节或绝对笛卡尔模型。

还需明确处理三项真实差异：

1. 历史数据是名义法兰`fr3_link8`，原FIRe输入为指尖中点。接入仿真/真机前必须统一基座、法兰与工具/指尖的变换；相同9维格式不等于相同物理坐标。
2. 当前只采到前视＋腕部两路；右外置图像保持缺失mask。手指位置由历史闭合量按`width=0.08*(1-g)`对称推导，未当成独立双指实测。
3. 原FIRe装配控制固定闭爪且只消费前6维。当前模型保留抓取开合能力，完整抓取→插入流程还需在控制端消费逐行第7维，进入接触装配后再启用前6维残差。没有历史真实力/孔位标签，不能填假零当真值。

本轮没有连接或移动机器人。损失为训练集flow-matching误差；保存重载成功不代表插入成功率。
