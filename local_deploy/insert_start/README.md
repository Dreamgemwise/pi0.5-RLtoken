# Insert 数据集代表初始姿态

来源固定为当前模型的 `fr3_insert_red_block_into_green_block_clean_123eps`，实际路径为：

```text
/media/mscape/83544E44A9DC06C6/red book/fr3_insert_red_block_into_green_block_clean_123eps
```

2026-11-12补充：外盘未挂载时，可显式选择本机同源的位置动作导出
`/home/mscape/new_pro/pi0.5/datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position`。
程序会检查转换来源、原始关节坐标约定和状态未修改标记，仍只接受这份insert123数据。
本轮已核对全部123集首帧与既有原始统计完全相同，代表样本仍为109、七关节目标逐值一致。
原始数据集与导出的parquet字节及摘要不同，不应混用文件SHA256。

统计全部 123 集 `frame_index=0` 的 `observation.state[:7]`。以七维关节空间欧氏距离之和最小的实际首帧（medoid）为目标，选中第 109 集第 0 帧。它也是距离各关节中位数最近的实际首帧。各集起点存在分散，这个目标是统计选出的代表起点，不是所有演示共有的唯一姿态。

```text
J1  0.09255766123533249
J2  0.01652565412223339
J3  0.23077096045017242
J4 -2.3538546562194824
J5 -0.030089683830738068
J6  2.2036571502685547
J7  1.3130764961242676
```

单位均为 rad，直接使用硬件原始角度，没有应用模型输入的 J7 减 pi/4 变换。

目标样本为 `data/chunk-000/episode_000109.parquet`，SHA256：

```text
02a9d1656f6dd546392e9e724a6507bc2680f088ca0985a1ca40c22bf585464c
```

`insert_start_summary.json` 保存全部 123 集首帧、均值、中位数、标准差、范围和来源摘要；`insert_start_joints.txt` 是传给 C++ 控制程序的七个目标角。

## 使用

先停止推理客户端和机器人控制服务，在机械臂已脱离接触且已退出 Reflex 后执行：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/go_insert_start_local.sh
```

默认先打开夹爪并等待完成，再以12秒五次平滑关节插值回到该目标。开爪失败或中断时不继续复位。若显式设置`NO_GRIPPER=1`或`RESET_OPEN_GRIPPER=0`，才会保持夹爪当前状态。脚本不会自动清除Reflex，也不执行避障规划。

只查看统计与目标、不连接机器人：

```bash
./local_deploy/go_insert_start_local.sh --preview
```

每次运行都会重新读取指定的insert数据并生成目标。默认原路径未挂载、数据缺失、集数/任务不匹配时直接报错，不回退到通用home或其他任务。可用INSERT_DATASET_DIR显式选择原始同名数据目录或经验证的同源joint_position导出；笛卡尔导出不被接受。ROBOT_FCI_IP默认172.16.0.2，TIME_TO_GO默认12.0。

使用本机同源导出：

~~~bash
cd /home/mscape/new_pro/pi0.5
INSERT_DATASET_DIR=./datasets/fr3_insert_red_block_into_green_block_clean_123eps_joint_position \
./local_deploy/go_insert_start_local.sh
~~~

已完成离线验证：完整脚本预览、数据集来源与目标 SHA256 核对、非 insert 目录拒绝，以及 10 项无效目标/时长检查。未执行真机回位。
