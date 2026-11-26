# 末端模型 → IK → 关节 OTG → JointImpedance：独立对照入口

本文件对应单独保留的 IK 对照链路。模型仍是服务器训练的绝对法兰位姿 `19999`，使用同一个 8013 模型服务；推理端将法兰目标转为原始关节角，再由现有 C++ 关节 OTG 和 JointImpedance 执行。RTC、输出 EMA、新旧动作队列平均均关闭。

已同步采用 [四元数几何校验](四元数几何校验说明.md)：原始输出模长 `[0.5,1.5]` 门槛继续取消，保留有限值／近零检查、单位化和符号连续化。首姿态、相邻姿态及时间对齐的近端重规划角差限制已恢复，默认均为5°，重规划窗口为0.5秒；IK前后均检查。IK求解、原关节跳变约束、C++速度／加速度／jerk约束与碰撞阈值继续保留。此次不改模型或频率，未执行真机测试。

```text
实际关节＋测量夹爪＋前视／腕部图像
→ π0.5：50 行绝对名义法兰位姿，15Hz
→ 四元数归一化和连续化
→ 名义法兰局部 IK：原始硬件关节角
→ 按原始观测时间戳跳过过期行，切换新后缀
→ 保留 q/v/a 的连续关节 OTG
→ JointPositions + JointImpedance
```

原来的 `start_robot_cartesian_policy_local.sh` 和 `start_cartesian_inference_local.sh` 仍走原生 `CartesianPose + CartesianImpedance`，不执行客户端 IK。本文件的新命令均带 `_ik_`，避免入口混用。旧消息中的 `DYNAMICS_FACTOR` 和 `POSITION_*` 对原生 Cartesian 服务无效；它们对本文件的关节 OTG 服务才有效。

## 启动顺序

先退出旧终端4动作客户端、终端2控制服务及占用 GPU 的旧策略服务。新旧控制服务共用 5555／5556，不能并行。下列命令不会复位机器人，也不会改变碰撞阈值或显式设置阻抗刚度。

### 终端3：模型服务

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/new_log_run.sh cartesian_ik_joint_20k

CARTESIAN_POLICY_PORT=8013 \
CARTESIAN_POLICY_DIR=/home/mscape/new_pro/pi0.5/checkpoints/pi05_fr3_insert_cartesian_flange_server/insert_cartesian_flange_pi05_base_batch8_20k_v1/19999 \
./local_deploy/start_cartesian_policy_local.sh
```

等待模型服务监听 8013。该服务仍输出法兰位姿，不要换成 8012 关节模型。默认权重为：

```text
checkpoints/pi05_fr3_insert_cartesian_flange_server/insert_cartesian_flange_pi05_base_batch8_20k_v1/19999
```

### 终端2：关节 OTG 和 JointImpedance

```bash
cd /home/mscape/new_pro/pi0.5

ROBOT_FCI_IP=172.16.0.2 \
FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local \
DYNAMICS_FACTOR=0.2 \
POSITION_ACCELERATION_FACTOR=0.1 \
POSITION_JERK_FACTOR=0.04 \
POSITION_LOOKAHEAD_SEC=0.08 \
./local_deploy/start_robot_cartesian_ik_local.sh
```

该入口固定 `joint_position + otg + direct_suffix + JointImpedance`。`direct_suffix` 不对新旧目标平均；OTG 仍保存连续状态并施加速度／加速度／jerk 约束。此处不是以前的 `blend` 队列，也不需要用 RTC 约束前缀。

### 终端4：末端模型推理、IK 和动作发送

```bash
cd /home/mscape/new_pro/pi0.5

PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 \
WRIST_CAMERA=/dev/video2 \
FRONT_TRANSFORM=none \
WRIST_TRANSFORM=none \
ROBOT_HOST=127.0.0.1 \
POLICY_HOST=127.0.0.1 \
CARTESIAN_POLICY_PORT=8013 \
REQUEST_HZ=3.0 \
CAMERA_FRAME_TIMEOUT=0.25 \
MAX_IK_JOINT_JUMP=0.15 \
NO_SEND=0 \
./local_deploy/start_cartesian_ik_inference_local.sh
```

只预览时，把 `NO_SEND=0` 改为 `NO_SEND=1`：仍使用终端2的实时观测与双相机，只计算模型和 IK，不发送动作。无显示器时可设 `DISPLAY_IMAGES=0`。

## 约定与参数

- 模型每次预测50行，行间隔1/15秒。`REQUEST_HZ=3` 每约333ms申请新块，并不等待每行实际到位；实际保留步数取决于推理＋IK耗时、采纳时间与替换时间。
- 模型输出是 `fr3_link0 → fr3_link8` 名义法兰位姿。IK 使用同一训练 URDF 直接解法兰，不把 `F_T_EE` 乘到法兰目标上再当作法兰求解；物理末端效果仍受机器人工具配置和运动学误差影响。
- 模型观测的第7轴按训练约定减 π/4。IK 的种子和输出均为原始硬件角度，输出不再加减 π/4。
- `MAX_IK_JOINT_JUMP=0.15` 是局部 IK 跳变检查（rad），不是动作缩放或速度因子。求解失败或目标越界应拒绝，不用裁剪／换分支掩盖。
- `DYNAMICS_FACTOR=.2` 调关节速度边界；`.1/.04` 分别调关节加速度／jerk 边界；`POSITION_LOOKAHEAD_SEC=.08` 是低层参考跟踪前视。
- 不做动作幅度缩放；不做模型输出 EMA；不做队列平均；不是原生 Cartesian OTG。关节 OTG 本身会带来有限跟踪滞后，不能保证每个模型目标按原截止时间到达。
- 默认 chunk 年龄上限0.5秒，机器人／夹爪／图像新鲜度0.25秒。首次 JIT 预热可能超过10秒，过期结果丢弃；后续日志应同时核对推理、IK和总观测年龄。
- 夹爪仍按动作行和现有首次闭合锁执行；本入口不改变其反馈、保护阈值或默认夹爪力。

退出时先停止终端4，等待 `IK joint exit brake acknowledged`，再停止终端2。正常 chunk 使用原始观测时间戳；退出消息以当前发出时间单独请求制动，不要求旧观测仍新鲜。运行期 IK 失败、处理超时或反馈异常会退出并请求制动，首轮过期预热结果直接丢弃。下一轮重启终端2，以清除客户端所有权和停止状态。

## 只检查命令，不启动服务

下列命令打印展开后的参数，不连接机器人、相机或模型：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/start_robot_cartesian_ik_local.sh --print-command
./local_deploy/start_cartesian_ik_inference_local.sh --print-command
```

也已通过真实 C++ binary 的 `--check-config`（在构造机器人连接前返回）：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/start_robot_cartesian_ik_local.sh --check-config
```

## 本次新增入口的验证

- 模型启动脚本资产预检通过，没有重新加载 GPU 模型。
- 两个新启动脚本的展开命令、客户端 `--help`、机器人服务 `--check-config` 均实际执行通过；后者返回 `robot_connection_created=false`。
- 新客户端与 FK／IK 约定、原生笛卡尔客户端的相关离线测试通过。覆盖纯预览不创建动作发送器、普通采样不传 RTC 前缀、IK 原始关节角／夹爪保真、时间轴保留、错误服务／外来动作拒绝，以及失效时退出制动。
- 使用此前真实模型保存的 episode109 frame0／70／120 三组预测，分别求解 48 行未过期目标，IK 约49～53ms，最大名义法兰位置残差小于0.005mm、姿态残差小于0.000025rad。它们是名义 IK 求解残差，不是机器人物块对孔的真实误差。

验证数据：[recorded_validation.json](../tmp/cartesian_ik_setup/recorded_validation.json)。本次未连接机器人、未新采相机或执行真机动作；首次端到端真机效果待验证。原生笛卡尔后端的历史验收不能代替本 IK 链的真机验收。
