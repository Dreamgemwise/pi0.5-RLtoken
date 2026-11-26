# 松灵/Piper执行链路对齐

2026-11-12后续更新：本文记录的队列融合仍保留，末级已增加受约束参考后端，RTC也已切换到约束后预测。当前启动与验证以[受约束位置参考部署](受约束位置参考部署.md)为准；旧融合参考仅在显式`native`对照模式使用。

2026-11-12。按用户指定，只参考tea_mem的`clients/piper_collect_ros2`松灵/Piper路径，不参考该仓库的Franka示例。

当前执行链：

~~~text
实际状态＋两相机
→ π0.5＋RTC（H50，10个flow步，guidance0.3）
→ 块内双向EMA（alpha0.35，blend0.35）
→ 旧队列继续执行
→ 新结果在控制端采纳时按真实时间对齐
→ 未执行重叠队列线性交叉融合（包含夹爪维）
→ 保持15Hz目标时间轴的连续线性插值
→ FR3驱动接口的单次速度/加速度/jerk限制
~~~

参考源码：`/home/mscape/Downloads/tea_mem-main(1)/tea_mem-main/clients/piper_collect_ros2/src/piper_collect_apps/piper_collect_apps/rtc_action_buffer.py`、`rtc_policy_adapter.py`和`rtc_action_publisher.py`。

## 队列行为

按tea的temporal模式，重叠区长度L取旧队列剩余部分与新队列的共同长度；旧队列不足时补旧末点。`POSITION_OVERLAP_STEPS=0`表示自动取共同剩余长度，`POSITION_MIN_OVERLAP_STEPS=4`表示最小补齐窗口，不是固定只融合4步。

重叠未来目标按：

\[
M_i=\left(1-\frac{i}{L-1}\right)O_i+\frac{i}{L-1}N_i.
\]

第一项保留旧目标、最后一项采用新目标；额外保留实际采纳时刻的旧位置，避免网络延迟导致交接位置跳变。未来不足2行的临期结果被丢弃，旧计划继续执行。内部节点容量固定，不递归累积过去所有计划。

关节和夹爪采用相同融合窗口，夹爪沿原15Hz行时钟触发，保留用户此前要求的首次闭合锁和FR3夹爪阈值。该锁属于本机要求，不是松灵源码的默认功能。

本机1kHz插值沿相同线段执行，因此在相邻目标中点时得到`(A+B)/2`。无需再延长一倍动作时间；不会把15Hz行时间轴变成7.5Hz。松灵原生ROS发布和本机FCI接口的硬件层不同。

**线性队列方案保证采纳点位置衔接，不保证所有节点的速度连续。** 此次没有采用额外quintic/Hermite插值、三阶阻尼参考跟踪或额外action scale。

## RTC采用控制端融合目标队列

C++状态返回`execution_status.position_plan`，版本为`time_aligned_queue_v1`，包含融合节点、原始行时间、实际动作ID和有效夹爪队列。客户端按这一曲线重采样下一次RTC的previous，不再把尚未采纳的原始模型提案当成已执行计划。

该反馈目前仍位于末级位置限幅之前，不等于最终发送参考或机器人实测轨迹。2026-11-12 13:31实机日志已显示融合目标与发送参考之间新增摆动；后续最终参考反馈和受约束轨迹方案见[当前抖动问题解决方案汇总](当前抖动问题解决方案汇总.md)。

`BOUNDARY_BLEND_STEPS=0`现在表示不再由Python重复融合；控制端自动队列融合始终生效。非0值会明确报错，避免叠加两套衔接。

## FR3接口必要适配

底层限幅的位置、速度和加速度统一来自同一发送历史；位置模式关闭libfranka默认低通，避免混用低通前的位置与低通后的导数。只有一套原生`limitRate`，没有新增位置参考滤波。旧速度模式保留原有滤波设置。

退出推理发送显式`stop_requested`：立即取消旧运动队列和未接受的未来夹爪行，通过速度目标0的限幅制动再保持；限幅历史和首次闭合锁不重置。ACK表示已采纳停止请求，不表示物理停稳；已经被夹爪线程接受的动作不回滚。

## 构建与验证

已重新构建`examples/fr3_realtime_libfranka/build-local/robot_server`。8项C++测试和72项相关Python测试通过，包括队列时钟、线性权重、夹爪行、停止、协议、旧速度行为与限幅历史。

将12:27日志的22个固定模型提案通过生产C++算法离线回放：直接换块的采纳点最大目标差约0.08261rad（4.73°），队列融合模式为0；C++反馈与Python的1100组RTC未来采样点最大差约1.19e-7rad。测试不连接机器人，也没有重新生成模型观测。

**离线限幅参考仍出现追赶摆动，不能把目标交接消除等同于真机晃动解决。** 原生位置限幅器只约束导数，不保证不可行位置序列的无振荡跟踪；当前按用户要求保留松灵线性队列方案，没有叠加其他参考滤波。后续真机需从新日志核对跟踪误差与接触情况。

回放图与完整证据：`tmp/analysis/20261112_piper_control_alignment/queue_replay_comparison.png`、`alignment_validation.json`。该回放没有机器人动力学、视觉反馈闭环或接触仿真，不能用于推断插孔成功率。

## 当前多终端命令

完整命令在[服务器20k真机测试.md](服务器20k真机测试.md)。先退出旧终端2/4，再用新二进制启动。终端3的checkpoint与RTC服务参数无需更换。

终端2：

~~~bash
cd /home/mscape/new_pro/pi0.5
ROBOT_FCI_IP=172.16.0.2 \
FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local \
DYNAMICS_FACTOR=0.2 \
POSITION_OVERLAP_STEPS=0 \
POSITION_MIN_OVERLAP_STEPS=4 \
./local_deploy/start_robot_position_server_local.sh
~~~

终端4继续使用原来的相机、3Hz请求、EMA0.35/0.35、`BOUNDARY_BLEND_STEPS=0`和RTC15/0.3。客户端若发现旧控制程序没有`time_aligned_queue_v1`反馈，会要求重启新版控制服务。
