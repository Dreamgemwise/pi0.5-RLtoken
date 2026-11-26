# 保持夹爪当前状态，末端升高5cm

独立程序：从当前参考位姿沿机器人基坐标系+Z上升0.05m，保持命令X/Y和姿态。默认运动8秒，端点保持0.5秒后结束；内部控制器为Joint阻抗。它不执行数据集复位，也不调用任何开爪/闭爪/夹爪归位函数，不建立夹爪连接。

每执行一次都会从当下位置再升高5cm，不是回到某个固定高度。夹爪保持指令状态不变；是否实际稳定持物仍由当前夹持状态和接触决定。

先退出终端4推理客户端，再退出终端2控制服务，释放FCI。如果此前有接触保护，在Desk恢复错误并确认机器人处于idle/FCI可用。程序不会自动恢复错误、修改碰撞阈值或停止其他控制服务。

## 直接执行

```bash
cd /home/mscape/new_pro/pi0.5
ROBOT_FCI_IP=172.16.0.2 \
FR3_BUILD_DIR=./examples/fr3_realtime_libfranka/build-local \
TIME_TO_GO=8.0 \
./local_deploy/lift_5cm_local.sh
```

结束时会打印实测`delta_xyz_mm`和姿态变化。软件成功退出要求实测XY净变化≤3mm、Z净变化距50mm≤3mm、姿态净变化≤0.01rad；否则返回码2，并要求检查本次结果。该容差是完成核验，不能当作精密插入定位精度。

## 只读和离线检查

只读取真机位姿并打印目标，不运动、不连接夹爪：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/lift_5cm_local.sh --preview
```

完全离线参数检查，不连接机械臂或夹爪：

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/lift_5cm_local.sh --check-config
```

允许TIME_TO_GO为3～60秒，默认8秒。首次控制回调从O_T_EE_c取连续起点，参考起终点速度/加速度/jerk为零；默认峰值速度约13.7mm/s。基坐标系Z方向不随工具朝向变化。

16:39真机检查曾因初版把可选elbow_c当必填而退出，未进入运动。现已改为SDK支持的pose-only命令，不显式指定肘部；SDK处理冗余关节，末端X/Y、姿态和5cm位移目标仍完整指定。没有从未知值猜测肘部方向，也不再因该可选字段为0而拒绝抬升。

机器人必须静止，当前测量与命令位姿差不能超过2mm/0.01rad。正常结束在完整目标处MotionFinished；Ctrl+C通过libfranka取消运动路径退出，不把移动中的中间位姿直接声明为静止终点。发生保护/通信异常时保留异常日志。

## 日志与验证

使用既有统一日志目录，角色terminal1_lift_5cm。终端日志保存实际命令、起点/目标、完成检查；lift.csv以约100Hz保存测量位姿、命令位姿、q、估计外力与控制成功率，文件写入在控制结束后进行。控制异常另外保存native日志。

2026-11-13已重新编译，完整16项CTest通过（轨迹、离线CLI和可选肘部回归三项）；实际包装脚本--check-config通过，robot_connection_created=false、gripper_connected=false、gripper_commands=false、explicit_elbow=false。开发与修复过程没有启动真机运动，也没有运行只读真机预览；用户自行运行的16:39日志停在运动前检查。

[轨迹头](../examples/fr3_realtime_libfranka/src/relative_lift_trajectory.hpp)、[执行程序](../examples/fr3_realtime_libfranka/src/lift_5cm.cpp)、[测试和配置检查日志](../tmp/analysis/20261113_lift_5cm)。
