# Local single-machine deployment

This checkout is configured for running both inference and FR3 deployment on this computer.

For the isolated RLT adapter around the successful DROID Cartesian H15 policy, use
[FR3 RLT部署与接管测试](FR3_RLT部署与接管测试.md).
It uses the dedicated `cartesian_rlt_robot_server` in `build-rlt`, feature port `8014`,
and Xbox ownership handoff. Stage1 token training is complete; a task-specific
correction Actor still requires recorded interventions. Ordinary successful entries remain available.

For the DROID-initialized absolute joint-position H15 40k model, use
[关节角DROID15步40k本机模型](关节角DROID15步40k本机模型.md).
Its dedicated ordinary policy entry is `start_joint_droid40k_policy_local.sh` on port `8012`;
the documented test uses `joint + blend + otg` and an explicit `--no-rtc` client.

For the DROID-initialized Cartesian H15 40k model and complete native Cartesian test commands, use
[笛卡尔DROID15步40k本机模型](笛卡尔DROID15步40k本机模型.md).
The direct client and rebuilt Cartesian server support real H15/H50 packets; H15 requires the new server's capability handshake.

For the current 40k Cartesian model (full vision/action training, language LoRA), use
[笛卡尔40k视觉全量模型本机测试](笛卡尔40k视觉全量模型本机测试.md).
The user-selected model-server command is:

```bash
cd /home/mscape/new_pro/pi0.5
./local_deploy/start_cartesian_vision_full40k_policy_local.sh
```

This entry selects checkpoint `39999` with its matching configuration and defaults to port `8013`.

For the server-20k nominal Cartesian flange model downloaded on 2026-11-15, use
[笛卡尔模型本机测试](笛卡尔模型本机测试.md). Its dedicated port is `8013`;
the client now sends nominal flange poses directly. The dedicated `cartesian_robot_server`
converts flange-to-EE with `F_T_EE` and feeds `CartesianPose` + `CartesianImpedance`, with
continuous Cartesian reference generation. There is no application-side IK or joint target.
RTC and output EMA are disabled.

For the current server-20k joint-position model, use [RTC 后缀直切部署](RTC后缀直切部署.md).
The position launchers now select `rtc_suffix`: original action timestamps, no old/new goal averaging,
no post-generation EMA, and a continuous OTG feeding JointImpedance. The older velocity deployment
instructions below and explicit `blend` comparisons remain separate.

For the current `blend + --no-rtc` joint-position amplitude comparison, see
[无 RTC 运动尺度对照](无RTC运动尺度对照.md). `POSITION_ACTION_SCALE` defaults to `1.0`;
it contracts joint displacement about the observed raw joints and preserves gripper targets.

All local launch scripts now save timestamped console output, process metadata, and structured diagnostics.
Run `./local_deploy/new_log_run.sh` once before starting an experiment; subsequent terminals share that
experiment folder under `logs/`. Restarted programs use separate subfolders. After the programs exit, run
`./local_deploy/collect_logs.sh` to archive the active experiment in `tmp/diagnostics/`.
See [四终端诊断日志](本机复现.md#四终端诊断日志) for the recorded fields and full launch commands.

For recorded dataset playback on the real FR3, see [数据集真机回放](数据集真机回放.md).
`./local_deploy/replay_dataset_local.sh --preview` checks an episode offline;
`--execute --move-to-start` moves to that episode's start and plays it once through an independent
libfranka program. Stop the inference client and robot server before playback.

## Paths

- Repo: `/home/mscape/new_pro/pi0.5` (see [本机复现.md](本机复现.md) for this checkout's environment and validation)
- Local DROID base checkpoint: `models/pi05_droid` -> `/home/mscape/pi_05/openpi/models/pi05_droid`
- Policy server: `127.0.0.1:8011` (override with `POLICY_PORT`)
- Robot state/action host for same-machine deployment: `127.0.0.1`
- Franka FCI IP default: `172.16.0.2`

## 1. Move robot home

```bash
./local_deploy/go_home_local.sh
```

Override the robot IP if needed:

```bash
ROBOT_FCI_IP=172.16.0.2 ./local_deploy/go_home_local.sh
```

## 2. Start robot server

Open a terminal:

```bash
./local_deploy/start_robot_server_local.sh
```

This uses the C++ libfranka bridge and binds the action/state bridge on this machine. The inference client should connect to `127.0.0.1`.

If you do not have a Franka Hand/gripper connected:

```bash
NO_GRIPPER=1 ./local_deploy/start_robot_server_local.sh
```

## 3. Start policy server

Open a second terminal:

```bash
./local_deploy/start_policy_local.sh
```

By default this serves the selected red-block checkpoint at step `39999`, with config
`pi05_fr3_red_block_123eps_vlm_lora_action_full`. The local link is
`models/fr3_red_block_vlm_lora_action_full`. For another trained FR3 checkpoint, use:

```bash
POLICY_CONFIG=pi05_fr3_lora \
POLICY_DIR=checkpoints/pi05_fr3_lora/<run_name>/<step> \
./local_deploy/start_policy_local.sh
```

For the orange LoRA checkpoint trained from `datasets/fr3_pick_up_orange`, use:

```bash
POLICY_CONFIG=pi05_fr3_lora \
POLICY_DIR=checkpoints/pi05_fr3_lora/orange_lora_18eps_v1/2999 \
./local_deploy/start_policy_local.sh
```

## 4. Start inference client

Open a third terminal and set the task prompt and camera nodes:

```bash
PROMPT="Insert the red block into the green block" \
FRONT_CAMERA=/dev/video0 \
WRIST_CAMERA=/dev/video2 \
./local_deploy/start_inference_local.sh
```

Optional overrides:

```bash
FLIP_WRIST=1 REQUEST_HZ=3.0 ./local_deploy/start_inference_local.sh
```

## Safety note

The selected model predicts 16 steps of 7 joint velocities (rad/s) and a gripper target.
Use the existing velocity control path with the matching joint-7 input offset. Camera
transforms default to `none` for both views. Offline inference checks do not establish
real-robot task success.
