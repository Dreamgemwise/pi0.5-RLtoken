#!/usr/bin/env bash
# CPU audit -> two-step smoke -> ordinary reload -> fresh official-base 40k.
set -Eeuo pipefail
POSE_PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$POSE_PIPELINE_ROOT"
PI05_PYTHON="${PI05_PYTHON:-/home/mqz/miniforge3/envs/openpi-dev/bin/python}"
POSE_PIPELINE_CONFIG=pi05_fr3_insert_cartesian_pose_state_droid_vision_full_action_full_language_lora_40k
POSE_PIPELINE_EXPERIMENT="${EXP_NAME:-insert_cartesian_pose_state_pi05_droid_vision_full_action_full_language_lora_40k_v1}"
case "$POSE_PIPELINE_EXPERIMENT" in ''|.|..|*[!a-zA-Z0-9_.-]*) printf 'Invalid EXP_NAME.\n' >&2; exit 2 ;; esac
[[ "$#" == 0 ]] || { printf 'Use named environment overrides.\n' >&2; exit 2; }
POSE_PIPELINE_SMOKE="${POSE_PIPELINE_EXPERIMENT}_smoke"
POSE_PIPELINE_STATE="tmp/server_setup/${POSE_PIPELINE_EXPERIMENT}.pipeline.json"
export PYTHONPATH="$POSE_PIPELINE_ROOT/src:$POSE_PIPELINE_ROOT/packages/openpi-client/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_LEROBOT_HOME="$POSE_PIPELINE_ROOT/datasets"
export OPENPI_DATA_HOME="$POSE_PIPELINE_ROOT/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$POSE_PIPELINE_ROOT/tmp/jax-cache-cartesian-pose-state-droid-h15"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p tmp/server_setup logs/cartesian_pose_state_training
phase() {
  "$PI05_PYTHON" - "$POSE_PIPELINE_STATE" "$1" "$POSE_PIPELINE_EXPERIMENT" "${2:-0}" <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,os,sys
p=Path(sys.argv[1]);v=json.loads(p.read_text()) if p.exists() else {}
old_phase=v.get('phase');now=datetime.now(timezone.utc).isoformat()
v.update(phase=sys.argv[2],experiment=sys.argv[3],updated_at_utc=now,
 gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),batch=8,accumulation=1,optimizer_steps=40000,
 initialization='official pi05_droid',smoke_weights_used_for_formal=False,
 action_space='absolute_cartesian_pose',observation_state='cartesian_pose_plus_gripper',
 dataset_observation_column='observation.state',wire_action_shape=[15,8],state_dim=8,
 model_action_dim=32,joint7_input_offset_rad=0.0,robot_connections=0,camera_connections=0,robot_actions_sent=0)
if v['phase']=='failed': v.update(failed_phase=old_phase,exit_code=int(sys.argv[4]))
v.setdefault('history',[]).append(dict(phase=v['phase'],at_utc=now))
t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
job=p.with_name(f'{sys.argv[3]}.job.json')
if job.exists():
 record=json.loads(job.read_text());record.update(phase=v['phase'],updated_at_utc=now)
 record['status']={'failed':'failed','user_stopped':'stopped','completed':'completed'}.get(v['phase'],'running')
 if v['phase'] in ('completed','failed','user_stopped'): record['finished_at_utc']=now
 if v['phase']=='failed': record.update(failed_phase=old_phase,exit_code=int(sys.argv[4]))
 temp=job.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(job)
PY
}
on_failure() { local code="$?"; trap - ERR; phase failed "$code" || true; exit "$code"; }
trap on_failure ERR
trap 'trap - ERR; phase user_stopped || true; exit 143' TERM
trap 'trap - ERR; phase user_stopped || true; exit 130' INT
phase checking_inputs
for experiment in "$POSE_PIPELINE_EXPERIMENT" "$POSE_PIPELINE_SMOKE"; do
  if [[ -e "checkpoints/$POSE_PIPELINE_CONFIG/$experiment" ]]; then
    printf 'Existing checkpoint directory requires a new EXP_NAME: %s\n' "$experiment" >&2
    false
  fi
done
EXP_NAME="$POSE_PIPELINE_EXPERIMENT" STEPS=40000 SAVE_INTERVAL=1000 RESUME=0 \
  bash local_deploy/train_cartesian_pose_state_droid_server.sh --check-inputs
phase smoke_training
EXP_NAME="$POSE_PIPELINE_SMOKE" STEPS=2 SAVE_INTERVAL=1 LOG_INTERVAL=1 RESUME=0 \
  bash local_deploy/train_cartesian_pose_state_droid_server.sh \
  > "logs/cartesian_pose_state_training/${POSE_PIPELINE_SMOKE}.log" 2>&1
phase smoke_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_cartesian_pose_state_droid_policy_offline.py \
  --checkpoint "checkpoints/$POSE_PIPELINE_CONFIG/$POSE_PIPELINE_SMOKE/1" \
  --report "tmp/server_setup/${POSE_PIPELINE_EXPERIMENT}.smoke_reload.json"
phase formal_training
EXP_NAME="$POSE_PIPELINE_EXPERIMENT" STEPS=40000 SAVE_INTERVAL=1000 RESUME=0 \
  bash local_deploy/train_cartesian_pose_state_droid_server.sh
phase final_checkpoint_reload
"$PI05_PYTHON" local_deploy/check_cartesian_pose_state_droid_policy_offline.py \
  --checkpoint "checkpoints/$POSE_PIPELINE_CONFIG/$POSE_PIPELINE_EXPERIMENT/39999" \
  --report "tmp/server_setup/${POSE_PIPELINE_EXPERIMENT}.final_reload.json"
phase completed
