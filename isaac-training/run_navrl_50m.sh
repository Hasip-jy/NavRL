#!/usr/bin/env bash
set -eo pipefail

CONDA_ROOT=/home/linux/anaconda3
PYTHON="$CONDA_ROOT/envs/NavRL/bin/python"
TRAINING=/home/linux/Documents/NavRL/isaac-training
export ISAACSIM_PATH=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
export CARB_APP_PATH="$ISAACSIM_PATH/kit"
export PYTHONPATH="${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
source "$ISAACSIM_PATH/setup_conda_env.sh"

if pgrep -af 'python.*train.*\.py' | grep -v grep >/dev/null; then
  echo 'Another Python training process appears to be running:' >&2
  pgrep -af 'python.*train.*\.py' >&2 || true
  exit 1
fi

run_name="${1:-navrl_1024_50m_$(date +%Y%m%d_%H%M%S)}"
run_root="$TRAINING/runs/$run_name"
ckpt_dir="$run_root/ckpts"
log_dir="$run_root/logs"
log_file="$log_dir/train.log"

if [[ -e "$run_root" ]]; then
  echo "Run directory already exists: $run_root" >&2
  echo 'Choose a different run name to avoid overwriting checkpoints.' >&2
  exit 1
fi

mkdir -p "$ckpt_dir" "$log_dir"
printf 'RUNNING\n' > "$run_root/status"
date --iso-8601=seconds > "$run_root/started_at"

echo "Run directory: $run_root"
echo "Training log: $log_file"
echo "Checkpoints: $ckpt_dir"

cd "$TRAINING"
set +e
"$PYTHON" training/scripts/train_clean_noclose_noeval0.py \
  headless=True \
  env.num_envs=1024 \
  env.num_obstacles=350 \
  env_dyn.num_obstacles=80 \
  max_frame_num=50000000 \
  eval_interval=999999 \
  save_interval=500 \
  wandb.mode=disabled \
  +ckpt_dir="$ckpt_dir" \
  > "$log_file" 2>&1 &
train_pid=$!
printf '%s\n' "$train_pid" > "$run_root/train.pid"
trap 'kill -INT "$train_pid" 2>/dev/null || true' INT TERM
wait "$train_pid"
status=$?
trap - INT TERM
set -e

date --iso-8601=seconds > "$run_root/finished_at"
printf '%s\n' "$status" > "$run_root/exit_code"
if [[ "$status" -eq 0 ]]; then
  printf 'COMPLETED\n' > "$run_root/status"
else
  printf 'FAILED\n' > "$run_root/status"
fi

echo "Training finished with exit code: $status"
exit "$status"
