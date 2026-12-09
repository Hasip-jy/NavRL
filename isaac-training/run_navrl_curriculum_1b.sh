#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/linux/Documents/NavRL/isaac-training
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1

if [[ "${1:-}" == "--worker" ]]; then
  RUN_NAME="$2"
  RESUME_STATE="${3:-}"
  MAX_FRAME_NUM="${4:-1000000000}"
  RUN_DIR="$ROOT/runs/$RUN_NAME"

  export ISAACSIM_PATH="$ISAAC"
  export CARB_APP_PATH="$ISAAC/kit"
  # Isaac Sim 2023.1 appends to these variables without guarding unset values.
  # Initialize them so this launcher remains compatible with `set -u`.
  export PYTHONPATH="${PYTHONPATH:-}"
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  # shellcheck disable=SC1091
  source "$ISAAC/setup_conda_env.sh"
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
  export WANDB_DIR="$RUN_DIR/wandb"

  cd "$ROOT"
  STATUS_FILE="$RUN_DIR/status"
  echo "RUNNING" > "$STATUS_FILE"
  date --iso-8601=seconds > "$RUN_DIR/started_at"

  args=(
    training/scripts/train_curriculum.py
    headless=True
    seed=0
    env.num_envs=1024
    env.num_obstacles=350
    env_dyn.num_obstacles=120
    "max_frame_num=$MAX_FRAME_NUM"
    eval_interval=1000
    save_interval=500
    trainer_state_interval=500
    'curriculum.levels=[40,60,80,100,120]'
    curriculum.success_threshold=0.80
    curriculum.min_stage_frames=20000000
    'curriculum.max_stage_frames=[300000000,250000000,200000000,150000000]'
    curriculum.force_transition=False
    wandb.mode=offline
    "wandb.name=$RUN_NAME"
    "ckpt_dir=$RUN_DIR/ckpts"
    "metrics_log=$RUN_DIR/logs/metrics.jsonl"
  )
  if [[ -n "$RESUME_STATE" ]]; then
    args+=("resume_state=$RESUME_STATE")
  fi

  "$PYTHON" "${args[@]}" > "$RUN_DIR/logs/train.log" 2>&1 &
  child_pid=$!
  echo "$child_pid" > "$RUN_DIR/train.pid"
  trap 'kill -INT "$child_pid" 2>/dev/null || true' INT TERM

  set +e
  wait "$child_pid"
  exit_code=$?
  set -e
  date --iso-8601=seconds > "$RUN_DIR/finished_at"
  echo "$exit_code" > "$RUN_DIR/exit_code"
  if [[ "$exit_code" -eq 0 ]]; then
    echo "COMPLETED" > "$STATUS_FILE"
  elif [[ "$exit_code" -eq 130 ]]; then
    echo "INTERRUPTED" > "$STATUS_FILE"
  else
    echo "FAILED" > "$STATUS_FILE"
  fi
  exit "$exit_code"
fi

RUN_NAME="${1:-navrl_curriculum_1b_seed0}"
RESUME_STATE="${2:-}"
MAX_FRAME_NUM="${3:-1000000000}"
RUN_DIR="$ROOT/runs/$RUN_NAME"

if ! [[ "$MAX_FRAME_NUM" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_FRAME_NUM must be a positive integer: $MAX_FRAME_NUM" >&2
  exit 1
fi

if pgrep -af 'python.*training/scripts/train_curriculum.py' >/dev/null; then
  echo "A curriculum training process is already running:" >&2
  pgrep -af 'python.*training/scripts/train_curriculum.py' >&2
  exit 1
fi

if [[ -e "$RUN_DIR/status" ]]; then
  echo "Run directory already exists: $RUN_DIR" >&2
  echo "Choose a new run name, or explicitly resume with its trainer state." >&2
  exit 1
fi

mkdir -p "$RUN_DIR/ckpts" "$RUN_DIR/logs" "$RUN_DIR/wandb"
nohup "$0" --worker "$RUN_NAME" "$RESUME_STATE" "$MAX_FRAME_NUM" \
  > "$RUN_DIR/logs/launcher.log" 2>&1 < /dev/null &
launcher_pid=$!
echo "$launcher_pid" > "$RUN_DIR/launcher.pid"

echo "Started curriculum training: $RUN_NAME"
echo "Launcher PID: $launcher_pid"
echo "Cumulative target frames: $MAX_FRAME_NUM"
echo "Training log: $RUN_DIR/logs/train.log"
echo "Status: $RUN_DIR/status"
