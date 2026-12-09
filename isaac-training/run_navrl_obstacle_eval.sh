#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/linux/Documents/NavRL/isaac-training
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
CHECKPOINT="$ROOT/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt"
RUN_NAME=isaac_obstacle_sweep_stage120_best_n50_seed20261208
RUN_DIR="$ROOT/runs/$RUN_NAME"
SEED=20261208
EPISODES=50

if [[ "${1:-}" == "--worker" ]]; then
  mkdir -p "$RUN_DIR/logs" "$RUN_DIR/results"
  echo RUNNING > "$RUN_DIR/status"
  date --iso-8601=seconds > "$RUN_DIR/started_at"

  export ISAACSIM_PATH="$ISAAC"
  export CARB_APP_PATH="$ISAAC/kit"
  export PYTHONPATH="${PYTHONPATH:-}"
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
  # shellcheck disable=SC1091
  source "$ISAAC/setup_conda_env.sh"
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
  cd "$ROOT"

  exit_code=0
  for obstacles in 60 80 100 120; do
    echo "[$(date --iso-8601=seconds)] START obstacles=$obstacles" | tee -a "$RUN_DIR/logs/progress.log"
    set +e
    "$PYTHON" training/scripts/eval_success_rate.py \
      --checkpoint "$CHECKPOINT" \
      --obstacles "$obstacles" \
      --episodes "$EPISODES" \
      --seed "$SEED" \
      --output-dir "$RUN_DIR/results" \
      > "$RUN_DIR/logs/obstacles_${obstacles}.log" 2>&1
    current_exit=$?
    set -e
    echo "[$(date --iso-8601=seconds)] END obstacles=$obstacles exit=$current_exit" | tee -a "$RUN_DIR/logs/progress.log"
    if [[ "$current_exit" -ne 0 ]]; then
      exit_code="$current_exit"
      break
    fi
  done

  date --iso-8601=seconds > "$RUN_DIR/finished_at"
  echo "$exit_code" > "$RUN_DIR/exit_code"
  if [[ "$exit_code" -eq 0 ]]; then
    echo COMPLETED > "$RUN_DIR/status"
  else
    echo FAILED > "$RUN_DIR/status"
  fi
  exit "$exit_code"
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing checkpoint: $CHECKPOINT" >&2
  exit 1
fi
if pgrep -af '[p]ython.*training/scripts/eval_success_rate.py' >/dev/null; then
  echo "An obstacle evaluation is already running:" >&2
  pgrep -af '[p]ython.*training/scripts/eval_success_rate.py' >&2
  exit 1
fi
if [[ -e "$RUN_DIR/status" ]]; then
  echo "Run directory already exists: $RUN_DIR" >&2
  exit 1
fi

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/results"
nohup "$0" --worker > "$RUN_DIR/logs/launcher.log" 2>&1 < /dev/null &
launcher_pid=$!
echo "$launcher_pid" > "$RUN_DIR/launcher.pid"

echo "Started Isaac obstacle sweep"
echo "Run directory: $RUN_DIR"
echo "Launcher PID: $launcher_pid"
echo "Checkpoint: $CHECKPOINT"
echo "Protocol: obstacles=60,80,100,120; episodes=50; seed=$SEED; deterministic mean policy"
