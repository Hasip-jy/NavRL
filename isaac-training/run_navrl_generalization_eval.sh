#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/linux/Documents/NavRL/isaac-training
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
CHECKPOINT="$ROOT/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt"
RUN_NAME=isaac_structured_generalization_n50_seed20261209
RUN_DIR="$ROOT/runs/$RUN_NAME"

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
  for scene in corridor wall; do
    echo "[$(date --iso-8601=seconds)] START scene=$scene" | tee -a "$RUN_DIR/logs/progress.log"
    set +e
    "$PYTHON" training/scripts/eval_generalization.py \
      --checkpoint "$CHECKPOINT" \
      --scene "$scene" \
      --episodes 50 \
      --parallel-envs 5 \
      --seed 20261209 \
      --output-dir "$RUN_DIR/results" \
      > "$RUN_DIR/logs/${scene}.log" 2>&1
    current_exit=$?
    set -e
    echo "[$(date --iso-8601=seconds)] END scene=$scene exit=$current_exit" | tee -a "$RUN_DIR/logs/progress.log"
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

if pgrep -af '[p]ython.*training/scripts/eval_generalization.py' >/dev/null; then
  echo "A structured-scene evaluation is already running" >&2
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
echo "Started structured-scene evaluation: $RUN_DIR"
echo "Launcher PID: $launcher_pid"
