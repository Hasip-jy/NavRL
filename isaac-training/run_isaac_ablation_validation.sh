#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/linux/Documents/NavRL
TRAIN="$ROOT/isaac-training"
RUN="$TRAIN/runs/${NAVRL_ABLATION_RUN_NAME:-navrl_dynamic_stop_ablation_20261209_retry1}"
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
mkdir -p "$RUN/isaac_validation"
export ISAACSIM_PATH="$ISAAC" CARB_APP_PATH="$ISAAC/kit"
export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source "$ISAAC/setup_conda_env.sh"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
cd "$TRAIN"
for label in initial control dynstop; do
  if [[ "$label" == initial ]]; then
    checkpoint="$TRAIN/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt"
  else
    checkpoint="$RUN/$label/checkpoint_final.pt"
  fi
  test -f "$checkpoint"
  "$PYTHON" training/scripts/eval_success_rate.py \
    --checkpoint "$checkpoint" --obstacles 120 --episodes 50 --seed 20261209 \
    --output-dir "$RUN/isaac_validation/$label" \
    > "$RUN/logs/isaac_${label}.log" 2>&1
  echo "ISAAC_VALIDATED $label"
done
echo COMPLETED > "$RUN/isaac_validation/status"
