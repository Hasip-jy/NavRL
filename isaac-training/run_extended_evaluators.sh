#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/linux/Documents/NavRL
TRAIN="$ROOT/isaac-training"
RUN="$TRAIN/runs/navrl_dynamic_stop_ablation_20261209_retry1"
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source "$ISAAC/setup_conda_env.sh"
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$ROOT/quick-demos"
mkdir -p "$RUN/extended"
policies=(--policy "author=$ROOT/quick-demos/ckpts/navrl_checkpoint.pt"
          --policy "initial=$TRAIN/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt"
          --policy "original_final=$TRAIN/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_final.pt"
          --policy "control=$RUN/control/checkpoint_final.pt"
          --policy "dynstop=$RUN/dynstop/checkpoint_final.pt")
for entry in "${policies[@]}"; do
  [[ "$entry" == --policy ]] && continue
  label="${entry%%=*}"
  checkpoint="${entry#*=}"
  "$PYTHON" policy_probe.py --checkpoint "$checkpoint" --label "$label" \
    > "$RUN/extended/probe_$label.log" 2>&1
done
"$PYTHON" policy_rollout_compare.py "${policies[@]}" --mode quickdemo --seeds 20 --frames 300 --device cpu \
  > "$RUN/extended/single_rollout.log" 2>&1
"$PYTHON" policy_multi_rollout_compare.py "${policies[@]}" --seeds 5 --frames 300 --device cpu --show-failures \
  > "$RUN/extended/multi_rollout.log" 2>&1
echo COMPLETED > "$RUN/extended/status"
