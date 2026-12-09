#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/linux/Documents/NavRL
TRAIN="$ROOT/isaac-training"
ISAAC=/home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python
RUN_NAME="${NAVRL_ABLATION_RUN_NAME:-navrl_dynamic_stop_ablation_20261209}"
RUN="$TRAIN/runs/$RUN_NAME"
INITIAL="$TRAIN/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt"
FINAL="$TRAIN/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_final.pt"
AUTHOR="$ROOT/quick-demos/ckpts/navrl_checkpoint.pt"
if [[ "${1:-}" != --worker ]]; then
  [[ ! -e "$RUN" ]] || { echo "Run already exists: $RUN"; exit 1; }
  mkdir -p "$RUN/logs"
  nohup bash "$0" --worker > "$RUN/logs/worker.log" 2>&1 < /dev/null &
  echo "$!" > "$RUN/worker.pid"
  echo "Started $RUN"
  exit 0
fi
echo RUNNING > "$RUN/status"
trap 'echo FAILED > "$RUN/status"' ERR
date --iso-8601=seconds > "$RUN/started_at"
export ISAACSIM_PATH="$ISAAC" CARB_APP_PATH="$ISAAC/kit"
export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source "$ISAAC/setup_conda_env.sh"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export OMP_NUM_THREADS=4
cd "$TRAIN"
"$PYTHON" -m py_compile training/scripts/env_reward_ablation.py training/scripts/train_reward_ablation.py
bash -n "$0"
if [[ -n "${NAVRL_PRE_EVAL:-}" ]]; then
  test -f "$NAVRL_PRE_EVAL/summary.json"
  ln -s "$NAVRL_PRE_EVAL" "$RUN/pre_eval"
else
  "$PYTHON" "$ROOT/quick-demos/eval_ablation_matrix.py" \
    --policy "author=$AUTHOR" --policy "initial=$INITIAL" --policy "original_final=$FINAL" \
    --output-dir "$RUN/pre_eval" --seed-start 0 --seeds 20 \
    > "$RUN/logs/pre_eval.log" 2>&1
fi
echo PRE_EVAL_COMPLETED
train_arm() {
  local label="$1" coefficient="$2" environments="$3" frames="$4"
  "$PYTHON" training/scripts/train_reward_ablation.py \
    headless=True seed=0 "env.num_envs=$environments" env.num_obstacles=350 \
    env_dyn.num_obstacles=120 "max_frame_num=$frames" wandb.mode=disabled \
    "+checkpoint=$INITIAL" "+output_dir=$RUN/$label" \
    "+dynamic_stop_penalty=$coefficient" +dynamic_stop_distance=1.2 +dynamic_stop_speed=0.2 \
    > "$RUN/logs/$label.log" 2>&1 &
  local child="$!"
  echo "$child" > "$RUN/train.pid"
  wait "$child"
  grep -q ABLATION_COMPLETED "$RUN/logs/$label.log"
}
train_arm smoke 1.0 8 512
echo SMOKE_COMPLETED
train_arm control 0.0 1024 5000000
echo CONTROL_COMPLETED
train_arm dynstop 1.0 1024 5000000
echo DYNSTOP_COMPLETED
policies=(--policy "author=$AUTHOR" --policy "initial=$INITIAL"
          --policy "original_final=$FINAL"
          --policy "control=$RUN/control/checkpoint_final.pt"
          --policy "dynstop=$RUN/dynstop/checkpoint_final.pt")
"$PYTHON" "$ROOT/quick-demos/eval_ablation_matrix.py" "${policies[@]}" \
  --output-dir "$RUN/post_eval" --seed-start 0 --seeds 20 \
  > "$RUN/logs/post_eval.log" 2>&1
"$PYTHON" "$ROOT/quick-demos/eval_ablation_matrix.py" "${policies[@]}" \
  --output-dir "$RUN/holdout_eval" --seed-start 100 --seeds 50 \
  > "$RUN/logs/holdout_eval.log" 2>&1
echo COMPLETED > "$RUN/status"
date --iso-8601=seconds > "$RUN/finished_at"
echo EXPERIMENT_COMPLETED
