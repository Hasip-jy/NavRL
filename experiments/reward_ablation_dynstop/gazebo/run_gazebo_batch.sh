#!/usr/bin/env bash
# Gazebo sim-to-sim batch: mixed scene (10x10 static grid + 3 dynamic), initial vs author, seeds 0..19
# usage: nohup bash run_gazebo_batch.sh <outdir> &
# 4 workers, each owning a fixed slot (= its own Gazebo master port + ROS domain), so episodes never collide.
OUT="${1:?outdir}"
ROOT=/home/linux/Documents/NavRL
HERE="$ROOT/experiments/reward_ablation_dynstop/gazebo"
TR=$ROOT/isaac-training
INITIAL=$TR/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt
AUTHOR=$ROOT/ros2/navigation_runner/scripts/ckpts/navrl_checkpoint.pt
SEEDS="${SEEDS:-$(seq 0 19)}"
WORKERS=4
mkdir -p "$OUT"
echo RUNNING > "$OUT/status"; date --iso-8601=seconds > "$OUT/started_at"
sha256sum "$INITIAL" "$AUTHOR" > "$OUT/checkpoints.sha256"

tasks=()
for seed in $SEEDS; do
  tasks+=("initial $INITIAL $seed")
  tasks+=("author $AUTHOR $seed")
done

worker() {
  local w=$1 i
  for ((i = w; i < ${#tasks[@]}; i += WORKERS)); do
    read -r label ckpt seed <<< "${tasks[$i]}"
    bash "$HERE/run_gazebo_episode.sh" "$label" "$ckpt" "$seed" "$OUT" "$w" >> "$OUT/batch.log" 2>&1
  done
}
for ((w = 0; w < WORKERS; w++)); do worker $w & done
wait
echo COMPLETED > "$OUT/status"; date --iso-8601=seconds > "$OUT/finished_at"
