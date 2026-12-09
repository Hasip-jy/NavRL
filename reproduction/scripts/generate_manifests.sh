#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/linux/Documents/NavRL
RUNS="$ROOT/isaac-training/runs"
ASSETS=/home/linux/NavRL_release_assets_20261123
OUT="$ROOT/reproduction/manifests"
mkdir -p "$OUT"

printf 'run_id\tpath\tbytes\tfiles\tdescription\n' > "$OUT/RUN_MANIFEST.tsv"
record_run() {
  local run_id="$1"
  local description="$2"
  local path="$RUNS/$run_id"
  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$run_id" \
    "isaac-training/runs/$run_id" \
    "$(du -sb "$path" | cut -f1)" \
    "$(find "$path" -type f | wc -l)" \
    "$description" \
    >> "$OUT/RUN_MANIFEST.tsv"
}

record_run navrl_official_fixed120_500m_seed0 'Fixed 120-obstacle 500M-frame baseline'
record_run navrl_curriculum_1b_seed0_retry1 'First strict curriculum; remained at 40 obstacles'
record_run navrl_curriculum_nonlinear_1b_seed0 'Corrected non-linear 40-to-120 curriculum'

printf 'name\tpath\tstage\tsuccess_type\tsuccess\tbytes\tsha256\tpurpose\n' \
  > "$OUT/MODEL_MANIFEST.tsv"
record_model() {
  local name="$1"
  local path="$2"
  local stage="$3"
  local success_type="$4"
  local success="$5"
  local purpose="$6"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$name" "$path" "$stage" "$success_type" "$success" \
    "$(stat -c %s "$ROOT/$path")" \
    "$(sha256sum "$ROOT/$path" | cut -d' ' -f1)" \
    "$purpose" \
    >> "$OUT/MODEL_MANIFEST.tsv"
}

record_model official_pretrained \
  ros1/navigation_runner/scripts/ckpts/navrl_checkpoint.pt \
  official unknown unknown 'Official Gazebo deployment positive control'
record_model fixed120_checkpoint10000 \
  isaac-training/runs/navrl_official_fixed120_500m_seed0/wandb/wandb/offline-run-20261122_011936-4m374ocb/files/checkpoint_10000.pt \
  120 eval 0.3164 'Best recorded fixed-120 evaluation checkpoint'

for stage in 40 60 80 100 120; do
  case "$stage" in
    40) train=0.7568; eval=0.5840 ;;
    60) train=0.7295; eval=0.6338 ;;
    80) train=0.7073; eval=0.5869 ;;
    100) train=0.6748; eval=0.5254 ;;
    120) train=0.7314; eval=0.3672 ;;
  esac
  record_model "curriculum_stage${stage}_best_train" \
    "isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_train_stage${stage}.pt" \
    "$stage" train "$train" 'Best training-success policy for this stage'
  record_model "curriculum_stage${stage}_best_eval" \
    "isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage${stage}.pt" \
    "$stage" eval "$eval" 'Best deterministic evaluation policy for this stage'
done

record_model curriculum_final_policy \
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_final.pt \
  120 final unknown 'Final policy at 1B cumulative frames'
record_model curriculum_final_trainer_state \
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/trainer_state_final.pt \
  120 full_state unknown 'Policy, three optimizers, curriculum, and RNG state'

cp "$ASSETS/CHECKSUMS.sha256" "$OUT/RELEASE_CHECKSUMS.sha256"
cp "$ASSETS/RELEASE_ASSETS.tsv" "$OUT/RELEASE_ASSETS.tsv"

echo "Manifests written to $OUT"
