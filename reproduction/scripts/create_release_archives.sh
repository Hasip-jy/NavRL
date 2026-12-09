#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/linux/Documents/NavRL
RUNS="$ROOT/isaac-training/runs"
OUT=/home/linux/NavRL_release_assets_20261123

mkdir -p "$OUT"

archive_run() {
  local run_name="$1"
  local output_name="$2"
  if [[ ! -d "$RUNS/$run_name" ]]; then
    echo "Missing run: $RUNS/$run_name" >&2
    return 1
  fi
  tar --zstd -cf "$OUT/$output_name.tar.zst" -C "$RUNS" "$run_name"
}

archive_run navrl_official_fixed120_500m_seed0 navrl_official_fixed120_500m_seed0
archive_run navrl_curriculum_1b_seed0_retry1 navrl_curriculum_strict_1b_seed0
archive_run navrl_curriculum_nonlinear_1b_seed0 navrl_curriculum_nonlinear_1b_seed0

smoke_runs=(
  curriculum_nonlinear_resume_smoke_20261123
  curriculum_nonlinear_smoke_20261123
  curriculum_resume_smoke_20261122
  curriculum_resume_smoke_retry_20261122
  curriculum_smoke_forced_20261122
  curriculum_success_smoke_20261123
  curriculum_timeout_smoke_20261123
  curriculum_v2_resume_smoke_20261123
  navrl_curriculum_1b_seed0
)

existing_smoke_runs=()
for run_name in "${smoke_runs[@]}"; do
  [[ -d "$RUNS/$run_name" ]] && existing_smoke_runs+=("$run_name")
done
tar --zstd -cf "$OUT/navrl_smoke_and_debug_runs.tar.zst" \
  -C "$RUNS" "${existing_smoke_runs[@]}"

model_paths=(
  ros1/navigation_runner/scripts/ckpts/navrl_checkpoint.pt
  isaac-training/runs/navrl_official_fixed120_500m_seed0/wandb/wandb/offline-run-20261122_011936-4m374ocb/files/checkpoint_10000.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage40.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_train_stage40.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage60.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_train_stage60.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage80.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_train_stage80.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage100.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_train_stage100.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_train_stage120.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_final.pt
  isaac-training/runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/trainer_state_final.pt
)
tar --zstd -cf "$OUT/navrl_deployment_models.tar.zst" \
  -C "$ROOT" "${model_paths[@]}"

(
  cd "$OUT"
  sha256sum *.tar.zst > CHECKSUMS.sha256
  find . -maxdepth 1 -type f ! -name RELEASE_ASSETS.tsv \
    -printf '%f\t%s\n' | sort > RELEASE_ASSETS.tsv
)

echo "Release assets created in $OUT"
