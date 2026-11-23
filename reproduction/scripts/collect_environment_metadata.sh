#!/usr/bin/env bash
set -Eeuo pipefail

OUT=/home/linux/NavRL_release_assets_20261123/environment_metadata
ROOT=/home/linux/Documents/NavRL
PYTHON=/home/linux/anaconda3/envs/NavRL/bin/python

mkdir -p "$OUT"
lsb_release -a > "$OUT/os_release.txt" 2>&1 || cp /etc/os-release "$OUT/os_release.txt"
uname -a > "$OUT/uname.txt"
lscpu > "$OUT/cpu_info.txt"
free -h > "$OUT/memory_info.txt"
df -h > "$OUT/disk_info.txt"
nvidia-smi > "$OUT/nvidia_smi.txt"
"$PYTHON" --version > "$OUT/python_version.txt" 2>&1
/home/linux/anaconda3/bin/conda info > "$OUT/conda_info.txt"
/home/linux/anaconda3/bin/conda env export -n NavRL --no-builds > "$OUT/conda_env_NavRL.yaml"
/home/linux/anaconda3/bin/conda list -n NavRL --explicit > "$OUT/conda_env_NavRL_explicit.txt"
"$PYTHON" -m pip freeze > "$OUT/pip_freeze_NavRL.txt"

git -C "$ROOT" rev-parse HEAD > "$OUT/upstream_commit.txt"
git -C "$ROOT" status --short > "$OUT/git_status.txt"
git -C "$ROOT" diff > "$OUT/git_diff.patch"
git -C "$ROOT" remote -v > "$OUT/git_remotes.txt"

printf '%s\n' \
  'Repository: /home/linux/Documents/NavRL' \
  'Conda environment: /home/linux/anaconda3/envs/NavRL' \
  'Isaac Sim: /home/linux/.local/share/ov/pkg/home/chenyinuo/isaac-sim/isaac-sim-2023.1.0-hotfix.1' \
  'Runs: /home/linux/Documents/NavRL/isaac-training/runs' \
  > "$OUT/important_paths.txt"

tar --zstd -cf /home/linux/NavRL_release_assets_20261123/navrl_environment_metadata.tar.zst \
  -C /home/linux/NavRL_release_assets_20261123 environment_metadata

echo "Environment metadata created in $OUT"
