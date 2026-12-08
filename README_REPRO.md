# NavRL Reproduction Archive

This fork archives a reproducible NavRL training study based on the official
implementation by Zhefan Xu et al. The original policy was trained in Isaac Sim
2023.1.0-hotfix.1 on an RTX 4090. This archive adds robust experiment launchers,
curriculum scheduling, full-state checkpoint recovery, per-stage checkpoints,
and machine-readable metrics.

## Reproduced runs

| Run | Setup | Outcome |
|---|---|---|
| `navrl_official_fixed120_500m_seed0` | 350 static, 120 dynamic, 500M frames | Fixed-difficulty baseline |
| `navrl_curriculum_1b_seed0_retry1` | First curriculum implementation, 1B frames | Remained at 40 obstacles because the initial gate was too strict |
| `navrl_curriculum_nonlinear_1b_seed0` | 40→60→80→100→120, 1B frames | Completed all stages using non-linear frame caps |

The release assets contain the complete raw run directories, including policy
checkpoints, full trainer states, JSONL metrics, logs, W&B offline records, and
evaluation videos. SHA-256 checksums are supplied with every release.

## Key additions

- Single-process curriculum levels: `40, 60, 80, 100, 120`.
- Direct 80% success gate after a 20M-frame minimum.
- Non-linear fallback caps: `300M, 250M, 200M, 150M`.
- Full policy, optimizer, curriculum, and RNG state recovery.
- Per-stage best-training and best-evaluation checkpoints.
- Immediate post-transition recovery checkpoints.
- JSONL logging of stage, success, evaluation, transition reason, and losses.

## Important files

```text
isaac-training/training/scripts/train_curriculum.py
isaac-training/training/scripts/env_curriculum.py
isaac-training/training/cfg/train_curriculum.yaml
isaac-training/run_navrl_curriculum_1b.sh
reproduction/docs/training_runs.md
reproduction/docs/checkpoint_resume.md
reproduction/docs/sim_to_sim_plan.md
```

## Isaac Sim obstacle-density evaluation

The curriculum stage-120 best-evaluation policy was evaluated without video
recording in 60, 80, 100, and 120 dynamic-obstacle scenes. Each condition used
50 first episodes with deterministic mean actions and the same base seed. The
complete 200-episode CSV, per-condition JSON summaries, Wilson confidence
intervals, and presentation-ready plots are stored in:

```text
reproduction/results/isaac_obstacle_sweep_stage120_best_n50_seed20261208/
```

The evaluation and summarization entry points are:

```text
isaac-training/training/scripts/eval_success_rate.py
isaac-training/training/scripts/summarize_obstacle_eval.py
isaac-training/run_navrl_obstacle_eval.sh
```

## Isaac Sim structured-scene generalization

The same curriculum stage-120 policy was evaluated without retraining in two
unseen, evaluation-only static layouts: five parallel corridors and five lanes
with three staggered wall gates. Each scene used 50 trials, deterministic mean
actions, randomized start/goal offsets, and no dynamic obstacles so that the
test isolates generalization to static scene structure.

The raw 100-episode CSV, per-scene summaries, actual Isaac Sim screenshots,
confidence intervals, and presentation figure are stored in:

```text
reproduction/results/isaac_structured_generalization_n50_seed20261209/
```

The environment, evaluator, and launcher are:

```text
isaac-training/training/scripts/env_generalization.py
isaac-training/training/scripts/eval_generalization.py
isaac-training/training/scripts/summarize_generalization_eval.py
isaac-training/run_navrl_generalization_eval.sh
```

## Isaac Sim cross-field single-drone video

A complete successful episode was recorded with exactly one environment and
one drone. Unlike a same-side boundary case, this evaluation places the start
at `y=-24` and the goal at `y=+24`; the 48.223 m route crosses the dense central
obstacle field. The drone reaches the 0.5 m goal region after 1829 steps
(29.264 simulated seconds).

The 1280x720 H.264 video, outcome metadata, four inspected frames, full log,
and the successful and rejected seed-screen evidence are stored in:

```text
reproduction/results/isaac_crossfield_navigation_video_seed20261226/
```

The recorder and geometry-only seed enumerator are:

```text
isaac-training/training/scripts/record_navigation_video.py
isaac-training/training/scripts/find_video_seed.py
```

## Release artifacts

Download the assets attached to the `navrl-repro-2026-11-23` release and verify:

```bash
sha256sum -c CHECKSUMS.sha256
```

Extract an individual run with:

```bash
tar --zstd -xf <run-archive>.tar.zst
```

## Security note

PyTorch checkpoints and Python pickle files must only be loaded from trusted
sources. They are preserved for reproducibility but should not be treated as
safe interchange formats.

