# Isaac Sim isolated single-drone navigation video

This directory contains a complete NavRL navigation episode recorded in a
genuine single-environment Isaac Sim run. Only one drone is instantiated. The
yellow sphere marks the goal for the viewer and is not part of the policy input
or success calculation.

## Verified result

| Field | Value |
| --- | --- |
| Platform | Isaac Sim 2023.1.0-hotfix.1 |
| Policy | curriculum stage-120 best-evaluation checkpoint |
| Action selection | deterministic policy mean |
| Parallel environments | **1** |
| Drones | **1** |
| Dynamic / static obstacles | 120 / 350 |
| Scene and reset seed | 20261209 |
| Initial goal distance | 16.818 m |
| Result | **SUCCESS** |
| Steps / simulated time | 620 / 9.920 s |
| Final goal distance | 0.478 m |
| Video | H.264, 1280x720, 31.25 fps, 12.45 s |

The RNG is initialized both before scene construction and immediately before
environment reset. The low-frame-rate screening run and the final recording
therefore have identical start and goal positions. They finish one step apart
because GPU physics/render scheduling is not bitwise deterministic.

## Files

- `isaac_navrl_single_env_success.mp4`: presentation-ready complete episode.
- `isaac_navrl_single_env_success.json`: recording provenance and outcome.
- `seed_screen_metadata.json`: pre-recording seed-screen result.
- `frame_start.png`, `frame_middle.png`, `frame_success.png`: inspected frames.
- `record.log`: complete Isaac Sim recording log.

## Integrity

```text
70321877d35e7472fe4a10ec6fc71eecb4e9b89e919f66193cdd5870a59f6f73  isaac_navrl_single_env_success.mp4
f66490fd5ffe3db675321c439357e603fc6da7b0a3ae36b3376d637e0f081d68  checkpoint_best_eval_stage120.pt
```

## Reproduction

After loading the Isaac Sim conda environment:

```bash
cd isaac-training
python training/scripts/record_navigation_video.py \
  --checkpoint runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt \
  --output runs/isaac_single_navigation_video_seed20261209/isaac_navrl_single_env_success.mp4 \
  --seed 20261209 --obstacles 120 --max-steps 2200 \
  --render-interval 2 --width 1280 --height 720
```

The recorder deliberately exposes no parallel-environment option: it always
forces `env.num_envs=1` and rejects any configuration that creates more than
one environment.
