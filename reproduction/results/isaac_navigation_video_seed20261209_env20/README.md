# Isaac Sim successful navigation video

This directory contains a complete, deterministic NavRL navigation episode
recorded in Isaac Sim 2023.1.0-hotfix.1. The selected drone reaches the goal;
the final measured goal distance is 0.4903 m.

## Files

- `isaac_navrl_120obs_success.mp4`: presentation-ready H.264 video.
- `isaac_navrl_120obs_success.json`: machine-readable provenance, outcome,
  checkpoint hash, video hash, and timing metadata.
- `frame_start.png`, `frame_middle.png`, `frame_success.png`: verified frames
  for slides and quick inspection.
- `record.log`: complete Isaac Sim recording log, including `VIDEO_RESULT`.

## Evaluation setting

| Field | Value |
| --- | --- |
| Policy | curriculum stage-120 best-evaluation checkpoint |
| Action selection | deterministic policy mean |
| Dynamic obstacles | 120 |
| Static obstacles | 350 |
| Scene seed | 20261209 |
| Parallel environments | 50 |
| Recorded environment index | 20 |
| Result | SUCCESS |
| Steps / simulated time | 554 / 8.864 s |
| Final goal distance | 0.4903 m |
| Video | H.264, 1280x720, 31.25 fps, 11.39 s |

The scene RNG is initialized before environment construction. The video is
longer than the simulated episode because it includes short intro and success
holds. Other drones visible in the frame belong to the concurrently simulated
evaluation environments; the chase camera and displayed distance follow only
environment 20.

## Integrity

```text
c2c2808e4fd2dc996d218203ef68129180967827fbfa8314923bdcc21a940983  isaac_navrl_120obs_success.mp4
f66490fd5ffe3db675321c439357e603fc6da7b0a3ae36b3376d637e0f081d68  checkpoint_best_eval_stage120.pt
```

Reproduce the recording from the repository root after loading the Isaac Sim
environment:

```bash
cd isaac-training
python training/scripts/record_navigation_video.py \
  --checkpoint runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt \
  --output runs/isaac_navigation_video_seed20261209_env20/isaac_navrl_120obs_success.mp4 \
  --seed 20261209 --num-envs 50 --target-env-index 20 \
  --obstacles 120 --max-steps 2200 --render-interval 2 \
  --width 1280 --height 720
```
