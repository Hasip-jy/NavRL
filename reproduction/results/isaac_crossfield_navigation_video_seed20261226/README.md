# Isaac Sim cross-field single-drone navigation video

This directory contains a complete NavRL episode recorded in a genuine
single-environment Isaac Sim run. The start and goal are on opposite map
boundaries, so the drone must traverse the central obstacle field. The yellow
sphere is a viewer-only goal marker and is not part of the policy input or the
success calculation.

## Verified result

| Field | Value |
| --- | --- |
| Platform | Isaac Sim 2023.1.0-hotfix.1 |
| Policy | curriculum stage-120 best-evaluation checkpoint |
| Action selection | deterministic policy mean |
| Environments / drones | **1 / 1** |
| Dynamic / static obstacles | 120 / 350 |
| Scene and reset seed | 20261226 |
| Start / goal boundaries | `y=-24` / `y=+24` |
| Initial goal distance | 48.223 m |
| Route midpoint | `[-3.583, 0.000]` m |
| Result | **SUCCESS** |
| Steps / simulated time | 1829 / 29.264 s |
| Final goal distance | 0.490 m |
| Video | H.264, 1280x720, 31.25 fps, 31.78 s |

## Non-degenerate scene constraints

The recorder rejects a scene before recording unless all three conditions hold:

1. Start and goal lie on opposite `x` or `y` boundaries.
2. Their Euclidean distance is at least 40 m.
3. The route midpoint is no more than 15 m from the map centre on either axis.

For the retained episode the midpoint offset is only 3.583 m. Start, one-third,
two-thirds, and success frames were visually inspected after decoding the full
video. They show the drone moving through the dense obstacle field rather than
along its exterior.

## Seed screening

Four geometrically valid seeds were evaluated with one environment. The first
three collided and were rejected; the fourth succeeded:

| Seed | Distance | Midpoint offset | Outcome |
| --- | ---: | ---: | --- |
| 20261218 | 52.154 m | 0.021 m | collision |
| 20261221 | 55.500 m | 2.189 m | collision |
| 20261224 | 48.897 m | 1.771 m | collision |
| 20261226 | 48.223 m | 3.583 m | **success** |

The low-frame-rate screening run reached the same goal in 2056 steps. The
high-resolution run reached it in 1829 steps; GPU physics and rendering are not
bitwise deterministic, but the start, goal, obstacle counts, policy, and outcome
match.

## Files

- `isaac_navrl_crossfield_success.mp4`: presentation-ready complete episode.
- `isaac_navrl_crossfield_success.json`: recording provenance and outcome.
- `frame_start.png`, `frame_one_third.png`, `frame_two_thirds.png`,
  `frame_success.png`: inspected frames.
- `seed_screening_summary.csv`: geometry and outcome of each tested seed.
- `screen_seed_*.json` and `screen_seed_*.log`: raw seed-screen evidence.
- `record.log`: complete high-resolution recording log.

## Integrity

```text
706ed0b488e8e6c750459cb9c7e4f9dca58017e766dad248b6f07a4fc26f3ac5  isaac_navrl_crossfield_success.mp4
f66490fd5ffe3db675321c439357e603fc6da7b0a3ae36b3376d637e0f081d68  checkpoint_best_eval_stage120.pt
```

## Reproduction

After loading the Isaac Sim conda environment:

```bash
cd isaac-training
python training/scripts/record_navigation_video.py \
  --checkpoint runs/navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt \
  --output runs/isaac_crossfield_navigation_video_seed20261226/isaac_navrl_crossfield_success.mp4 \
  --seed 20261226 --obstacles 120 --max-steps 2200 \
  --render-interval 2 --width 1280 --height 720
```

The recorder always forces `env.num_envs=1` and enforces the non-degenerate
geometry constraints above.
