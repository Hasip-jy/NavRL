# Training Run Summary

## Fixed 120-obstacle baseline

- Run: `navrl_official_fixed120_500m_seed0`
- Frames: 500,006,912
- Parallel environments: 1024
- Static obstacles: 350
- Dynamic obstacles: 120
- Runtime: approximately 6 h 18 min
- Best recorded evaluation success: 31.64% at checkpoint 10000

## First curriculum run

- Run: `navrl_curriculum_1b_seed0_retry1`
- Frames: 1,000,013,824
- Levels: 40→60→80→100→120
- Outcome: remained at 40 obstacles
- Cause: a 10-window average and three consecutive passes made the 80% gate
  stricter than the paper's stated rule
- Best recorded evaluation success: 75.78%

This run used an earlier latched success statistic. Its values are retained as
engineering evidence but should not be directly compared with the corrected
official-statistic run.

## Corrected non-linear curriculum run

- Run: `navrl_curriculum_nonlinear_1b_seed0`
- Frames: 1,000,013,824
- Runtime: approximately 12 h 44 min
- Levels: 40→60→80→100→120
- Minimum per stage: 20M frames
- Success gate: one complete success statistic ≥ 80%
- Fallback caps: 300M, 250M, 200M, 150M frames
- All four transitions were triggered by the frame caps

| Stage | Peak training success | Peak evaluation success |
|---:|---:|---:|
| 40 | 75.68% | 58.40% |
| 60 | 72.95% | 63.38% |
| 80 | 70.73% | 58.69% |
| 100 | 67.48% | 52.54% |
| 120 | 73.14% | 36.72% |

Raw logs and checkpoints are authoritative. This document is only a summary.

