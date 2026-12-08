# Isaac Sim obstacle-density evaluation

- Model: `checkpoint_best_eval_stage120.pt`
- Checkpoint SHA-256: `f66490fd5ffe3db675321c439357e603fc6da7b0a3ae36b3376d637e0f081d68`
- Policy: deterministic mean action
- Trials: 50 first episodes per obstacle density
- Seed base: `20261208`
- Success: enter the 0.5 m goal region before first collision or timeout
- Video recording: disabled

| Dynamic obstacles | Success | Rate | 95% Wilson CI | Collisions | Timeouts |
|---:|---:|---:|---:|---:|---:|
| 60 | 31/50 | 62.0% | 48.2%–74.1% | 17 | 2 |
| 80 | 37/50 | 74.0% | 60.4%–84.1% | 12 | 1 |
| 100 | 36/50 | 72.0% | 58.3%–82.5% | 13 | 1 |
| 120 | 28/50 | 56.0% | 42.3%–68.8% | 19 | 3 |
