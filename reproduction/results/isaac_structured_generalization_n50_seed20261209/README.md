# Isaac Sim structured-scene generalization

- Model: `checkpoint_best_eval_stage120.pt`
- Checkpoint SHA-256: `f66490fd5ffe3db675321c439357e603fc6da7b0a3ae36b3376d637e0f081d68`
- Unseen evaluation-only static geometry; no dynamic obstacles
- 50 trials per scene, deterministic mean policy
- Success: enter the 0.5 m goal region before first collision or timeout
- Actual Isaac Sim scene screenshots are included

| Scene | Success | Rate | 95% Wilson CI | Collisions | Timeouts |
|---|---:|---:|---:|---:|---:|
| Corridor | 30/50 | 60.0% | 46.2%–72.4% | 11 | 9 |
| Staggered wall | 26/50 | 52.0% | 38.5%–65.2% | 21 | 3 |
