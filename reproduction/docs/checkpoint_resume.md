# Checkpoint and Resume

Policy-only checkpoints (`checkpoint_*.pt`) are suitable for evaluation and
deployment. Full trainer checkpoints (`trainer_state_*.pt`) additionally store:

- feature extractor, actor, and critic optimizer state;
- global step and cumulative frames;
- curriculum stage and stage start frame;
- curriculum levels and fallback frame caps;
- best training/evaluation success per level;
- Python, NumPy, PyTorch, and CUDA RNG states.

To continue a completed 1B-frame run to a cumulative target of 1.3B frames:

```bash
cd /home/linux/Documents/NavRL/isaac-training
./run_navrl_curriculum_1b.sh \
  navrl_curriculum_nonlinear_cont_1p3b \
  /path/to/trainer_state_final.pt \
  1300000000
```

The final number is the cumulative target, not the number of additional frames.
Use a new run name so existing evidence is never overwritten.

