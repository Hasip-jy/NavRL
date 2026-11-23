# Isaac Sim to Gazebo Validation Plan

The official UAV deployment targets Ubuntu 20.04, ROS1 Noetic, and Gazebo.
The training server used for this archive runs Ubuntu 22.04 and does not contain
ROS/Gazebo, so validation should use an isolated Ubuntu 20.04 environment.

## Models

1. Official pretrained model (positive deployment control).
2. Fixed 120-obstacle baseline.
3. Curriculum best-evaluation stage-100 model.
4. Curriculum best-evaluation stage-120 model.
5. Same curriculum model with and without the velocity-obstacle safety shield.

## Protocol

- Static, dynamic, and hybrid 20 m × 40 m environments.
- 20 paired trials per method and environment.
- Identical seeds, starts, goals, and obstacle trajectories.
- Success: reach within 0.5 m without collision before timeout.
- Report collision count, success, timeout, time to goal, path length, minimum
  clearance, inference time, and safety-shield intervention rate.
- Publish raw CSV, trajectories, rosbag files, videos, mean/std, and 95% CI.

