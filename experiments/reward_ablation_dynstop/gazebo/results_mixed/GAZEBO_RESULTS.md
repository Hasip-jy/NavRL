# Gazebo sim-to-sim：混合场景

| 模型 | 回合 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率 95% Wilson | 到达平均用时(s) | 平均路径(m) |
|---|---|---|---|---|---|---|---|---|
| author | 20 | 19 | 1 | 0 | 0 | 76.4–99.1% | 23.8 | 18.5 |
| initial | 20 | 17 | 1 | 0 | 2 | 64.0–94.8% | 22.6 | 19.6 |

## 与离线评估（同种子）的逐回合一致性

| 模型 | 同种子回合 | 状态一致 | Gazebo 到达/离线到达 | 仅 Gazebo 成功 | 仅离线成功 |
|---|---|---|---|---|---|
| author | 20 | 3 | 19/2 | 17 | 0 |
| initial | 20 | 19 | 17/16 | 1 | 0 |

initial 相对 author（同种子配对）：新增成功 1，损失成功 3，精确 McNemar p=0.625。

## 逐回合

| seed | initial | author |
|---|---|---|
| 0 | reached (20s) | reached (19s) |
| 1 | reached (21s) | reached (21s) |
| 2 | timeout (60s) | reached (21s) |
| 3 | reached (28s) | reached (29s) |
| 4 | reached (21s) | reached (16s) |
| 5 | reached (17s) | reached (20s) |
| 6 | reached (18s) | reached (20s) |
| 7 | reached (20s) | static_collision (23s) |
| 8 | reached (27s) | reached (27s) |
| 9 | reached (14s) | reached (17s) |
| 10 | reached (22s) | reached (28s) |
| 11 | reached (23s) | reached (21s) |
| 12 | reached (24s) | reached (25s) |
| 13 | static_collision (47s) | reached (31s) |
| 14 | reached (19s) | reached (29s) |
| 15 | reached (18s) | reached (19s) |
| 16 | timeout (60s) | reached (24s) |
| 17 | reached (19s) | reached (22s) |
| 18 | reached (46s) | reached (34s) |
| 19 | reached (28s) | reached (31s) |