# Gazebo sim-to-sim：混合场景

| 模型 | 回合 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率 95% Wilson | 到达平均用时(s) | 平均路径(m) |
|---|---|---|---|---|---|---|---|---|
| author | 20 | 19 | 0 | 1 | 0 | 76.4–99.1% | 25.0 | 18.7 |
| initial | 20 | 16 | 0 | 1 | 3 | 58.4–91.9% | 23.1 | 19.7 |

## 与离线评估（同种子）的逐回合一致性

| 模型 | 同种子回合 | 状态一致 | Gazebo 到达/离线到达 | 仅 Gazebo 成功 | 仅离线成功 |
|---|---|---|---|---|---|
| author | 20 | 3 | 19/2 | 17 | 0 |
| initial | 20 | 18 | 16/16 | 1 | 1 |

initial 相对 author（同种子配对）：新增成功 0，损失成功 3，精确 McNemar p=0.25。

## 逐回合

| seed | initial | author |
|---|---|---|
| 0 | reached (19s) | reached (19s) |
| 1 | reached (21s) | reached (21s) |
| 2 | timeout (60s) | dynamic_collision (14s) |
| 3 | reached (28s) | reached (31s) |
| 4 | reached (19s) | reached (18s) |
| 5 | reached (17s) | reached (23s) |
| 6 | reached (17s) | reached (21s) |
| 7 | dynamic_collision (11s) | reached (33s) |
| 8 | reached (27s) | reached (27s) |
| 9 | reached (14s) | reached (17s) |
| 10 | reached (22s) | reached (26s) |
| 11 | reached (22s) | reached (22s) |
| 12 | reached (24s) | reached (24s) |
| 13 | timeout (60s) | reached (31s) |
| 14 | reached (19s) | reached (29s) |
| 15 | reached (18s) | reached (19s) |
| 16 | timeout (60s) | reached (27s) |
| 17 | reached (19s) | reached (22s) |
| 18 | reached (57s) | reached (35s) |
| 19 | reached (28s) | reached (30s) |