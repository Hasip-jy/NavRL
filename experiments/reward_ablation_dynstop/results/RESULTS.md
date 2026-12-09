# NavRL 动态停滞奖励消融结果

评估为几何 ROS2-style 离线场景，无安全屏蔽；不是 Isaac 物理或实际 ROS 部署。
训练两组从相同策略权重、新优化器和seed=0开始，固定350静态/120动态障碍，各续训5M帧。
事件测试seed重复不等于多训练种子；峰值模型和最终模型不可混为一谈。

## pre_eval

| 场景 | 模型 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率95% Wilson区间 |
|---|---|---:|---:|---:|---:|---|
| path_crossing | author | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | author | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | author | 2/20 | 18 | 0 | 0 | 2.8–30.1% |
| mixed | author | 2/20 | 17 | 1 | 0 | 2.8–30.1% |
| path_crossing | initial | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | initial | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | initial | 16/20 | 1 | 0 | 3 | 58.4–91.9% |
| mixed | initial | 16/20 | 0 | 0 | 4 | 58.4–91.9% |
| path_crossing | original_final | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | original_final | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | original_final | 3/20 | 6 | 0 | 11 | 5.2–36.0% |
| mixed | original_final | 6/20 | 6 | 0 | 8 | 14.5–51.9% |


## post_eval

| 场景 | 模型 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率95% Wilson区间 |
|---|---|---:|---:|---:|---:|---|
| path_crossing | author | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | author | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | author | 2/20 | 18 | 0 | 0 | 2.8–30.1% |
| mixed | author | 2/20 | 17 | 1 | 0 | 2.8–30.1% |
| path_crossing | initial | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | initial | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | initial | 16/20 | 1 | 0 | 3 | 58.4–91.9% |
| mixed | initial | 16/20 | 0 | 0 | 4 | 58.4–91.9% |
| path_crossing | original_final | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | original_final | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | original_final | 3/20 | 6 | 0 | 11 | 5.2–36.0% |
| mixed | original_final | 6/20 | 6 | 0 | 8 | 14.5–51.9% |
| path_crossing | control | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | control | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | control | 16/20 | 1 | 0 | 3 | 58.4–91.9% |
| mixed | control | 16/20 | 1 | 0 | 3 | 58.4–91.9% |
| path_crossing | dynstop | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| head_on | dynstop | 20/20 | 0 | 0 | 0 | 83.9–100.0% |
| static | dynstop | 16/20 | 0 | 0 | 4 | 58.4–91.9% |
| mixed | dynstop | 16/20 | 0 | 0 | 4 | 58.4–91.9% |

- path_crossing：停滞惩罚相对对照新增成功 0 例、损失成功 0 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。
- head_on：停滞惩罚相对对照新增成功 0 例、损失成功 0 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。
- static：停滞惩罚相对对照新增成功 0 例、损失成功 0 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。
- mixed：停滞惩罚相对对照新增成功 0 例、损失成功 0 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。

## holdout_eval

| 场景 | 模型 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率95% Wilson区间 |
|---|---|---:|---:|---:|---:|---|
| path_crossing | author | 47/50 | 0 | 3 | 0 | 83.8–97.9% |
| head_on | author | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| static | author | 8/50 | 42 | 0 | 0 | 8.3–28.5% |
| mixed | author | 7/50 | 42 | 1 | 0 | 7.0–26.2% |
| path_crossing | initial | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| head_on | initial | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| static | initial | 30/50 | 1 | 0 | 19 | 46.2–72.4% |
| mixed | initial | 31/50 | 1 | 4 | 14 | 48.2–74.1% |
| path_crossing | original_final | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| head_on | original_final | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| static | original_final | 10/50 | 10 | 0 | 30 | 11.2–33.0% |
| mixed | original_final | 14/50 | 11 | 2 | 23 | 17.5–41.7% |
| path_crossing | control | 49/50 | 0 | 1 | 0 | 89.5–99.6% |
| head_on | control | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| static | control | 34/50 | 1 | 0 | 15 | 54.2–79.2% |
| mixed | control | 33/50 | 0 | 4 | 13 | 52.2–77.6% |
| path_crossing | dynstop | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| head_on | dynstop | 50/50 | 0 | 0 | 0 | 92.9–100.0% |
| static | dynstop | 37/50 | 0 | 0 | 13 | 60.4–84.1% |
| mixed | dynstop | 33/50 | 2 | 5 | 10 | 52.2–77.6% |

- path_crossing：停滞惩罚相对对照新增成功 1 例、损失成功 0 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。
- head_on：停滞惩罚相对对照新增成功 0 例、损失成功 0 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。
- static：停滞惩罚相对对照新增成功 5 例、损失成功 2 例；配对精确 McNemar p=0.4531（探索性、未作多重比较校正）。
- mixed：停滞惩罚相对对照新增成功 3 例、损失成功 3 例；配对精确 McNemar p=1（探索性、未作多重比较校正）。

## 训练记录

- control：153批、5013504新增帧；末步停滞比例均值=0.0003。
- dynstop：153批、5013504新增帧；末步停滞比例均值=0.0006。

只有同起点、同预算的control与dynstop比较才能初步判断奖励作用；
若仅比旧final提升，仍可能来自额外训练。横穿改善还必须检查静态、迎面及混合场景是否退化。