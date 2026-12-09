# NavRL 动态停滞惩罚（dynamic_stop_penalty）奖励消融实验

> 参考：Block-O2/NavRL_replication 的 `WORKLOG_NAVRL_REPRO.md`（作者自行设计的 Reward Ablation，并非 NavRL 原论文奖励）。
> 实验日期：2026-12-09。机器：RTX 3090，Isaac Sim 2023.1.0-hotfix.1 + OmniDrones。
> 原始数据目录（服务器）：`isaac-training/runs/navrl_dynamic_stop_ablation_20261209_retry1/`；仓库内精简副本：`experiments/reward_ablation_dynstop/results/`。

## 0. 一句话结论（给 PPT 用）

**在我们的模型上，新增的停滞惩罚没有带来可测量的改善。** 原因不是奖励无效，而是我们的起点模型本来就没有参考仓库里“动态障碍附近低速停滞”的失败现象（动态横穿 / 迎面在 20 组、50 组种子上几乎都是满分），因此没有可修复的问题；对照组（同起点、同样续训 5M 帧、不加惩罚）与惩罚组在所有场景的差异均无统计显著性。**后续的停滞诊断（6.7）进一步确认：我们的模型在动态障碍附近几乎不发生“低速停滞”，真正的短板是静态 / 混合场景的超时（卡住）和更密动态障碍下运动中的碰撞，因此停滞惩罚不是对症的奖励，换训练种子也不会改变这一点。**

## 1. 实验目的

复现参考仓库的思路：发现策略在动态障碍物运动路径附近“减速停住”导致碰撞 -> 增加 `dynamic_stop_penalty` -> 续训 -> 比较。区别在于，我们额外加了**同起点、同预算、不改奖励的对照组**，用来区分“奖励的作用”与“多训练 5M 帧的作用”。参考仓库只有“旧 checkpoint vs 加惩罚后续训”，无法区分这两者。

## 2. 奖励定义

触发条件（与参考实现一致，水平面距离 / 水平速度）：

| 参数 | 值 |
|---|---|
| 最近动态障碍水平距离 | < 1.2 m |
| 无人机水平速度 | < 0.2 m/s |
| 惩罚（每步，每个满足条件的环境） | 1.0（对照组为 0.0） |

实现：`isaac-training/training/scripts/env_reward_ablation.py`，继承官方 `NavigationEnv`，通过 `+dynamic_stop_penalty` 等 Hydra 参数“按需启用”，关闭时奖励与官方环境完全一致（`test_reward_ablation.py` 已验证：仅在近距离且低速时扣分，关闭开关时奖励不变）。训练入口为 `train_reward_ablation.py`（从指定 checkpoint 加载权重、**新初始化优化器**、保存 `trainer_state`）。

## 3. 实验设计

| 项 | 设置 |
|---|---|
| 起点模型（initial） | `navrl_curriculum_nonlinear_1b_seed0/ckpts/checkpoint_best_eval_stage120.pt`，sha256 `f66490fd…0d68`；**训练前固定，不因结果更换** |
| 续训预算 | 每组 5,013,504 帧（153 次迭代），1024 并行环境，lr 5e-4，seed=0 |
| 环境 | 350 静态障碍 + 120 动态障碍 |
| 对照组 control | 加载同一权重、同一种子，惩罚系数 0.0 |
| 处理组 dynstop | 同上，惩罚系数 1.0 |
| 其他参考模型 | author（作者发布的模型）、original_final（我们原训练 1B 帧的最终模型） |
| 优化器 | 两组均新初始化，条件一致 |

最终模型 sha256：control `43b65ee3…25de`，dynstop `037b9371…ef10`。

训练耗时：每组约 6.5 分钟（约 24–26k frames/s）。

## 4. 评估体系

四个相互独立的评估器（脚本都在 `quick-demos/`）：

| 脚本 | 作用 |
|---|---|
| `eval_ablation_matrix.py` | 本次主评估：几何 ROS2-style 离线场景，无安全屏蔽，固定协议，输出逐回合 CSV、轨迹 CSV |
| `policy_probe.py` | 固定观测，检查单步动作输出 |
| `policy_rollout_compare.py` | 单机器人 rollout 对比（quickdemo 模式） |
| `policy_multi_rollout_compare.py` | 8 机器人同时导航 |
| `policy_ros2_style_compare.py` / `policy_trace_compare.py` | ROS2 风格调用逻辑 / 逐帧动作与碰撞原因分析 |
| `summarize_reward_ablation.py` | 汇总表 + Wilson 95% 区间 + 配对精确 McNemar 检验 |
| `stall_diagnostic.py` | 停滞诊断：逐帧统计“动态障碍 1.2 m 内且速度 < 0.2 m/s”的帧数（与奖励触发条件一致），含 5 动态障碍的更难场景 |
| `isaac-training/training/scripts/eval_success_rate.py` | Isaac 物理仿真成功率（目标半径 0.5 m） |

主评估协议（`protocol.json`）：dt=0.1 s，300 帧，机器人半径 0.3 m，**目标阈值 1.0 m**（与 Isaac 的 0.5 m 指标不可直接比较）。

| 场景 | 静态障碍 | 动态障碍 | 说明 |
|---|---|---|---|
| path_crossing | 0 | 3 | 动态横穿路径（参考仓库的关键场景） |
| head_on | 0 | 3 | 动态迎面 |
| static | 10 | 0 | 随机静态障碍 |
| mixed | 10 | 3 | 静态 + 动态 |

测试集：**训练前 / 训练后各 20 个种子（seed 0–19）**；训练后另跑 **50 个未见过的 holdout 种子（seed 100–149）**。

## 5. 过程时间线

| 时间 (CST) | 事件 |
|---|---|
| 04:13 | 第一次启动 `run_reward_ablation.sh`；训练前评估（3 模型 x 4 场景 x 20 种子）完成于 04:19 |
| 04:19 | 8 环境烟雾测试失败：`ValueError`。原因：OmniDrones 按**类名**注册环境，新环境与官方 `NavigationEnv` 重名。该问题出现在正式训练之前，评估结果保留复用 |
| 04:20 | 修复：使用独立类名 `RewardAblationEnv`，再导出别名 `NavigationEnv`；重启为 `…_retry1`，复用训练前评估 |
| 04:20–04:26 | control 续训 5M 帧 |
| 04:26–04:33 | dynstop 续训 5M 帧 |
| 04:33–04:45 | 训练后评估（20 种子）+ holdout（50 种子） |
| 04:46 起 | 补充评估：Isaac 物理验证、单步探针、单机 / 多机 rollout |
| 13:15–13:21 | 停滞诊断（`stall_diagnostic.py`，5 模型 x 6 场景 x 50 种子，约 6 分钟） |

## 6. 结果

### 6.1 训练前（20 种子，起点是否存在“横穿失败”）

| 场景 | author | initial（起点） | original_final |
|---|---|---|---|
| path_crossing | 20/20 | **20/20** | 20/20 |
| head_on | 20/20 | **20/20** | 20/20 |
| static | 2/20 | 16/20 | 3/20 |
| mixed | 2/20 | 16/20 | 6/20 |

**关键发现**：我们的起点模型在动态横穿 / 迎面上已是满分，没有复现参考仓库中 ownfinal 的 14/20。奖励要修复的问题在我们这里不存在（天花板效应）。同时 author 模型在我们的高密度静态场景中大量碰撞（静态碰撞 18/20），说明评估场景的难度与适用范围需要如实保留，不能只挑有利场景。

### 6.2 训练后（20 种子，到达数 / 20）

| 场景 | author | initial | original_final | control | dynstop |
|---|---|---|---|---|---|
| path_crossing | 20 | 20 | 20 | 20 | 20 |
| head_on | 20 | 20 | 20 | 20 | 20 |
| static | 2 | 16 | 3 | 16 | 16 |
| mixed | 2 | 16 | 6 | 16 | 16 |

control 与 dynstop 在四个场景的成败**逐种子配对比较完全一致（新增成功 0、损失成功 0）**。静态 / 混合失败的组成略有不同：dynstop 全部为超时 4 例，control 为 1 例静态碰撞 + 3 例超时。

### 6.3 Holdout（50 个未见种子，到达数 / 50；括号为 Wilson 95% 区间）

| 场景 | author | initial | original_final | control | dynstop |
|---|---|---|---|---|---|
| path_crossing | 47 | 50 | 50 | 49（动态碰撞 1） | **50**（92.9–100%） |
| head_on | 50 | 50 | 50 | 50 | 50 |
| static | 8 | 30 | 10 | 34（54.2–79.2%） | **37**（60.4–84.1%） |
| mixed | 7 | 31 | 14 | 33（52.2–77.6%） | 33（52.2–77.6%） |

dynstop 相对 control 的配对检验（精确 McNemar，探索性、未做多重比较校正）：

| 场景 | 新增成功 | 损失成功 | p |
|---|---|---|---|
| path_crossing | 1 | 0 | 1.0 |
| head_on | 0 | 0 | 1.0 |
| static | 5 | 2 | 0.453 |
| mixed | 3 | 3 | 1.0 |

mixed 场景动态碰撞：control 4 例，dynstop 5 例（另 2 例静态碰撞）。**没有任何场景达到显著差异。**

### 6.4 Isaac 物理仿真验证（50 回合，350 静态 + 120 动态障碍，目标半径 0.5 m，seed 20261209）

| 模型 | 成功 | 成功率（Wilson 95%） | 碰撞 | 超时 |
|---|---|---|---|---|
| initial | 29/50 | 58%（44.2–70.6%） | 15 | 6 |
| control | 31/50 | 62%（48.2–74.1%） | 18 | 1 |
| dynstop | 28/50 | 56%（42.3–68.8%） | 22 | 0 |

dynstop 与 control 的区间高度重叠；dynstop 碰撞更多、超时更少，可能是“更不愿停下”的副作用（动态障碍密集时宁可继续前进也不停），但样本不足以下结论。

### 6.5 单步探针 / 单机 / 多机补充评估（CPU）

单机 quickdemo（20 种子，300 帧）：

| 模型 | 到达 | 碰撞 | 超时 | 最小间距 (m) |
|---|---|---|---|---|
| author | 12 | 8 | 0 | 0.194 |
| initial | 13 | 2 | 5 | 0.187 |
| original_final | 10 | 3 | 7 | 0.087 |
| control | 14 | 1 | 5 | 0.232 |
| dynstop | 16 | 0 | 4 | 0.264 |

dynstop 在该场景数值最好（16 vs 14），但 n=20 且未做检验，与 6.2–6.4 的结论不一致，只能视为噪声范围内的差异。

多机器人（8 机器人 x 5 种子 = 40 次）：initial / original_final / control / dynstop **全部 40/40 到达，无碰撞**；author 15/40（25 次静态碰撞）。

单步探针（固定观测的速度输出）：在 `static_and_dynamic` 场景，initial / control / dynstop 三个模型输出速度均接近 0（|v| ≤ 0.03 m/s），而 author（侧向 1.65 m/s）和 original_final（1.41 m/s）会侧向绕行。**这说明我们的起点系列模型在“静态 + 动态同时贴近”的观测下存在单步停滞倾向，且 5M 帧惩罚续训没有改变它**。注意：探针的动态障碍几何未必落在惩罚触发区（水平距离 < 1.2 m），所以这一点只能作为线索，尚未验证为 rollout 中的真实失败原因（6.7 的回合级诊断显示，rollout 中动态障碍附近的停滞极少，说明该线索不构成主要失败模式）。

### 6.6 训练指标

| 项 | control | dynstop |
|---|---|---|
| 迭代数 / 新增帧数 | 153 / 5,013,504 | 153 / 5,013,504 |
| 末步“停滞”环境比例均值 | 0.0003 | 0.0006 |
| 最终 explained variance | 0.949 | 0.935 |
| 末次 entropy | 0.0073 | 0.0072 |

**停滞条件在训练中极少触发（< 0.1% 的环境步）**，惩罚信号稀疏，这是它几乎没有改变策略的另一个直接原因。dynstop 组的触发比例甚至略高于 control（数值上），差异在噪声范围内。

### 6.7 停滞诊断（后加，回答“我们的模型到底有没有停滞问题”）

新增脚本 `quick-demos/stall_diagnostic.py`：用与主评估相同的几何 rollout，逐帧记录“最近动态障碍中心水平距离 < 1.2 m 且速度 < 0.2 m/s”的帧数，**判定条件与惩罚奖励完全一致**。5 个模型 x 6 个场景 x 50 个未见种子（seed 100–149），其中新增两个更难的场景 `path_crossing_5dyn`、`head_on_5dyn`（5 个动态障碍）。各模型到达数与 6.3 的 holdout 完全一致，说明复现无误。结果在 `results/stall_diagnostic/`。

| 场景 | 模型 | 到达/50 | 动态碰撞 | 超时 | 每回合平均停滞帧 | ≥1 秒持续停滞的回合 | 最长连续停滞（帧，0.1 s/帧） |
|---|---|---|---|---|---|---|---|
| path_crossing_5dyn | initial | 43 | 7 | 0 | 0.30 | 0 | 5 |
| | control | 43 | 7 | 0 | 0.16 | 0 | 8 |
| | dynstop | 44 | 6 | 0 | 0.46 | 1 | 11 |
| | original_final | 42 | 8 | 0 | 0.66 | 0 | 7 |
| head_on_5dyn | initial | 49 | 1 | 0 | 0.90 | 2 | 21 |
| | control | 50 | 0 | 0 | 0.00 | 0 | 0 |
| | dynstop | 48 | 2 | 0 | 1.26 | 2 | 25 |
| | original_final | 50 | 0 | 0 | 0.00 | 0 | 0 |
| mixed | initial / control / dynstop / original_final | 31 / 33 / 33 / 14 | 4 / 4 / 5 / 2 | 14 / 13 / 10 / 23 | 0 / 0.18 / 0.10 / 1.12 | 0 / 0 / 0 / 1 | 0 / 9 / 5 / 25 |

（path_crossing、head_on、static 三个场景所有模型的平均停滞帧均 ≤ 0.1 或为 0，不再列出，详见 CSV。）

诊断发现：

1. **“动态障碍附近低速停滞”在我们的模型上基本不存在**：绝大多数场景每回合平均停滞帧数 < 1 帧（0.1 s）；只在 `head_on_5dyn` 出现个别 ≥ 1 秒的停滞（initial 2 例、dynstop 2 例），最长 2.5 s。
2. **动态碰撞主要不是停滞造成的**：`path_crossing_5dyn` 中 initial / control 各有 7 次、original_final 有 8 次动态碰撞，几乎都没有出现 ≥ 1 秒的停滞，说明是运动中撞上，惩罚“低速”无法针对它。
3. **惩罚没有消除停滞**：在 `head_on_5dyn`，dynstop 的 ≥ 1 秒停滞回合数（2）与 initial 相同，且比 control（0）更多；它的 2 次动态碰撞都伴随持续停滞。对 5 个动态障碍这类更密场景，惩罚组并未更好。（样本很小，不作显著性结论。）
4. **真正的主要失败是静态 / 混合场景超时**：`static` 超时 initial 19、control 15、dynstop 13、original_final 30（/50）；这些回合里低速帧很多（initial 平均 10.7 帧、original_final 23.3 帧），但此时离动态障碍很远（static 无动态障碍，mixed 的 near 帧也很少），也就是**卡在静态障碍附近的局部困境**，与停滞惩罚的触发条件无关。有趣的是 dynstop 在 static 的低速帧显著减少（1.8 帧 vs control 7.1 帧），但超时只从 15 降到 13，说明低速变少并没有转化为到达。该现象只是观察，未做检验。
5. **一个评估器的不一致问题**：`policy_trace_compare.run_trace` 使用 5 个动态障碍，而主评估 `path_crossing` 使用 3 个，所以 `traces.csv` 里的轨迹与评估回合并不是同一批场景（只和新加的 `*_5dyn` 场景对应）。此前报告里“trace 覆盖不足”的说法需要补充这一点。

**对结论的影响**：问题不在于种子，而在于我们的模型失败原因与参考仓库不同。参考仓库的失败（停在动态障碍路径上）在我们这里几乎不出现；我们真正的短板是“静态/混合场景的超时（卡住）”和“更密动态障碍下的运动中碰撞”。针对这两者设计奖励（例如进度/防卡死奖励）才有可能体现改进，停滞惩罚不是对症的。

## 7. 与参考仓库对比

| 项 | 参考仓库（动态横穿 20 种子） | 本实验 |
|---|---|---|
| 起点失败现象 | Own1500 16/20，Ownfinal 14/20 | **initial 20/20**，不存在 |
| 加惩罚续训后 | Dynstopfinal 20/20 | dynstop 20/20（但 control 也是 20/20） |
| 是否有对照 | 无同预算对照 | 有（control） |
| 结论 | 惩罚修复了停滞 | 无法证明惩罚有作用 |

## 8. 结论与局限

1. **可以确认**：奖励实现正确、开关关闭时与官方环境等价；续训流程（加载权重、新优化器、保存状态）正常；两组条件严格一致。
2. **不能确认惩罚有效**：起点模型没有目标失败现象，control 与 dynstop 在所有评估（离线 20 / 50 种子、Isaac 50 回合、单机 / 多机）上差异均不显著，且方向不一致（单机 dynstop 稍好，Isaac 与 mixed 稍差）。
3. **参考仓库的“改善”需谨慎解读**：没有同预算对照时，改善可能来自额外训练而非奖励。
4. **局限**：单训练种子（seed=0）；评估种子之间不是独立的训练复现；离线评估不是 Isaac 物理或真实 ROS2；离线阈值 1 m 与 Isaac 0.5 m 不同；`traces.csv` 的轨迹用 5 个动态障碍，与主评估的 3 个不对应；多重比较未校正；`static_and_dynamic` 探针线索已由 6.7 的诊断部分回答（真实 rollout 中动态障碍附近的停滞极少）。
5. **建议的下一步**：（a）针对 6.7 发现的真实短板设计奖励或训练改动：静态 / 混合场景的“卡住 / 超时”（例如进度奖励、防卡死或探索奖励）和更密动态障碍下的运动中碰撞；每个改动都沿用“同起点、同预算、不改奖励的对照组”设计；（b）多训练种子（≥3）重复 control 与新改动；（c）对 `original_final`（静态 / 混合表现最差）做针对性诊断；（d）更大惩罚系数或更长续训对停滞惩罚的补充检验（优先级低，因为停滞本身几乎不存在）。

## 9. 复现

```bash
cd isaac-training
# 完整流程：训练前评估 -> 烟雾测试 -> control -> dynstop -> 训练后评估 + holdout
bash run_reward_ablation.sh                      # 后台运行，日志在 runs/<name>/logs
# 复用已有训练前评估
NAVRL_PRE_EVAL=<已有 pre_eval 目录> NAVRL_ABLATION_RUN_NAME=<新名字> bash run_reward_ablation.sh
bash run_isaac_ablation_validation.sh            # Isaac 物理验证
bash run_extended_evaluators.sh                  # 探针 / 单机 / 多机
python ../quick-demos/stall_diagnostic.py --output-dir runs/<name>/stall_diagnostic \
  --policy author=<ckpt> --policy initial=<ckpt> --policy original_final=<ckpt> \
  --policy control=<ckpt> --policy dynstop=<ckpt> --seed-start 100 --seeds 50   # 停滞诊断
python ../quick-demos/summarize_reward_ablation.py runs/<name>   # 生成 RESULTS.md
python training/scripts/test_reward_ablation.py  # 奖励单元检查
```

## 10. PPT 页面建议

1. 动机：参考仓库发现了什么（动态横穿时低速停滞 -> 碰撞），提出的奖励。
2. 我们的做法：奖励定义 + 同起点同预算对照组（强调比参考多了对照）。
3. 评估体系：4 个场景、多个独立评估器、指标。
4. 关键发现 1：我们的起点没有失败现象（6.1 表）。
5. 关键发现 2：control vs dynstop 无差异（6.2 / 6.3 表 + McNemar）。
6. 物理仿真验证（6.4）+ 触发率 < 0.1%（6.6）。
7. 诊断：我们的模型几乎没有“动态障碍附近停滞”，真实短板是静态/混合超时和密集动态下运动中碰撞（6.7）。
8. 结论、局限、下一步（针对真实短板设计奖励，沿用同预算对照）。
9. 踩坑：OmniDrones 类名注册冲突（第 5 节）；评估器 trace 与主评估障碍数不一致（6.7）。

## 11. Gazebo sim-to-sim 验证（ROS2 Humble + Gazebo classic 11.10.2）

> **已被第 12 节取代**：本节的无人机是蓝色小球，数字（17/20、19/20）不再作为结论使用，原因见 12 节开头。

目录：`experiments/reward_ablation_dynstop/gazebo/`；数据：`results_mixed/`（评估）、`videos/`（录像）。

### 11.1 搭建方式

| 项 | 做法 |
|---|---|
| 策略节点 | **未修改的** `ros2/navigation_runner/scripts/navigation_node.py`（观测构建、坐标变换、PID、动作输出走部署代码），仅在私有副本里把 `cuda:0` 改为 `cpu` |
| 无人机 | Gazebo `planar_move` 运动学模型（接收 `cmd_vel`，固定高度 1 m）；**不是四旋翼动力学** |
| 感知 | Gazebo 真值替身（`gazebo_bridge.py`）：提供与原 `map_manager` / `onboard_detector` 相同的服务接口（激光 raycast、动态障碍）；**不含点云建图和检测器**；安全屏蔽未启用 |
| 场景 | `gen_world.py`：`mixed` 复用离线评估的场景生成函数，同一 seed 与离线 mixed 几何完全相同；`train_vis`、`corridor` 为展示环境（见 11.3） |
| 判定 | 到达 1.0 m；机体半径 0.3 m；动态障碍规则与离线一致（评估场景用离线口径：中心距离 − 0.3 m；展示环境用真实表面距离） |
| 并行 | 4 路，每路独立 Gazebo 端口与 ROS domain，每个子进程 `setsid` 成组，回合结束整组终止并校验无残留 |

### 11.2 混合场景评估（seed 0–19，与离线 `post_eval` 同种子）

主结果为 `results_mixed/`（修复动态障碍反弹逻辑后的版本，见 11.5）：

| 模型 | 回合 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 成功率（Wilson 95%） | 到达平均用时 |
|---|---|---|---|---|---|---|---|
| initial（起点模型） | 20 | **17** | 1 | 0 | 2 | 85%（64.0–94.8%） | 22.6 s |
| author（作者模型） | 20 | **19** | 1 | 0 | 0 | 95%（76.4–99.1%） | 23.8 s |

- initial 与 author 的差别不显著（同种子配对：author 多成功 3、initial 多成功 1，精确 McNemar p=0.625）。
- **与离线评估对照**：initial 在 Gazebo 17/20，离线 16/20，20 个回合里 **19 个状态一致**——离线评估能较好预测 initial 在另一个仿真器 + 真实部署代码路径下的表现。
- control / dynstop 未做 Gazebo 评估（只迁移了 initial 与 author）。

**重要发现（与之前结论的关系）**：author 在 Gazebo 里 19/20，而**离线评估里只有 2/20**（18 次静态碰撞）。两处用的是同一份权重（sha256 `51fa3dbd…`），所以差异来自评估代码路径：离线评估器是从参考仓库移植的，而 Gazebo 走的是仓库自带的部署节点。原因**尚未定位**（可能的方向：部署节点先转向目标再前进、使用真实里程计速度而非上一步指令，离线器没有这些环节；未验证）。影响：
1. 之前 README 中“author 在我们的高密度静态场景大量碰撞”的说法**不能当作 author 模型本身的性质**，更可能是离线评估器对 author 不公平；
2. control 与 dynstop 的对比用的是同一评估器，且 initial 系列在 Gazebo 里与离线吻合，所以“惩罚无显著作用”的结论不受影响；
3. 凡是涉及 author 的离线数字（含 PPT 若引用）都应标注该局限。

### 11.3 录像（对应图中两个环境）

| 环境 | 对应图中 | 内容 |
|---|---|---|
| `train_vis` 训练地形 | 左：Sim2Sim 训练地形验证 | 与 `mixed` 相同的 10x10 红色静态立柱网格 + **8 个**绿色动态圆柱，追尾相机；红圈为起点、黄圈为终点 |
| `corridor` 走廊行人 | 右：跨地形验证 | 40 m x 8 m 带墙走廊、8 个方块障碍、6 个行人在走廊内横向往返，固定俯视相机（1600x400），起点 (-18,0) -> 终点 (18,0) |

结果（均为**事先固定的种子**，全部如实列出，没有挑选）：

| 环境 | 模型 | seed | 结果 | 仿真用时 |
|---|---|---|---|---|
| corridor | initial | 0 | 到达 | 36.9 s |
| corridor | author | 0 | 到达 | 37.1 s |
| train_vis | initial | 0 | **动态碰撞**（9.0 s） | - |
| train_vis | initial | 1 | 到达 | 21.0 s |
| train_vis | initial | 2 | **超时**（90 s，终点距离 4.99 m） | - |
| train_vis | author | 0 | 到达 | 22.4 s |
| train_vis | author | 1 | 到达 | 28.1 s |
| train_vis | author | 2 | 到达 | 20.5 s |

文件：`videos/<env>_<model>_<seed>.mp4`（8 段），同名 `result_*.json`（判定）与 `result_*_trace.json`（无人机与动态障碍逐帧位置），`*_strip.jpg` 为抽帧预览。

解读与限制：
- 走廊中两个模型都顺利到达，与论文“未见过的走廊行人环境表现良好”的定性结论一致，但**只有 1 个种子**，不是统计结论。
- 训练地形展示环境（8 个动态障碍）比评估用的混合场景（3 个）更密，initial 在其中 1/3 到达、author 3/3；样本很小，仅说明 initial 在更密动态障碍下更容易失败，与 6.7 节“动态障碍下运动中碰撞”的观察方向一致。
- 录像由软件渲染（llvmpipe）+ Gazebo 相机，渲染跟不上时会丢帧：走廊约 17 帧/仿真秒（接近实时），训练地形追尾视角约 6 帧/仿真秒，按 15 fps 回放时**比实际快约 2.5 倍**。
- 对应图中右下“RViz 轨迹”面板的内容（建图/点云）本方案没有，只有 Gazebo 视图；轨迹数据在 `result_*_trace.json` 中，可另行绘制。

### 11.4 复现

```bash
cd experiments/reward_ablation_dynstop/gazebo
# 评估（约 6 分钟，4 路并行）
nohup bash run_gazebo_batch.sh <outdir> > /dev/null 2>&1 &
python summarize_gazebo.py <outdir> <离线 post_eval/episodes.csv>
# 录像（需要 xvfb，软件渲染）：env = train_vis | corridor
bash run_gazebo_video.sh <env> <label> <checkpoint> <seed> <outdir> <slot>
```

环境依赖：`apt install gazebo ros-humble-gazebo-ros-pkgs xvfb ros-humble-vision-msgs ros-humble-pcl-ros`，在 `~/navrl_ros2_ws` 用 colcon 编译仓库 `ros2/` 的 `map_manager`、`onboard_detector`、`navigation_runner`。

### 11.5 调试中发现并修复的问题（基础设施层面）

1. 目标消息在导航节点还在加载模型时就发完 -> 改为等订阅者出现后再发，计时从目标送达起算；
2. 策略默认 `cuda:0` -> 私有副本改 CPU；
3. **进程残留**：只杀子 shell，上一回合的导航节点继续驱动后续回合，第一次批量**作废**（未提交）-> 每个子进程 `setsid` 成组终止并校验；
4. `pgrep` 不支持 `-E`，清理校验曾失效（已修）；
5. **动态障碍反弹逻辑**：原“越界就翻转速度”在 Gazebo 带渲染时（仿真时钟走得粗、定时器连续触发 dt=0 的步）会在同一位置翻转两次，行人逃出走廊（轨迹中 y 达 22 m）-> 改为按方向反弹并跳过 dt<=0 的步。
   这一问题也可能影响第一次混合场景批量（`gazebo_mixed`：initial 16/20、author 19/20，未保存轨迹，无法核对），因此用修复后的版本**重跑**得到 11.2 的结果；两次结果相差 initial +1 回合、author 持平，结论不变。第一次的汇总保留在 `results_mixed_v1_before_bounce_fix/` 仅供对照。

## 12. Gazebo sim-to-sim v2：四旋翼动力学 + 训练同款地形（取代第 11 节的蓝球版本）

> **第 11 节的数字不再作为结论使用**：那一版的无人机是 `planar_move` 蓝色小球（运动学、带物理碰撞体）。核对一个回合的轨迹发现，
> 小球贴着障碍物时被物理接触挡在 0.30 m 处滑行，中心到表面的距离停在 0.30 m 而没有小于它，碰撞判定（≤ 0.3 m）因此没有触发；
> 作者模型贴障碍飞的特点被这层“保护”掩盖了（这是对一个回合的核对，其余回合未逐个检查）。第 11 节的文件保留作对照。

目录：`experiments/reward_ablation_dynstop/gazebo/`；数据：`results_quadrotor/`（统计）、`videos_quadrotor/`（录像）、`figures/`（轨迹图）。

### 12.1 这一版改了什么

| 项 | 做法 |
|---|---|
| 无人机 | `plugins/navrl_gz_plugins/src/quadrotor_plugin.cc`：6 自由度刚体（1.2 kg，旋翼臂长 0.2 m，X 构型，单旋翼推力上限 8 N，推重比 2.7）、重力开启、四个旋翼推力带一阶电机滞后（12 ms）、速度 PI → 推力矢量（倾角上限 45°）→ 几何姿态控制（Lee）→ 旋翼混控。输入仍是 `/drone/cmd_vel`（机体系速度 + 偏航角速度），**不再有任何瞬移/直接设速度**。阶跃响应：0→1 m/s 达到 63% 用 0.18 s、90% 用 0.24 s，超调 13%，悬停高度偏差 ±1.5 cm |
| 训练地形 | `gen_world.py --env train_vis`：**40 m x 40 m**，**350 个静态立柱**（边长 0.4/0.8 m、0.4 m 网格、“间隙落在 0.2–1.0 m 就拒绝”，即 orbit `discrete_obstacles_terrain` 的放置规则；高度按 Isaac 的 [1,1.5)/[1.5,2)/[2,4)/[4,6) m 区间概率抽取），**120 个动态障碍**（8 类 x 15 个：4 种宽度的悬浮 1 m 方块 + 4 种宽度的 5 m 圆柱，速度 0.5–1.5 m/s） |
| 动态障碍运动 | `navrl_dyn_obstacle` 插件在 Gazebo 内复刻 `env.py::move_dynamic_obstacle`（原点 ±5 m 内随机目标、到达 0.5 m 内换目标、每 2 s 重抽速度；方块还在 z 方向游走）。无人机开始移动时才启动，使 t=0 的布局只取决于种子 |
| 高度/感知 | 训练地形起终点高度 2 m（与 Isaac 评估一致）；激光为 3 维射线（水平 10°、垂直 -10/0/10/20°、量程 4 m），可以越过低立柱、被高立柱挡住；碰撞按到立柱体积的距离 ≤ 0.3 m、动态障碍按 Isaac 的 2D+高度规则判定 |
| 走廊 | 40 m x 8 m、8 个方块、6 个行人（与之前同一场景），无人机换成四旋翼 |
| 轨迹图 | `plot_trajectories.py`：RViz 风格俯视图（橙色底、按高度着色的障碍物加膨胀光晕、Start/Goal、两个模型的轨迹，× 为碰撞点） |

同时修掉了蓝球版本里的几个问题（对结果有影响）：
1. **射线检测延迟**：原来每次 `raycast` 请求对每个障碍逐个 Python 循环（350 个立柱约 0.1 s），现在向量化（与旧实现逐射线对比最大误差 1e-15，单次 33 ms → 1.8 ms）。
2. **里程计速度坐标系**：导航节点用完整旋转矩阵把机体系速度转回世界系，而桥只做了偏航旋转，四旋翼一倾斜速度输入就错；现在按完整旋转发布。
3. **平面场景里障碍物高度**：混合/走廊场景的行人 z=0，而无人机在 1 m，策略读到的是“在无人机下方 1 m 的障碍物”；现在平面场景里障碍物的 z 取飞行高度（离线评估器里两者同为 z=0）。

### 12.2 结果（Gazebo，策略节点未改动，`vel_limit=1.0`，感知为真值）

| 场景 | 模型 | 回合 | 到达 | 静态碰撞 | 动态碰撞 | 超时 | 到达率（Wilson 95%） |
|---|---|---|---|---|---|---|---|
| 训练地形 350 静态 + 120 动态（种子 0–19） | initial（起点模型） | 20 | **2** | 10 | 8 | 0 | 10%（3–30%） |
| | author（作者模型） | 20 | **2** | 13 | 5 | 0 | 10%（3–30%） |
| 走廊 40x8（种子 0–9） | initial | 10 | **4** | 0 | 6 | 0 | 40%（17–69%） |
| | author | 10 | **1** | 9 | 0 | 0 | 10%（2–40%） |
| 混合场景（离线评估同几何，种子 0–19） | initial | 20 | **17** | 1 | 0 | 2 | 85%（64–95%） |
| | author | 20 | **6** | 14 | 0 | 0 | 30%（15–52%） |

完整汇总见 `results_quadrotor/SUMMARY.md`。解读时请注意：
- **训练地形上到达率明显低于 Isaac 同口径评估**（`eval_official_metric_norender.py`，120 个动态障碍：官方模型 61.3%、我们的 stage120 模型 58.9%）。原因**尚未查清**；已经试过的：修掉感知延迟和速度坐标系（见上，没有恢复到 Isaac 水平）、改变控制带宽（见下）、打开高度控制（见下），都没有解决。两个评估并不完全等价（Isaac 起点在场地外 24 m、飞 48 m；这里起终点在场内、约 34 m；这里的感知是真值射线），所以不能把差距全部归于动力学。
- **作者模型的静态碰撞多**：蓝球版本里它 19/20，混合场景 10 个种子 A/B（同一场景、同一批种子）：球 author 10/10、initial 9/10；四旋翼 author 3/10、initial 8/10。控制带宽扫描（混合 10 种子）：快（kp 14、倾角 55°、姿态带宽更高）author 2/10、initial 8/10；慢（kp 4，倾角 35°）author 4/10、initial 9/10，**基本不随带宽变化**，更像是作者模型总是以接近 0.3 m 的间隙贴着障碍通过、对一点横向误差都不容忍。
- 训练地形上打开高度控制（`HEIGHT_CONTROL=1`，让策略的垂直速度生效；此诊断同时加入了飞出 [0.2, 4.5] m 判失败的规则）10 个种子：author 1/10、initial 0/10，没有改善，所以最终结果按仓库默认的定高飞行。
- 录像是**单次运行**，同一种子的两次运行不完全一致（动态障碍的启动时刻由无人机开始移动的时刻决定）：训练地形种子 13 在批量里两个模型都到达，录像那次只有 initial 到达（42.4 s）、author 动态碰撞（24.8 s）；走廊种子 0：initial 到达 37.4 s、author 在 22.1 s 静态碰撞。幻灯片用的就是这两次录像。
- 录像由软件渲染，约 7 帧/仿真秒（训练地形）、约 7 帧/仿真秒（走廊），按 15 fps 播放比实际快约 2 倍。

### 12.3 复现

```bash
# 编译插件（一次）
cd ~/navrl_ros2_ws && colcon build --packages-select navrl_gz_plugins \
    --base-paths ~/Documents/NavRL/experiments/reward_ablation_dynstop/gazebo/plugins
cd experiments/reward_ablation_dynstop/gazebo
# 批量（无渲染，4 路并行）：GEN_ENV = train_vis | corridor | mixed
GEN_ENV=train_vis GEN_ARGS=--no-camera SEEDS="$(seq 0 19 | tr '\n' ' ')" nohup bash run_gazebo_batch.sh <outdir> &
python summarize_quadrotor.py <outdir> --md <outdir>/SUMMARY.md
# 录像（需要 Xvfb）：bash run_gazebo_video.sh <train_vis|corridor> <label> <checkpoint> <seed> <outdir> <slot>
# 轨迹图
python plot_trajectories.py corridor --scale 0.45 --scene <scene.json> \
    --run "起点模型:#1f3fd0:<result.json>:<trace.json>" --run "作者模型:#e0191b:..." --out traj.png
```
诊断开关（仅用于排查，不用于最终结果）：`gen_world.py --drone ball` 回到蓝球；`QUAD_GAINS='{"kp_vel":14,...}'` 覆盖四旋翼增益；`HEIGHT_CONTROL=1`、`VEL_LIMIT=2.0`。
