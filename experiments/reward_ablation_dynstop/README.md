# NavRL 动态停滞惩罚（dynamic_stop_penalty）奖励消融实验

> 参考：Block-O2/NavRL_replication 的 `WORKLOG_NAVRL_REPRO.md`（作者自行设计的 Reward Ablation，并非 NavRL 原论文奖励）。
> 实验日期：2026-12-09。机器：RTX 3090，Isaac Sim 2023.1.0-hotfix.1 + OmniDrones。
> 原始数据目录（服务器）：`isaac-training/runs/navrl_dynamic_stop_ablation_20261209_retry1/`；仓库内精简副本：`experiments/reward_ablation_dynstop/results/`。

## 0. 一句话结论（给 PPT 用）

**在我们的模型上，新增的停滞惩罚没有带来可测量的改善。** 原因不是奖励无效，而是我们的起点模型本来就没有参考仓库里“动态障碍附近低速停滞”的失败现象（动态横穿 / 迎面在 20 组、50 组种子上几乎都是满分），因此没有可修复的问题；对照组（同起点、同样续训 5M 帧、不加惩罚）与惩罚组在所有场景的差异均无统计显著性。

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

单步探针（固定观测的速度输出）：在 `static_and_dynamic` 场景，initial / control / dynstop 三个模型输出速度均接近 0（|v| ≤ 0.03 m/s），而 author（侧向 1.65 m/s）和 original_final（1.41 m/s）会侧向绕行。**这说明我们的起点系列模型在“静态 + 动态同时贴近”的观测下存在单步停滞倾向，且 5M 帧惩罚续训没有改变它**。注意：探针的动态障碍几何未必落在惩罚触发区（水平距离 < 1.2 m），所以这一点只能作为线索，尚未验证为 rollout 中的真实失败原因。

### 6.6 训练指标

| 项 | control | dynstop |
|---|---|---|
| 迭代数 / 新增帧数 | 153 / 5,013,504 | 153 / 5,013,504 |
| 末步“停滞”环境比例均值 | 0.0003 | 0.0006 |
| 最终 explained variance | 0.949 | 0.935 |
| 末次 entropy | 0.0073 | 0.0072 |

**停滞条件在训练中极少触发（< 0.1% 的环境步）**，惩罚信号稀疏，这是它几乎没有改变策略的另一个直接原因。dynstop 组的触发比例甚至略高于 control（数值上），差异在噪声范围内。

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
4. **局限**：单训练种子（seed=0）；评估种子之间不是独立的训练复现；离线评估不是 Isaac 物理或真实 ROS2；离线阈值 1 m 与 Isaac 0.5 m 不同；trace 仅覆盖部分回合，没有统计“停滞帧占比”；probe 中的 `static_and_dynamic` 停滞线索未做回合级验证；多重比较未校正。
5. **建议的下一步**：（a）多训练种子（≥3）重复 control / dynstop；（b）在能复现停滞的更难场景（更密的动态横穿、对 original_final 做针对性测试）上做消融，因为它在静态 / 混合场景表现更差，可能有可修复的问题；（c）给评估器增加“动态障碍 1.2 m 内低速帧占比”指标，直接度量目标行为；（d）对 probe 的 `static_and_dynamic` 做逐帧 rollout 追踪；（e）尝试更大的惩罚系数或更长续训。

## 9. 复现

```bash
cd isaac-training
# 完整流程：训练前评估 -> 烟雾测试 -> control -> dynstop -> 训练后评估 + holdout
bash run_reward_ablation.sh                      # 后台运行，日志在 runs/<name>/logs
# 复用已有训练前评估
NAVRL_PRE_EVAL=<已有 pre_eval 目录> NAVRL_ABLATION_RUN_NAME=<新名字> bash run_reward_ablation.sh
bash run_isaac_ablation_validation.sh            # Isaac 物理验证
bash run_extended_evaluators.sh                  # 探针 / 单机 / 多机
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
7. 结论、局限、下一步。
8. 踩坑：OmniDrones 类名注册冲突（第 5 节）。
