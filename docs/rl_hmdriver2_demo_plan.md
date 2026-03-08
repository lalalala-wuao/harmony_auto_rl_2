# 基于 hmdriver2 的鸿蒙单应用 GUI 强化学习游走方案（面向快速 Demo）

> 目标：在**没有离线数据**、时间紧张的条件下，尽快跑出一个“能在单应用内稳定探索”的强化学习 Demo，后续可用于加密流量标签数据集自动化采集前的 UI 自动游走模块。

## 1. 问题建模（先做可跑通，再做最优）

把单应用自动游走建模为 MDP：

- **状态** `s_t`：当前页面 UI 树 + 基础运行上下文（包名、activity/page、滚动位置、最近动作历史）。
- **动作** `a_t`：在当前可交互控件集合上执行点击/长按/输入/滑动/返回等。
- **转移**：由 HarmonyOS 应用自身逻辑决定。
- **奖励** `r_t`：以“新状态覆盖 + 新事件覆盖 + 死循环惩罚 + 崩溃惩罚”为核心。

为保证短期可收敛，建议优先采用：
1) **动作价值学习（DQN 系）**做离散动作选择；
2) **覆盖驱动奖励**代替任务型稀疏奖励；
3) **分层状态编码**（轻量图特征 + 哈希特征），避免直接喂上万行 JSON。

## 2. 与论文 *Deeply Reinforcing Android GUI Testing with Deep Reinforcement Learning* 的对齐与增强

该类工作核心思想是：
- 把 GUI 测试视为序列决策问题；
- 奖励偏向“覆盖新页面/新控件/新转移”；
- 通过深度模型学习“下一步点哪里”优于纯随机/规则。

结合你场景（HarmonyOS + hmdriver2），建议做三点增强：

1. **控件级动作掩码（Action Mask）**：
   - 只在当前可见且可交互节点上采样动作；
   - 大幅降低无效动作空间，提升样本效率。

2. **双通道状态表示（结构 + 语义）**：
   - 结构通道：UI 树拓扑统计、深度分布、可点击节点分布；
   - 语义通道：文本/资源ID/类型的哈希 embedding；
   - 两者拼接输入 Q 网络。

3. **新颖性驱动奖励（Count-based / RND-lite）**：
   - 对“状态签名”做计数；
   - 首次到达或低频访问状态给予额外奖励；
   - 对连续重复状态给予惩罚，快速跳出循环。

## 3. 关键难点：`dump_hierarchy()` 超大 JSON 如何转成稳定 state

你担心的点非常关键：直接把完整 JSON 喂模型，不仅昂贵且不稳定。建议用“**三层压缩**”。

### 3.1 第 1 层：节点过滤（从上万行降到几十~数百节点）

从原始树提取“候选交互节点集”：

- 保留：`clickable/checkable/longClickable/scrollable/editable/enabled/visible` 任一为真；
- 可选保留：含文本、content-desc、resource-id 的节点；
- 剔除：不可见、宽高过小（如 `< 8px`）或明显容器噪声节点。

输出 `N` 个候选节点（建议 `N<=128`，超出按启发式截断：屏内优先、中心区优先、信息量高优先）。

### 3.2 第 2 层：每个节点做固定维度编码

对每个节点构建向量 `f_i`（例：48~128 维）：

- 几何特征：`x,y,w,h,area,aspect,center_dist`（归一化）；
- 类型特征：class/type one-hot 或哈希桶；
- 状态特征：clickable、enabled、focused、selected 等 bit；
- 文本语义：对 text/resource-id/content-desc 做字符 n-gram hashing（如 64 维）；
- 层级特征：depth、sibling_index、children_count。

### 3.3 第 3 层：集合聚合成页面级 state（顺序无关）

因为节点顺序会抖动，不建议 RNN 按序读。用以下任一稳定聚合：

- **DeepSets**：`state = MLP(sum(phi(f_i)))`；
- **Top-K + Pooling**：按重要度取前 K 节点，做 mean/max pooling；
- **轻量 GNN（可后续再上）**：需要更多算力，不适合第一版 demo。

最终状态向量建议：

`S_t = [page_signature_embed, pooled_node_embed, action_history_embed, meta_features]`

其中 `page_signature` 可用 SimHash/MinHash（基于节点类型+文本哈希+几何网格），用于奖励计数与去重。

## 4. 动作空间设计（必须收敛友好）

把动作拆成两级：

- **一级动作类型**：`CLICK`, `LONG_CLICK`, `INPUT`, `SWIPE_UP`, `SWIPE_DOWN`, `BACK`, `WAIT`。
- **二级目标节点**：仅对需要节点的动作（click/input）选择目标节点索引。

实现上可先简化为“平铺离散动作”：

`A = {global_actions} ∪ {CLICK(node_i)} ∪ {INPUT(node_i, template_j)}`

并对非法动作加 mask（例如节点不可输入就屏蔽 `INPUT`）。

## 5. 奖励函数（无离线数据时决定成败）

推荐可直接落地的奖励：

`r_t = r_new_state + r_new_edge + r_widget + r_progress - r_repeat - r_invalid - r_crash`

- `r_new_state`：首次到达页面签名 +1.0；
- `r_new_edge`：首次出现状态转移 `(sig_t, a_t, sig_t+1)` +0.3；
- `r_widget`：首次交互某 widget 签名 +0.2；
- `r_progress`：触发新弹窗/新列表区块 +0.1（可选）；
- `r_repeat`：连续 K 次签名不变，每次 -0.2；
- `r_invalid`：动作执行失败/控件失效 -0.1；
- `r_crash`：应用崩溃 -2.0 并结束 episode。

为了“短时间可见效果”，奖励权重宁可偏探索，不要偏保守。

## 6. 训练算法建议（按 Demo 优先级）

### Phase A（1~3 天）：Masked Double DQN + Prioritized Replay

- 网络：MLP( state_dim -> 256 -> 256 -> |A| )；
- 技巧：Double DQN、目标网络软更新、PER、n-step(3)；
- 探索：epsilon-greedy（从 1.0 衰减到 0.1）。

这是最稳、工程复杂度最低的选择。

### Phase B（可选增强）：Bootstrapped DQN / NoisyNet

当你发现探索停滞，再加不确定性探索增强。

### 为什么不先上 PPO？

你的动作包含“离散节点选择 + 动作掩码”，DQN 工程上更直接。PPO 更适合连续控制或有成熟并行环境时再上。

## 7. 没有离线数据，如何快速起飞（核心）

你可以用“**在线自举 + 经验混合**”在短时间出 demo：

1. **Warm-up（非学习）**：
   - 前 2k~5k steps 用启发式策略采样（随机 + 覆盖优先 + back 防卡死）；
   - 把转移存入 replay buffer。

2. **Online RL（边采边学）**：
   - 每步采样后立刻训练 1~4 个 gradient steps；
   - 维持 replay 里“新颖状态样本”占比。

3. **混合行为策略**：
   - `pi = 0.6 * RL + 0.4 * 启发式`（前期）；
   - 逐步提升 RL 比例到 0.9。

4. **早停指标**（6~12 小时内能看结果）：
   - 独立页面签名数曲线；
   - 独立控件交互数曲线；
   - 30 分钟内崩溃率。

## 8. hmdriver2 工程落地建议

### 8.1 环境包装（Gym-style）

实现 `HarmonyGUIEnv`：

- `reset()`：冷启动 app，清理弹窗状态；
- `step(action)`：执行 hmdriver2 操作并返回 `(next_state, reward, done, info)`；
- `observe()`：调用 `d.dump_hierarchy()` + 轻量元信息采集；
- `done` 条件：崩溃、卡死超时、达到 step 上限。

### 8.2 关键缓存与去重

- 对 UI 树做 canonicalization（字段排序、噪声字段去除）；
- 计算 `state_signature`，作为：
  - 新颖奖励的 key；
  - 去重日志 key；
  - 恢复现场对比 key。

### 8.3 稳定性防护

- 每次操作后短等待 + 最长超时；
- 控件失效自动重抓树；
- 周期性执行 `BACK` 逃逸策略（防陷入深层页）。

## 9. Demo 最小可行版本（MVP）清单

**目标：1 周内出可展示结果。**

- Day 1: `Env + StateEncoder + HeuristicExplorer` 跑通；
- Day 2: `ReplayBuffer + Rewarder + SignatureCounter`；
- Day 3: `Masked Double DQN` 接入训练；
- Day 4: 超参数扫描（3 组）；
- Day 5: 在 1~2 个鸿蒙应用上做 3 次重复实验；
- Day 6-7: 结果整理（覆盖曲线、典型游走轨迹、失败案例）。

## 10. 建议超参数（可直接用）

- replay size: 100k
- batch size: 64
- learning rate: 1e-4
- gamma: 0.99
- target update: 每 1000 steps
- PER alpha/beta: 0.6 / 0.4->1.0
- epsilon: 1.0 -> 0.1 (前 50k steps)
- max episode steps: 80~150（按 app 复杂度）

## 11. 评估与论文支撑建议

你后续写论文/报告建议对比：

- 随机策略 Random；
- 规则策略（BFS/DFS + 可点击优先）；
- 你的 RL 策略（DQN-based）。

指标：

- 页面覆盖数（unique signatures）；
- 转移覆盖数（unique edges）；
- 事件覆盖数（unique widget-action pairs）；
- 单位时间探索效率（coverage/min）；
- 崩溃发现率（如后续纳入稳定性测试）。

## 12. 你当前阶段最重要的决策

1. **先不要追求“语义很强的大模型编码”**，先把 state 压缩稳定化；
2. **奖励先强探索**，保证 demo 在短时间看到覆盖增长；
3. **先单 app 跑通闭环**（采集->训练->回放评估），再扩展多 app；
4. **保留完整轨迹日志**，后续可反向构建离线数据集做 Offline RL。

---

如果你愿意，下一步我可以直接给你一个“可运行的最小代码骨架设计”（env.py / encoder.py / agent.py / trainer.py / reward.py 的接口与伪代码），让你按模块直接开工。
