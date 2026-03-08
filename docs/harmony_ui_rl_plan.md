# 鸿蒙应用内 UI 自动游走：基于强化学习的可落地方案（面向快速 Demo）

## 1. 目标与约束
- 目标：在 **单个鸿蒙应用** 内，让 agent 自动游走、覆盖更多页面与控件交互路径，产出可用于“加密流量标签数据集自动化构建”的操作轨迹。
- 约束：
  - 仅依赖在线交互（无离线数据）。
  - 需要在短时间内拿到可演示结果（Demo-first）。
  - `hmdriver2` 的 `dump_hierarchy()` JSON 很大（上万行），需转成稳定、可学习状态。

## 2. 借鉴论文与核心改造方向
参考 *Deeply Reinforcing Android GUI Testing with Deep Reinforcement Learning* 的思想，可抽象为：
1) 从 GUI 树构建可学习状态；
2) 以可执行 UI 动作为 action；
3) 以“新颖性+覆盖率”为主奖励；
4) 通过深度 RL 学习策略。

针对鸿蒙 + hmdriver2 场景，建议做两层改造：
- **工程层**：先保证一个“稳定跑通”的轻量状态表示与动作空间，不追求最优。
- **算法层**：先上可稳定训练的 PPO（或 DQN 变体），再加内在奖励（RND/计数新颖性）。

## 3. 关键难点：超大 JSON 到稳定 state 的转换

### 3.1 设计原则
- **可压缩**：从万行树压到固定长度向量（例如 256~1024 维）。
- **可泛化**：不要过度绑定绝对坐标和动态文本。
- **可稳定**：同一页面小抖动（广告、时间、电量）不应导致 state 大幅变化。
- **可增量**：先规则特征，后续可升级成图神经网络。

### 3.2 推荐的状态流水线（Demo 版）
1. **树清洗（Tree Sanitization）**
   - 丢弃无关节点：`visible=false`、宽高为 0、系统状态栏等。
   - 文本脱敏：数字归一（如 `\d+ -> <NUM>`），超长文本截断。
   - 稳定字段优先：`resource-id/abilityName/class/clickable/enabled/bounds`。

2. **候选交互节点提取（Actionable Node Mining）**
   - 保留可交互节点：`clickable`、`longClickable`、`scrollable`、可输入组件。
   - 若候选过多（>N），按启发式截断：
     - 屏幕可见优先；
     - 更靠近中心优先；
     - 语义关键词优先（登录/下一步/同意/跳过等）。

3. **页面指纹（State Fingerprint）**
   - 对节点集合构造 hash 指纹：
     - `hash(结构骨架 + 关键属性桶化 + 文本token摘要)`。
   - 用于：去重、计数奖励、快速判断“是否新页面”。

4. **固定长度特征向量（最终 state）**
   - 全局统计特征（约 50~100 维）：
     - 节点总数、可交互节点数、scrollable 数、输入框数、弹窗特征等。
   - Top-K 节点特征（K=20~50）：
     - 每个节点编码 `[type one-hot, clickable, enabled, x,y,w,h归一化, text token id/hash]`。
   - 拼接后不足补零，超出截断，形成固定向量。

> 这套方案的优点是：实现快、稳定性好、无需离线预训练；缺点是表达能力有限，但足够支撑第一个有效 demo。

### 3.3 进阶版（第二阶段）
- 将 GUI 树视为图：节点=控件，边=父子/邻近关系。
- 用 GNN/Transformer 做编码，输出页面 embedding。
- 引入跨步对比学习约束，使同页不同抖动视图 embedding 接近。

## 4. 动作空间设计（避免组合爆炸）

建议离散动作模板 + 参数化：
1. `Tap(node_i)`：点击候选节点第 i 个（i in [1, K]）。
2. `Scroll(dir)`：上/下/左/右（先保留上/下即可）。
3. `Back()`：返回。
4. `Input(node_i, token_j)`：对输入框填入少量模板词（如 test、手机号样例）。
5. `Wait()`：等待页面加载（短延时）。

控制动作数建议：
- Demo 阶段每步 action 总数控制在 30~80 内，保证训练稳定。

## 5. 奖励函数（无网络激励时的“探索驱动”）

总奖励：
\[
R_t = w_1 R_{novel} + w_2 R_{coverage} + w_3 R_{valid} - w_4 R_{repeat} - w_5 R_{stuck}
\]

- `R_novel`：首次访问页面指纹 +1；重复访问按次数衰减。
- `R_coverage`：首次触发某控件/事件 +0.2；新 activity/ability +1。
- `R_valid`：动作导致状态变化（指纹变化）+0.1。
- `R_repeat`：连续在同一小循环中重复动作，负奖励。
- `R_stuck`：崩溃、卡死、超时，较大负奖励。

可选增强：
- 加 RND/伪计数作为内在奖励，提高稀疏场景探索能力。

## 6. 算法建议：先稳后强

### 6.1 Demo 首选：PPO + 规则状态编码
- 优点：实现成熟、对噪声鲁棒、在线采样可直接训练。
- 网络：2~3 层 MLP 即可（输入固定向量）。
- 训练：并行多个 env（同 app 多实例或串行快重置）。

### 6.2 备选：DQN（仅当动作非常离散且较小）
- 若 action 显著膨胀，DQN 学习会不稳。
- 若采用参数化动作，PPO/A2C 通常更自然。

## 7. 无离线数据下的冷启动策略（短时间出效果）

1. **Warm-start with Heuristics（关键）**
   - 前 1k~5k steps 用启发式策略采样：优先未点击节点、优先可滚动区域。
   - 同步收集轨迹并在线训练 PPO。

2. **混合策略执行**
   - `π = α * π_RL + (1-α) * π_heuristic`，α 从 0.2 线性升至 0.9。
   - 早期靠规则避免 agent 卡死。

3. **课程学习（Curriculum）**
   - 先限制在浅层页面（禁登录/支付等复杂流程）。
   - 再放开深层路径与输入动作。

4. **短周期评估指标**（每天都看）
   - unique 页面指纹数；
   - unique 可交互控件触达数；
   - 平均 episode 长度；
   - 卡死率/崩溃率。

## 8. 可直接落地的系统架构

- `env_harmony.py`
  - 封装 hmdriver2：`reset()/step(action)/get_obs()`。
- `state_encoder.py`
  - JSON 清洗、节点筛选、Top-K 编码、指纹计算。
- `action_mapper.py`
  - 策略输出 → 具体 hmdriver2 指令（tap/scroll/back/input）。
- `rewarder.py`
  - novelty/coverage/repeat/stuck 奖励计算。
- `train_ppo.py`
  - 在线训练循环、checkpoint、日志。
- `eval_runner.py`
  - 固定步长对比 random / heuristic / RL。

## 9. 一周 Demo 计划（现实可执行）

- Day 1：
  - 跑通 `reset/step`，记录原始树与动作日志。
- Day 2：
  - 完成 state encoder（规则版）+ 页面指纹。
- Day 3：
  - 完成奖励函数与 heuristic policy baseline。
- Day 4：
  - 接入 PPO，跑通训练与 checkpoint。
- Day 5：
  - 对比 random vs heuristic vs PPO（同预算步数）。
- Day 6：
  - 调参（奖励权重、Top-K、动作裁剪）。
- Day 7：
  - 录制 demo：覆盖路径可视化 + 指标曲线。

## 10. 参数初值（建议）
- Top-K 节点：`K=32`
- Episode 长度：`T=80~150`
- PPO：
  - learning rate: `3e-4`
  - gamma: `0.99`
  - gae_lambda: `0.95`
  - clip: `0.2`
  - entropy_coef: `0.01`（早期可到 0.02）
- 奖励权重：
  - `w1=1.0, w2=0.5, w3=0.2, w4=0.3, w5=1.0`

## 11. 你当前问题的直接回答

### Q1: `dump_hierarchy()` 超大 JSON 如何高效转 state？
- 不直接喂全树。采用“**清洗 + 候选交互节点 Top-K + 全局统计 + 指纹哈希**”四步法。
- 先做规则压缩得到固定向量，保证稳定与训练速度；后续再升级 GNN。

### Q2: 没有离线数据，如何短期做出有效 demo？
- 用 **heuristic warm start + 在线 PPO + 新颖性奖励**。
- 把目标从“学到最优策略”改为“在固定预算内显著超过 random baseline 的页面/控件覆盖”。

## 12. 风险与规避
- UI 动态噪声大：用文本脱敏、坐标桶化、指纹去噪。
- 动作空间过大：限制 K、先禁复杂输入。
- 奖励欺骗：加入 repeat penalty 与 stuck penalty。
- 训练不稳定：先从单机串行开始，确认 reward 单调后再并行。

---
如果你愿意，下一步我可以基于这个方案继续给出一个 **最小可运行代码骨架**（`env/state_encoder/rewarder/train_ppo` 四个文件的接口与伪代码），保证你 1~2 天内就能在鸿蒙真机/模拟器上跑出第一版曲线。
