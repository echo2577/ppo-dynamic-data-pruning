# PPO 动态数据剪枝实验进度清单

> **使用方式**：你告诉我哪些实验已跑完（或贴终端/日志结果），我在这里对应打勾 `[x]` 并标注状态与结果，避免重复运行。
> **状态图例**：`[ ]` 未开始 · `[~]` 运行中 · `[x]` 已完成 · `[-]` 跳过/不跑

---

## 0. 前置准备（无卡模式）

- [x] 安装依赖（`requirements.txt` + `swanlab` + `modelscope`）
- [x] CIFAR-10 划分清单：`clean` / `noise_10` / `noise_20`（`seed=42`）
- [x] CIFAR-100 划分清单：`clean`（`seed=42`）
- [x] Tiny-ImageNet 解压至 `data/tiny-imagenet-200/` 并生成 `clean` 划分清单
- [x] 离线自检 `python scripts/verify_pipeline.py` 通过

---

## 1. 实验 5：决策间隔预实验（CIFAR-10，`seed=42`）
> **在做什么**：在代理小 CNN 环境中比较每 1、3、5 轮换一次图的奖励波动、经验条数、PPO 更新次数、耗时和验证精度，用于锁定正式实验的决策间隔 `decision_interval`。

- [ ] `train_ppo` @ 50%，`interval=1`
- [ ] `train_ppo` @ 50%，`interval=3`
- [ ] `train_ppo` @ 50%，`interval=5`（选中后直接被后续主实验复用）
- [ ] 锁定正式 `decision_interval`（当前默认：`5`）

---

## 2. 必做实验 — CIFAR-10（`seed=42`）

### 2.1 干净池共享预热
> **在做什么**：先用全量训练池把 ResNet-18 预热 5 轮并算好全池初始指标与类内聚类簇，后续同条件的各方法直接从这份权重继续，节省实际租卡时间。

- [ ] `warmup`（`cifar10 / clean / resnet18 / seed42`）

### 2.2 实验 1：50% 固定预算主比较 & 实验 3（达标时间）
> **在做什么**：实验 1 在相同 50% 累计训练样本预算下对比 PPO 与 6 种基线（含 100% 全量参考），验证 PPO 能否拿更高精度、以及动态调权是否优于固定权重和动态随机；实验 3 直接复用实验 1 的验证曲线日志，比较各方法首次达到目标准确率（90%）的部署与冷启动耗时。

- [ ] `train_ppo` @ 50%（若实验 5 选 `interval=5` 自动复用）
- [ ] `full_ref`（100%）
- [ ] `full_budget`（50%）
- [ ] `random_static`（50%）
- [ ] `random_dynamic`（50%）
- [ ] `el2n_static`（50%）
- [ ] `fixed_multiscore`（50%）
- [ ] `ppo_dynamic`（50%）
- [ ] 实验 3 达标时间汇总出图（复用实验 1 日志，0 新增训练）

### 2.3 实验 2：多预算补跑（30% & 70%）
> **在做什么**：在 30% 和 70% 两档预算上补跑 6 种同预算方法（复用 50% 与 100% 结果），画出准确率随累计预算变化的曲线，检验 PPO 的优势在不同压缩比例下是否稳定。

- [ ] `train_ppo` @ 30%
- [ ] 30% 全部 6 方法：`full_budget` / `random_static` / `random_dynamic` / `el2n_static` / `fixed_multiscore` / `ppo_dynamic`
- [ ] `train_ppo` @ 70%
- [ ] 70% 全部 6 方法：`full_budget` / `random_static` / `random_dynamic` / `el2n_static` / `fixed_multiscore` / `ppo_dynamic`

### 2.4 实验 4：冗余与覆盖消融（50%）
> **在做什么**：同时关掉低冗余评分和簇配额（仅保留类别配额和其余设置），重新训 PPO 并评估，用来检验「去冗余 + 簇覆盖」这组设计到底贡献了多少收益。

- [ ] `train_ppo`（`no_redundancy_cluster` @ 50%）
- [ ] `ppo_dynamic_no_redundancy_cluster`（50%）

### 2.5 实验 6：标签噪声（10% & 20%，复用干净池 50% 冻结 PPO）
> **在做什么**：把训练池 10% / 20% 的标签随机改成错误类别（验证与测试集保持干净），直接复用干净数据训好的冻结 PPO，检验算法在错标干扰下的鲁棒性及噪声样本入选占比。

- [ ] `noise_10` 共享预热
- [ ] `noise_10` 4 方法：`full_ref` / `random_dynamic` / `fixed_multiscore` / `ppo_dynamic`
- [ ] `noise_20` 共享预热
- [ ] `noise_20` 4 方法：`full_ref` / `random_dynamic` / `fixed_multiscore` / `ppo_dynamic`

---

## 3. 必做实验 — Tiny-ImageNet（`seed=42`）

### 3.1 干净池共享预热
> **在做什么**：在 Tiny-ImageNet（200 类、64×64）上对 ResNet-18 做一次全量预热并缓存初始指标与类内簇，供后续各方法共用。

- [ ] `warmup`（`tiny_imagenet / clean / resnet18 / seed42`）

### 3.2 实验 1：50% 固定预算主比较 & 实验 3（达标时间）
> **在做什么**：在更大规模、更多类别的 Tiny-ImageNet 主数据集上独立训练 PPO 并对比 7 种方法，验证同预算精度优势与达标成本收益是否依然成立。

- [ ] `train_ppo` @ 50%
- [ ] `full_ref`（100%）
- [ ] `full_budget`（50%）
- [ ] `random_static`（50%）
- [ ] `random_dynamic`（50%）
- [ ] `el2n_static`（50%）
- [ ] `fixed_multiscore`（50%）
- [ ] `ppo_dynamic`（50%）
- [ ] 实验 3 达标时间汇总出图（复用实验 1 日志）

### 3.3 实验 2：多预算补跑（30% & 70%）
> **在做什么**：补跑 Tiny-ImageNet 的 30% 和 70% 两档预算，绘制多预算准确率曲线，检验更复杂数据集上不同数据压缩率下的稳定性。

- [ ] `train_ppo` @ 30%
- [ ] 30% 全部 6 方法：`full_budget` / `random_static` / `random_dynamic` / `el2n_static` / `fixed_multiscore` / `ppo_dynamic`
- [ ] `train_ppo` @ 70%
- [ ] 70% 全部 6 方法：`full_budget` / `random_static` / `random_dynamic` / `el2n_static` / `fixed_multiscore` / `ppo_dynamic`

---

## 4. 必做实验 — CIFAR-100（实验 7，`seed=42`）
> **在做什么**：在 100 类的 CIFAR-100 上独立训练 PPO 并与全量参考、动态随机、固定权重对比，作为必做补充验证，检验同一套方法换到细粒度多类别数据集上能否学会选样。

- [ ] `warmup`（`cifar100 / clean / resnet18 / seed42`）
- [ ] `train_ppo` @ 50%（CIFAR-100 独立学习）
- [ ] `full_ref`（100%）
- [ ] `random_dynamic`（50%）
- [ ] `fixed_multiscore`（50%）
- [ ] `ppo_dynamic`（50%）

---

## 5. 选做实验（`seed=42`，按剩余时间）

- [ ] **State 消融**（`opt_state_ablation`）：只给 PPO 输入训练进度 `epoch_ratio`，检验额外测量 loss 改善量与类间 loss 方差值不值得。
- [ ] **重复数据**（`opt_duplicate`）：在 CIFAR-10 训练池混入 9,000 条同类副本（独立来源降至 36,000），复用干净 PPO，检查去冗余能力与重复样本占比。
- [ ] **Global Top-K 对照**（`opt_global_topk`）：在干净池与重复池上对比「全局按总分取 Top-K」与「类别+簇配额」，检验配额机制在重复数据下是否反而保留比例偏差。
- [ ] **冻结策略跨数据集**（`opt_cross_dataset`）：直接把 CIFAR-10 50% 训好的冻结 PPO 策略拿到 CIFAR-100 上用，检验策略能否零重训跨数据集迁移。
- [ ] **90% 预算档**（可选）：在多预算曲线上补充高保留率（90%）数据点。

---

## 6. 正式 3 种子补跑（`seed=43`、`seed=44`）
> **在做什么**：在确认单种子流程与结论后补跑另外两个随机种子，得到 3 次重复的均值、标准差和配对精度差，确保结论不是单次随机波动。

- [ ] `seed=43` 全部必做实验（`all_mandatory --seeds 43`）
- [ ] `seed=44` 全部必做实验（`all_mandatory --seeds 44`）

---

## 7. 汇总与上传归档

- [ ] `python scripts/run_experiment.py analyze`（生成 `outputs/analysis/tables/` 与 `figures/`）
- [ ] 上传 SwanLab（`--swanlab-project ppo-data-pruning`）
- [ ] 上传魔搭 ModelScope（`--modelscope-repo R23echo/ppo-data-pruning`）
