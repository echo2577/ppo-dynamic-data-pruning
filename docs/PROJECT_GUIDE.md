# PPO 动态数据剪枝项目代码与运行说明文档

本文档对应实验计划 [final_experiment_plan.md](../plans/final_experiment_plan.md)，说明本项目的**分层代码架构**、**当前默认配置（先跑 1 次）**、**权重与缓存复用机制**、**运行命令**以及**未来运行后的完整产出文件路径与格式**。

---

## 1. 项目总览与计划对齐

本项目实现了一个**两段式、基于 PPO 的动态数据剪枝系统**：

1. **阶段一（PPO 策略学习）**：在多个重新初始化的轻量代理分类器（`ProxyCNN`）短训练过程（episode）上，根据固定训练池探针子集测得的 3 维全局状态 `state = [epoch_ratio, loss_improvement, class_loss_spread]`，由 Actor 输出 3 维高斯动作（末尾补 `0` 做 `softmax` 得到 4 项样本指标权重 `[EL2N, Entropy, Age, LowRedundancy]`），通过控制验证集 `ctrl_val` 的交叉熵下降量计算 `reward`，按 episode 边界安全的 GAE + PPO-Clip 更新策略。**仅在 PPO 完成至少一次参数更新（`update_idx >= 1`，含末尾余量更新）后**，冻结候选策略并在独立、固定种子的代理评估 episode 上测 `model_val` 精度，据此选出并保存 `ppo_best.pt`（记录对应的 `update_idx` 与 `transitions_seen`）。
2. **阶段二（冻结 PPO 正式评估）**：**冻结 PPO 参数**，在新初始化的 `ResNet-18` 上运行完整训练与评估（停算 `ctrl_val` reward），与 6 种对照基线（`Full Reference`、`Full Budget`、`Random Static`、`Random Dynamic`、`EL2N Static`、`Fixed Multi-score Dynamic`）在统一累计训练样本预算与独立测试集上进行配对比较，并核算**部署成本**、**冷启动成本**、**达标时间**与**复用回本门槛 M**。

---

## 2. 分层代码架构

代码严格按职责分层解耦，每一层只依赖下层接口：

```text
campus_lab/
├── configs/                          # 【配置层】基础默认配置 + 各数据集配置 + 冒烟测试配置
│   ├── default.yaml                  # 全局默认参数（当前默认 seeds: [42]，即只跑 1 次）
│   ├── cifar10.yaml                  # CIFAR-10 主实验配置 (45k / 2.5k / 2.5k / 10k)
│   ├── tiny_imagenet.yaml            # Tiny-ImageNet 主实验配置 (90k / 5k / 5k / 10k)
│   ├── cifar100.yaml                 # CIFAR-100 必做补充验证配置
│   └── smoke_test.yaml               # 合成小数据快速冒烟验证配置（CPU 几十秒跑完）
│
├── src/
│   ├── utils/                        # 【基础设施层】配置、随机种子、路径、日志与指标
│   │   ├── config.py                 # YAML 加载、递归合并、设备与 AMP 自动解析
│   │   ├── seed.py                   # 独立记录 classifier/selection/ppo 种子 + 完整 RNG 状态保存恢复
│   │   ├── paths.py                  # 全局确定性路径管理器（决定所有缓存、权重、日志的读写路径）
│   │   ├── logging_utils.py          # JSON/JSONL 写入、分阶段计时器 PhaseTimer、双口径成本 CostReport
│   │   └── metrics.py                # Top-1 Accuracy、Macro-F1、多种子统计与回本复用次数 M
│   │
│   ├── data/                         # 【数据层】分层划分、ID 追踪、噪声/重复构造与 DataLoader
│   │   ├── splits.py                 # 四划分清单生成与持久化、固定 state_probe ID、10%/20% 标签噪声、重复池
│   │   └── datasets.py               # IndexedPoolDataset (img, label, sample_id, source_id) 及各数据集加载器
│   │
│   ├── models/                       # 【模型层】分类器主干（均提供 forward_features 提取特征）
│   │   ├── resnet.py                 # 适配 32×32 (CIFAR) 与 64×64 (Tiny-ImageNet) 的 ResNet-18
│   │   ├── proxy_cnn.py              # PPO 代理训练用轻量 4 块 CNN
│   │   └── factory.py                # 统一模型工厂 build_model(arch, num_classes, input_size)
│   │
│   ├── scoring/                      # 【样本评分层】四项指标缓存、部分刷新、低冗余与类内聚类
│   │   ├── features.py               # 预热后特征提取、同类抽样近邻低冗余分、类内 K-Means 聚类建簇
│   │   └── cache.py                  # ScoreCache：EL2N/熵/观测年龄/低冗余、固定顺序部分刷新、类内百分位归一化
│   │
│   ├── selection/                    # 【选样与预算层】精确预算记账与配额选样
│   │   ├── budget.py                 # BudgetTracker：预热扣减、每周期名额规划（末轮消化余数）、前向次数统计
│   │   └── selector.py               # 最大余数法类/簇配额、90%高分+10%探索、Global Top-K、Random/EL2N 基线选样
│   │
│   ├── ppo/                          # 【强化学习层】状态提取、经验缓存与 PPO-Clip 智能体
│   │   ├── state.py                  # StateExtractor（固定探针 3 维状态）+ 随策略保存的 StateNormalizer
│   │   ├── buffer.py                 # RolloutBuffer：严格不跨 episode 的 GAE（区分 done 与 truncated）
│   │   └── agent.py                  # 2×128 Tanh Actor/Critic、独立优化器、softmax 权重映射、周期折算 gamma
│   │
│   ├── engine/                       # 【执行引擎层】共享预热、阶段一 PPO 学习、阶段二正式评估
│   │   ├── checkpoint.py             # 共享预热 checkpoint 的完整保存与恢复（含权重/优化器/调度器/Scaler/RNG）
│   │   ├── trainer.py                # 单轮训练/评估 + get_or_run_shared_warmup（自动检测并复用预热）
│   │   ├── ppo_trainer.py            # 阶段一：ProxyCNN 多 episode 收集经验、PPO 更新与最优策略保存
│   │   └── evaluator.py              # 阶段二：7 种方法 + 消融/噪声/重复/跨数据集正式训练、达标时间与测试报告
│   │
│   └── analysis/                     # 【汇总与可视化层】结果表与图表自动生成
│       ├── aggregate.py              # 扫描全部 summary.json，生成 CSV / Markdown 对比表与配对差值
│       └── plots.py                  # 自动绘制准确率-预算曲线与 50% 预算成本分解图
│
├── scripts/                          # 【入口脚本层】
│   ├── verify_pipeline.py            # 计划第 7 节全部一致性自检 + 端到端冒烟测试
│   ├── run_experiment.py             # 单阶段细粒度命令行入口（prepare_splits / warmup / train_ppo / eval_method 等）
│   └── run_suite.py                  # 一键运行 7 项必做实验与 4 项选做实验的编排脚本
│
├── requirements.txt
└── docs/
    └── PROJECT_GUIDE.md              # 本文档
```

---

## 3. 当前默认设置（先跑 1 次）与切换 3 次重复

- **当前默认配置**：`configs/default.yaml` 中已设置为：
  ```yaml
  seeds:
    classifier_seeds: [42]   # 默认先只跑 1 个种子，验证全流程与曲线
  ```
  - 对应自动派生 `selection_seed = 1042`、`ppo_seed = 2042`（三类种子独立记录在每个 `summary.json` 中）。
- **后续开启完整 3 种子配对实验**（无需改代码，二选一）：
  1. 命令行直接传参：`python scripts/run_suite.py --exp main_50 --dataset cifar10 --seeds 42 43 44`
  2. 或将 `configs/default.yaml` 中的 `classifier_seeds` 改为 `[42, 43, 44]`。

---

## 4. 权重、缓存与结果复用机制（省算力、严记账）

系统通过 `src/utils/paths.py` 的确定性路径规则与 `src/utils/config.py` 的 **SHA-256 配置指纹校验（`fingerprint`）**，在以下 4 个环节安全复用已有产物（均由 `configs/default.yaml` 中的 `reuse.*` 开关控制，默认全开）。**只要影响该环节的关键超参发生变化（如总轮数、批大小、调度器、聚类数、PPO 超参等），指纹不匹配时系统会自动判定缓存失效并重新计算，不会静默沿用旧权重或旧成绩。**

| 复用类型 | 复用触发键与指纹校验 | 哪些方法/实验受益 | 成本记账口径（严格按计划第 4 节） |
|---|---|---|---|
| **1. 共享预热权重 + 初始特征/簇/分数缓存** | 路径按 `(dataset, condition, arch, seed, warmup_epochs, lr)`，复用前校验 `warmup_meta.json` 中的完整配置指纹 | `full_ref`、`full_budget`、`random_dynamic`、`fixed_multiscore`、`ppo_dynamic` 直接从同一份预热 checkpoint 恢复；`el2n_static` 直接读取该预热模型的 EL2N 分数再从零训新 ResNet-18 | 实际租卡耗时 `actual_wall_time_sec` 只记一次；但每个方法在验证曲线、达标时间与最终汇总中的独立部署成本 `deploy_time_sec` 与 `total_method_train_samples` 采用完全统一口径，**均各自计入一次完整预热耗时与样本次数，不随是否命中缓存而漂移** |
| **2. 冻结 PPO 策略权重 (`ppo_best.pt`)** | 路径按 `(dataset, budget, variant, interval, ppo_seed)`，复用前校验配置指纹且要求 `best_update_idx >= 1` | ① **实验 6 标签噪声（10%/20%）** 自动复用干净 CIFAR-10 同种子的冻结 PPO；② **选做重复数据实验** 自动复用干净 CIFAR-10 冻结 PPO；③ **选做跨数据集实验** 直接把 CIFAR-10 50% 冻结 PPO 用于 CIFAR-100 | 源策略的一次性学习耗时 `ppo_train_time_sec` 随元数据自动关联并写入冷启动成本 `cold_start_time_sec` |
| **3. 固定数据划分清单 (`*.json`)** | 路径按 `(dataset, condition, seed)`，复用前校验划分指纹 | 同数据集所有方法共用完全一致的 `train_pool / ctrl_val / model_val / state_probe_ids` 与噪声/重复清单 | 零重复划分，保证配对比较严格公平 |
| **4. 已完成实验断点续跑 (`summary.json`)** | 路径按 `(dataset, condition, budget, method_tag, seed)`，复用前校验完整运行指纹 | **实验 2 多预算** 自动跳过已跑完的 50% 和 `full_ref`；**实验 3 达标时间** 直接复用已有日志，新增训练为 0 | 套件入口 `run_suite.py` 与细粒度入口 `run_experiment.py` 均支持传入 `--force` 强制重跑 |

---

## 5. 快速上手与常用运行命令

### 5.1 安装依赖与环境自检
```powershell
pip install -r requirements.txt
python scripts/verify_pipeline.py
```
`verify_pipeline.py` 会**先清空并重建 `outputs_smoke/` 目录**（请注意不会影响正式 `outputs/`），随后自动完成：四划分严格隔离校验、选样无重复 ID 与预算精确对齐校验、PPO 旧动作 `ratio == 1.0` 校验、梯度隔离校验、episode 边界 GAE 校验、共享预热自动复用与配置指纹失效校验、回本复用次数严格省时校验、`ppo_best.pt` 必须已完成更新（`update_idx >= 1`）且经独立冻结评估校验、首次预热与缓存命中部署计时一致校验，以及完整的端到端合成数据冒烟测试。

### 5.2 数据集准备
- **CIFAR-10 / CIFAR-100**：首次运行时自动通过 `torchvision` 下载至 `data/`。
- **Tiny-ImageNet**：请将官方数据集解压至 `data/tiny-imagenet-200/`，确保包含 `wnids.txt`、`train/`、`val/images/` 和 `val/val_annotations.txt`。

### 5.3 使用套件脚本 `scripts/run_suite.py` 运行实验
```powershell
# 1. 实验 1：CIFAR-10 50% 固定预算主比较（7 种方法，默认 1 个种子，自动共享预热）
python scripts/run_suite.py --exp main_50 --dataset cifar10

# 2. 实验 2：CIFAR-10 多预算比较（补跑 30% 和 70%，自动复用 50% 与 Full Ref）
python scripts/run_suite.py --exp multi_budget --dataset cifar10

# 3. 实验 4：CIFAR-10 冗余与覆盖消融（关闭低冗余分与簇配额）
python scripts/run_suite.py --exp ablation_redundancy --dataset cifar10

# 4. 实验 5：代理环境决策间隔预实验（比较 1 / 3 / 5 轮）
python scripts/run_suite.py --exp interval_sweep --dataset cifar10

# 5. 实验 6：CIFAR-10 标签噪声 10% & 20%（自动复用干净数据的冻结 PPO 权重）
python scripts/run_suite.py --exp label_noise --dataset cifar10

# 6. 实验 7：CIFAR-100 必做补充验证
python scripts/run_suite.py --exp cifar100

# 7. Tiny-ImageNet 主实验（50% 或多预算）
python scripts/run_suite.py --exp main_50 --dataset tiny_imagenet
python scripts/run_suite.py --exp multi_budget --dataset tiny_imagenet

# 8. 选做实验（State 消融 / 重复数据 / Global Top-K / CIFAR-10->CIFAR-100 跨数据集迁移）
python scripts/run_suite.py --exp opt_state_ablation --dataset cifar10
python scripts/run_suite.py --exp opt_duplicate --dataset cifar10
python scripts/run_suite.py --exp opt_global_topk --dataset cifar10
python scripts/run_suite.py --exp opt_cross_dataset

# 9. 仅汇总已有结果并生成表格与图表
python scripts/run_suite.py --exp analyze
```

### 5.4 使用细粒度脚本 `scripts/run_experiment.py` 单步调试
```powershell
python scripts/run_experiment.py --config configs/cifar10.yaml prepare_splits --condition clean --seed 42
python scripts/run_experiment.py --config configs/cifar10.yaml warmup --condition clean --seed 42
python scripts/run_experiment.py --config configs/cifar10.yaml train_ppo --budget 0.50 --seed 42
python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method ppo_dynamic --budget 0.50 --seed 42
python scripts/run_experiment.py --config configs/cifar10.yaml analyze
```

---

## 6. 未来运行后的产出目录与文件路径说明

所有正式运行产物默认统一保存在项目根目录下的 `outputs/`（可通过 `configs/default.yaml` 的 `project.output_root` 或命令行 `--output-root` 修改；冒烟测试保存在 `outputs_smoke/`）。

```text
outputs/
├── splits/                                       # 【1】固定数据划分与噪声/重复清单（全方法共享）
│   ├── cifar10/
│   │   ├── clean_split.json                      # train_pool / ctrl_val / model_val 原始索引 + state_probe_pool_ids
│   │   ├── noise_10_seed42.json                  # 10% 标签噪声改标清单（含仅用于统计的 clean_labels 与 is_noisy）
│   │   ├── noise_20_seed42.json                  # 20% 标签噪声改标清单
│   │   └── duplicate_seed42.json                 # 选做重复数据清单（含 source_ids）
│   ├── tiny_imagenet/
│   │   └── clean_split.json
│   └── cifar100/
│       └── clean_split.json
│
├── warmups/                                      # 【2】共享预热权重与初始打分/特征/聚类缓存
│   └── <dataset>/<condition>/<arch>_w<W>_lr<LR>_seed<S>/
│       │   # 例: outputs/warmups/cifar10/clean/resnet18_w5_lr0p1_seed42/
│       ├── warmup_ckpt.pt                        # 模型权重与缓冲区、优化器、学习率调度器、AMP Scaler、RNG 状态
│       ├── warmup_cache.npz                      # 预热结束后的全池初始 EL2N、预测熵、age(=0)、低冗余分、簇 ID
│       └── warmup_meta.json                      # 预热样本次数、末轮预热前探针 anchor loss、各子阶段独立耗时
│
├── ppo_policies/                                 # 【3】阶段一训练好的 PPO 策略权重与学习日志
│   └── <dataset>/b<B>_<variant>_int<K>_seed<PPO_SEED>/
│       │   # 例: outputs/ppo_policies/cifar10/b50_standard_int5_seed2042/
│       ├── ppo_best.pt                           # 按代理 model_val 选出的最优冻结策略（含 Actor/Critic + StateNormalizer）
│       ├── ppo_final.pt                          # 最后一个 episode 结束时的策略 checkpoint
│       ├── ppo_updates.jsonl                     # 每次 PPO 更新的 actor_loss、critic_loss、entropy、clip_fraction、approx_kl
│       ├── ppo_episodes.jsonl                    # 每个代理 episode 的累积奖励、ctrl_val_acc、model_val_acc
│       └── ppo_train_summary.json                # PPO 总训练样本次数、前向次数、总耗时与 GPU 小时（用于冷启动成本）
│
├── dev/                                          # 【4】开发阶段预实验产出
│   └── interval_sweep/<dataset>/
│       ├── int1_seed2042/                        # 决策间隔 = 1 的代理学习产物
│       ├── int3_seed2042/                        # 决策间隔 = 3 的代理学习产物
│       ├── int5_seed2042/                        # 决策间隔 = 5 的代理学习产物
│       └── sweep_seed42.json                     # 三种间隔的奖励波动、经验数、更新次数、耗时与验证精度汇总
│
├── runs/                                         # 【5】阶段二所有正式分类器训练与评估产出
│   └── <dataset>/<condition>/b<B>/<method_tag>/seed<S>/
│       │   # 例: outputs/runs/cifar10/clean/b50/ppo_dynamic/seed42/
│       │   # 例: outputs/runs/cifar10/noise_10/b50/ppo_dynamic/seed42/
│       │   # 例: outputs/runs/cifar100/clean/b50/ppo_dynamic_from_cifar10/seed42/
│       ├── config.yaml                           # 该次运行锁定后的完整超参快照（保障完全可复现）
│       ├── train_log.jsonl                       # 每个 epoch 的训练损失与实际训练样本数
│       ├── eval_curve.jsonl                      # 每累计 1 遍全池样本数在 model_val 上的验证曲线（含部署/冷启动时间）
│       ├── selection_log.jsonl                   # 每个决策周期的 4 项权重、3 维 state、入选统计（噪声率/重复率）
│       ├── final_model.pt                        # 训练结束后的最终 ResNet-18 权重
│       └── summary.json                          # 单次运行的权威汇总（测试集 Acc/Macro-F1、实际预算、双口径成本、达标时间）
│
└── analysis/                                     # 【6】跨方法/跨预算自动汇总表与论文级图表
    ├── tables/
    │   ├── summary_table.csv                     # 全部已完成运行的均值/标准差、配对精度差、回本复用次数 M
    │   └── summary_report.md                     # 可直接阅读和粘贴进实验报告的 Markdown 汇总表
    └── figures/
        ├── acc_vs_budget_<dataset>.png           # 准确率随实际累计训练预算变化曲线
        ├── cost_breakdown_<dataset>_b50.png      # 50% 预算下各方法部署成本 vs 冷启动成本对比柱状图
        └── time_to_accuracy_<dataset>_b50.png    # 50% 预算下各方法达标时间（部署 vs 冷启动及达标率）对比图
```

---

## 7. 关键日志字段速查（`summary.json`）

每次正式运行的 `summary.json` 均包含以下结构化字段，方便直接用于答辩汇报与论文作图：

- **精度指标**：`test_accuracy`、`test_macro_f1`、`test_loss`、`best_model_val_acc`
- **达标时间（实验 3）**：`target_accuracy`、`reached_target`、`time_to_target_deploy_sec`、`time_to_target_cold_start_sec`、`time_to_target_epoch`、`time_to_target_samples`
- **预算明细（`budget`）**：`budget_ratio_target`、`actual_budget_ratio`、`actual_train_samples`、`extra_scoring_train_samples`、`total_method_train_samples`、`scoring_forward_passes`、`state_probe_forward_passes`、`unique_samples_seen`、`mean_cycle_retention_rate`
- **双口径成本（`cost`）**：`deploy_time_sec`、`deploy_gpu_hours`、`actual_wall_time_sec`、`ppo_train_time_sec`、`cold_start_time_sec`、`cold_start_gpu_hours`、`phase_breakdown_sec`
- **复用与溯源**：`fingerprint`、`warmup_reused`、`ppo_ckpt_path`、`ppo_ckpt_update_idx`、`stop_reason`、`seeds`（分别记录 `classifier_seed` / `selection_seed` / `ppo_seed`）
- **压力测试统计**：噪声条件附带 `noise_stats`（`total_noisy_train_uses`、`mean_cycle_noisy_selection_rate`）；重复数据条件附带 `duplicate_stats`（`mean_cycle_duplicate_ratio`、`unique_sources_seen_total`）。
