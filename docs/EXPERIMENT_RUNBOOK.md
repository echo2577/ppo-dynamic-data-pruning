# PPO 动态数据剪枝实验操作指南（单卡并行 + 跑完自动上传版）

本指南专为**单张 GPU** 设计：所有可并发的实验均按**单卡 2–3 进程波次并行**编排以最大化 GPU 利用率，每段流程末尾自动执行汇总出图并上传至 **SwanLab** 与 **魔搭 ModelScope**。默认**先跑 1 个种子（`seed=42`）**，确认结果后按第 4 节一键补跑 3 种子。

> **挂机建议**：在云服务器上请先开 `tmux new -s exp` 再粘贴执行，防止 SSH 断线；如需跑完自动关机省费（如 AutoDL），在每段脚本最后一条上传命令后追加 `&& shutdown -h now`。

---

## 0. 省钱开机流程：先无卡配环境与数据，再切有卡开跑

`configs/default.yaml` 默认 `device: "auto"`，无卡走 CPU，切有卡后自动启用 CUDA + AMP 混合精度，全程无需改配置。

### 0.1 无卡模式开机（装依赖 + 下数据 + 预生成划分 + 自检）
```bash
# 1. 安装训练与上传依赖
pip install -r requirements.txt
pip install swanlab modelscope

# 2. 下载 CIFAR-10 / CIFAR-100 并预先生成固定数据划分清单
python scripts/run_experiment.py --config configs/cifar10.yaml prepare_splits --condition clean --seed 42
python scripts/run_experiment.py --config configs/cifar10.yaml prepare_splits --condition noise_10 --seed 42
python scripts/run_experiment.py --config configs/cifar10.yaml prepare_splits --condition noise_20 --seed 42
python scripts/run_experiment.py --config configs/cifar100.yaml prepare_splits --condition clean --seed 42

# 3. 解压 Tiny-ImageNet 到 data/tiny-imagenet-200/ 并生成划分清单
mkdir -p data
unzip -q tiny-imagenet-200.zip -d data/
python scripts/run_experiment.py --config configs/tiny_imagenet.yaml prepare_splits --condition clean --seed 42

# 4. 运行离线冒烟与一致性自检（只读写 outputs_smoke/，不影响 outputs/）
python scripts/verify_pipeline.py
```
看到 `ALL VERIFICATION CHECKS PASSED!` 后，**关机切换为有卡模式开机**。
> 请确保代码、`data/`、`outputs/` 都在持久化数据盘（如 `/root/autodl-tmp/`），且不要在无卡模式下跑 `warmup / train_ppo / eval_method`。

### 0.2 有卡模式开机（检查 GPU + 设置上传 Token）
```bash
# 确认 GPU 可用
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

# 设置上传 Token（跑完实验后自动上传，避免最后一步报错）
export SWANLAB_API_KEY="替换成你的SwanLab_API_Key"
export MODELSCOPE_API_TOKEN="替换成你的ModelScope_Token"
mkdir -p logs
```
> 若只需上传其中一个平台，把下面各段脚本末尾 `publish_results.py` 里不需要的参数删掉即可（魔搭默认仓库为 `R23echo/ppo-data-pruning`）。

---

## 1. 单卡执行策略：核心计时实验独占，其余实验并发提速

为了同时保证**论文计时/达标时间严谨公平**和**最大化 GPU 利用率**：

1. **A 类（单卡单进程独占，保计时公平）**：**实验 5（决策间隔）**、**CIFAR-10 & Tiny-ImageNet 实验 1（50% 主比较 + 共享预热）**。这批直接决定部署耗时、冷启动成本、达标时间（实验 3）和回本门槛 `M`，必须独占 GPU 跑。
2. **B 类（单卡 2–3 进程并行，压总时长）**：**实验 2（补 30% & 70%）**、**实验 4（消融）**、**实验 6（标签噪声）**、**实验 7（CIFAR-100）**、**全部选做实验**及 **3 种子补跑**。这批核心看准确率、配对差与鲁棒性，并发零影响（CIFAR 3 进程/波，Tiny-ImageNet 2 进程/波，统一 `OMP_NUM_THREADS=2`）。
3. **防冲突规则**：同 `(dataset, condition, seed)` 先跑完 1 次 `warmup` 再并行；并行调用 `run_suite.py` 一律加 `--no-analyze`，全部 `wait` 后再单进程执行 `analyze` + `publish_results.py`。

---

## 2. 必做实验（A 类独占保计时 + B 类单卡并行 + 跑完自动上传，默认 `seed=42`）

### 2.1 实验 5：决策间隔预实验（A 类：单卡独占串行，保证冷启动计时干净）
```bash
set -e
# 依次比较间隔 1 / 3 / 5；选中的间隔权重与真实独占耗时会被实验 1 自动复用、不重训
python scripts/run_suite.py --exp interval_sweep --dataset cifar10 --no-analyze

cat outputs/dev/interval_sweep/cifar10/sweep_seed42.json
```
若改用其他间隔（默认 5），修改 `configs/default.yaml` 的 `training.decision_interval` 与 `proxy.decision_interval` 后继续。

---

### 2.2 实验 1 & 3：CIFAR-10 50% 主比较与达标时间（A 类：单卡独占串行 + 自动上传）
```bash
set -e
# 单卡独占跑完 7 种方法（自动共享 1 次预热、复用实验 5 的 PPO 权重，并生成汇总表与达标时间图）
python scripts/run_suite.py --exp main_50 --dataset cifar10

# 自动上传到 SwanLab + 魔搭 ModelScope
python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments
```

---

### 2.3 实验 2（CIFAR-10 补 30% & 70%）+ 实验 4（冗余与覆盖消融）（3 进程并行 + 自动上传）
```bash
set -e
# 第 1 波（3 进程）：30% PPO + 70% PPO + 实验 4 消融（复用干净共享预热）
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml train_ppo --budget 0.30 --seed 42 > logs/c10_b30_train_ppo.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml train_ppo --budget 0.70 --seed 42 > logs/c10_b70_train_ppo.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp ablation_redundancy --dataset cifar10 --no-analyze > logs/c10_ablation.log 2>&1 &
wait

# 第 2 波（3 进程）：30% 前 3 个方法
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method full_budget --budget 0.30 --seed 42 > logs/c10_b30_full_budget.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method random_static --budget 0.30 --seed 42 > logs/c10_b30_rand_static.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method random_dynamic --budget 0.30 --seed 42 > logs/c10_b30_rand_dyn.log 2>&1 &
wait

# 第 3 波（3 进程）：30% 后 3 个方法
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method el2n_static --budget 0.30 --seed 42 > logs/c10_b30_el2n.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method fixed_multiscore --budget 0.30 --seed 42 > logs/c10_b30_fixed.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method ppo_dynamic --budget 0.30 --seed 42 > logs/c10_b30_ppo.log 2>&1 &
wait

# 第 4 波（3 进程）：70% 前 3 个方法
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method full_budget --budget 0.70 --seed 42 > logs/c10_b70_full_budget.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method random_static --budget 0.70 --seed 42 > logs/c10_b70_rand_static.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method random_dynamic --budget 0.70 --seed 42 > logs/c10_b70_rand_dyn.log 2>&1 &
wait

# 第 5 波（3 进程）：70% 后 3 个方法
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method el2n_static --budget 0.70 --seed 42 > logs/c10_b70_el2n.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method fixed_multiscore --budget 0.70 --seed 42 > logs/c10_b70_fixed.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml eval_method --method ppo_dynamic --budget 0.70 --seed 42 > logs/c10_b70_ppo.log 2>&1 &
wait

python scripts/run_experiment.py analyze
python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments
```

---

### 2.4 实验 6（CIFAR-10 10% & 20% 标签噪声）+ 实验 7（CIFAR-100）（3 进程并行 + 自动上传）
```bash
set -e
# 第 1 波（3 进程）：各自生成独立共享预热（noise_10 / noise_20 / cifar100）
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml warmup --condition noise_10 --seed 42 > logs/c10_w_n10.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml warmup --condition noise_20 --seed 42 > logs/c10_w_n20.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar100.yaml warmup --condition clean --seed 42 > logs/c100_w.log 2>&1 &
wait

# 第 2 波（3 进程）：噪声 10%/20% 复用干净 PPO，与 CIFAR-100 并行跑完（均带 --no-analyze）
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp label_noise --dataset cifar10 --no-analyze > logs/c10_noise.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp cifar100 --no-analyze > logs/c100.log 2>&1 &
wait

python scripts/run_experiment.py analyze
python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments
```

---

### 2.5 Tiny-ImageNet：实验 1 & 3 独占跑完 + 实验 2 两进程并行补 30% & 70%（+ 自动上传）
```bash
set -e
# 1. 实验 1 & 3（A 类：单卡独占串行，保证 Tiny-ImageNet 主表部署耗时、冷启动成本与达标时间干净）
python scripts/run_suite.py --exp main_50 --dataset tiny_imagenet

# 2. 实验 2 补 30% & 70%（B 类：共享预热已落盘，单卡 2 进程并行提速）
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/tiny_imagenet.yaml train_ppo --budget 0.30 --seed 42 > logs/tiny_b30_train_ppo.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/tiny_imagenet.yaml train_ppo --budget 0.70 --seed 42 > logs/tiny_b70_train_ppo.log 2>&1 &
wait

for m in full_budget random_static random_dynamic el2n_static fixed_multiscore ppo_dynamic; do
  OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/tiny_imagenet.yaml eval_method --method $m --budget 0.30 --seed 42 > logs/tiny_b30_$m.log 2>&1 &
  OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/tiny_imagenet.yaml eval_method --method $m --budget 0.70 --seed 42 > logs/tiny_b70_$m.log 2>&1 &
  wait
done

python scripts/run_experiment.py analyze
python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments
```

---

## 3. 选做实验（单卡并行 + 自动上传，按剩余时间执行）

```bash
set -e
# 先为重复数据池生成共享预热（与 State 消融、跨数据集迁移互不冲突，可 3 进程并行）
OMP_NUM_THREADS=2 python scripts/run_experiment.py --config configs/cifar10.yaml warmup --condition duplicate --seed 42 > logs/c10_w_dup.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp opt_state_ablation --dataset cifar10 --no-analyze > logs/opt_state.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp opt_cross_dataset --no-analyze > logs/opt_cross.log 2>&1 &
wait

# 重复数据预热完成后，并行跑重复数据实验 + Global Top-K（均自动复用已有权重与结果）
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp opt_duplicate --dataset cifar10 --no-analyze > logs/opt_dup.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp opt_global_topk --dataset cifar10 --no-analyze > logs/opt_gtopk.log 2>&1 &
wait

python scripts/run_experiment.py analyze
python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments
```

---

## 4. 切换到正式 3 种子（`42 43 44`）

确认 `seed=42` 曲线正常后，用单卡 2 进程并行补跑 `seed=43` 和 `seed=44`（不同种子目录 100% 隔离，`seed=42` 自动复用跳过），结束后统一汇总并上传：

```bash
set -e
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp all_mandatory --seeds 43 --no-analyze > logs/all_seed43.log 2>&1 &
OMP_NUM_THREADS=2 python scripts/run_suite.py --exp all_mandatory --seeds 44 --no-analyze > logs/all_seed44.log 2>&1 &
wait

python scripts/run_experiment.py analyze
python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments
```

---

## 5. 常用运维速查

| 场景 | 命令 / 做法 |
|---|---|
| **实时看并发进度与显存** | `watch -n 2 nvidia-smi` / `tail -f logs/c10_b50_ppo.log` |
| **单独补上传（可切无卡模式执行）** | `python scripts/publish_results.py --output-root outputs --swanlab-project ppo-data-pruning --modelscope-repo R23echo/ppo-data-pruning --modelscope-prefix experiments` |
| **只传 SwanLab / 只传魔搭** | 只保留 `--swanlab-project ...` 或只保留 `--modelscope-repo ...` 即可 |
| **短程试跑与正式跑隔离** | 传 `--output-root outputs_dev` |
| **改配置重跑 / 强制重跑** | 改配置会自动触发指纹失效重算；配置未改但需强制重跑时加 `--force` |
