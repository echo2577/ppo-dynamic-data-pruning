"""High-level experiment suite runner matching all mandatory & optional experiments in the plan.

Defaults to 1 seed (from configs/default.yaml -> [42]). Pass `--seeds 42 43 44` for full 3-seed runs.
Automatically reuses shared warmup checkpoints, frozen PPO policies, and completed runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.aggregate import aggregate_summaries
from src.analysis.plots import generate_all_plots
from src.data.datasets import load_dataset_bundle
from src.engine.evaluator import run_formal_method
from src.engine.ppo_trainer import train_ppo_policy
from src.utils.config import load_config, resolve_device
from src.utils.logging_utils import save_json
from src.utils.paths import PathManager
from src.utils.seed import derive_seeds


BUDGETED_METHODS = [
    "full_budget",
    "random_static",
    "random_dynamic",
    "el2n_static",
    "fixed_multiscore",
    "ppo_dynamic",
]
CORE_THREE_METHODS = ["random_dynamic", "fixed_multiscore", "ppo_dynamic"]


def _run_methods(
    cfg: Dict,
    paths: PathManager,
    bundle,
    methods: List[str],
    budget: float,
    seed: int,
    device,
    ppo_ckpt: Optional[Path] = None,
    ppo_meta: Optional[Dict] = None,
    force: bool = False,
) -> None:
    for m in methods:
        run_formal_method(
            cfg, paths, bundle, method=m, budget_ratio=budget, classifier_seed=seed, device=device,
            ppo_ckpt_path=ppo_ckpt if m == "ppo_dynamic" else None,
            ppo_train_meta=ppo_meta if m == "ppo_dynamic" else None,
            force_rerun=force,
        )


def _load_ds_cfg(dataset: str, output_root: Optional[str] = None, extra_override: Optional[str] = None) -> Dict:
    cfg_map = {
        "cifar10": ROOT / "configs" / "cifar10.yaml",
        "tiny_imagenet": ROOT / "configs" / "tiny_imagenet.yaml",
        "cifar100": ROOT / "configs" / "cifar100.yaml",
        "synthetic": ROOT / "configs" / "smoke_test.yaml",
    }
    if dataset not in cfg_map:
        raise ValueError(f"Unknown dataset: {dataset}")
    files = [ROOT / "configs" / "default.yaml", cfg_map[dataset]]
    if extra_override:
        files.append(Path(extra_override))
    overrides = {"project": {"output_root": output_root}} if output_root else None
    return load_config(files, overrides=overrides)


def run_budget_comparison(cfg: Dict, paths: PathManager, seeds: List[int], device, budgets: List[float], force: bool = False) -> None:
    """Run Full Ref (100%) + all 6 budgeted methods across `budgets` (covers Exp 1 & Exp 2)."""
    for seed in seeds:
        bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(cfg, seed)["ppo_seed"]
        run_formal_method(cfg, paths, bundle, method="full_ref", budget_ratio=1.0, classifier_seed=seed, device=device, force_rerun=force)
        for b in budgets:
            ppo_ckpt, ppo_meta = train_ppo_policy(
                cfg, paths, bundle, budget_ratio=float(b), ppo_seed=ppo_seed, device=device, variant="standard", force_retrain=force
            )
            _run_methods(cfg, paths, bundle, BUDGETED_METHODS, float(b), seed, device, ppo_ckpt, ppo_meta, force)


def run_ppo_variant(cfg: Dict, paths: PathManager, seeds: List[int], device, variant: str, force: bool = False) -> None:
    """Train and evaluate a single PPO ablation variant @ 50% (covers Exp 4 & State Ablation)."""
    budget = float(cfg["budgets"]["main_budget"])
    for seed in seeds:
        bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(cfg, seed)["ppo_seed"]
        ppo_ckpt, ppo_meta = train_ppo_policy(
            cfg, paths, bundle, budget_ratio=budget, ppo_seed=ppo_seed, device=device, variant=variant, force_retrain=force
        )
        run_formal_method(
            cfg, paths, bundle, method="ppo_dynamic", budget_ratio=budget, classifier_seed=seed, device=device,
            ppo_ckpt_path=ppo_ckpt, ppo_train_meta=ppo_meta, variant=variant, force_rerun=force,
        )


def run_exp5_interval_sweep(cfg: Dict, paths: PathManager, seeds: List[int], device, force: bool = False) -> None:
    """Experiment 5: Compare proxy decision intervals 1, 3, 5."""
    budget = float(cfg["budgets"]["main_budget"])
    for seed in seeds:
        bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(cfg, seed)["ppo_seed"]
        results = []
        for iv in [1, 3, 5]:
            # Save into canonical ppo_policies/ path so the chosen interval is directly reused by main_50/multi_budget
            _, meta = train_ppo_policy(
                cfg, paths, bundle, budget_ratio=budget, ppo_seed=ppo_seed,
                device=device, variant="standard", decision_interval_override=iv,
                force_retrain=force,
            )
            results.append(meta)
        save_json(
            {"seed": seed, "results": results},
            paths.output_root / "dev" / "interval_sweep" / bundle.dataset_name / f"sweep_seed{seed}.json",
        )


def run_stress_conditions(cfg: Dict, paths: PathManager, seeds: List[int], device, conditions: List[str], force: bool = False) -> None:
    """Evaluate stress conditions (noise_10/noise_20/duplicate) reusing clean frozen PPO policy."""
    budget = float(cfg["budgets"]["main_budget"])
    for seed in seeds:
        clean_bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(cfg, seed)["ppo_seed"]
        clean_ppo_ckpt, clean_ppo_meta = train_ppo_policy(
            cfg, paths, clean_bundle, budget_ratio=budget, ppo_seed=ppo_seed, device=device, variant="standard"
        )
        for cond in conditions:
            b = load_dataset_bundle(cfg, paths, condition=cond, seed=seed)
            run_formal_method(cfg, paths, b, method="full_ref", budget_ratio=1.0, classifier_seed=seed, device=device, force_rerun=force)
            _run_methods(cfg, paths, b, CORE_THREE_METHODS, budget, seed, device, clean_ppo_ckpt, clean_ppo_meta, force)


def run_exp7_cifar100(cfg: Dict, paths: PathManager, seeds: List[int], device, force: bool = False) -> None:
    """Experiment 7: CIFAR-100 mandatory supplementary verification (Full Ref + 3 budgeted methods)."""
    budget = float(cfg["budgets"]["main_budget"])
    for seed in seeds:
        bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(cfg, seed)["ppo_seed"]
        run_formal_method(cfg, paths, bundle, method="full_ref", budget_ratio=1.0, classifier_seed=seed, device=device, force_rerun=force)
        ppo_ckpt, ppo_meta = train_ppo_policy(
            cfg, paths, bundle, budget_ratio=budget, ppo_seed=ppo_seed, device=device, variant="standard", force_retrain=force
        )
        _run_methods(cfg, paths, bundle, CORE_THREE_METHODS, budget, seed, device, ppo_ckpt, ppo_meta, force)


def run_opt_global_topk(cfg: Dict, paths: PathManager, seeds: List[int], device, force: bool = False) -> None:
    """Optional: Global Top-K paired with class/cluster quota PPO on both clean & duplicate pools."""
    budget = float(cfg["budgets"]["main_budget"])
    for seed in seeds:
        clean_bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(cfg, seed)["ppo_seed"]
        gk_ckpt, gk_meta = train_ppo_policy(
            cfg, paths, clean_bundle, budget_ratio=budget, ppo_seed=ppo_seed, device=device, variant="global_topk", force_retrain=force
        )
        std_ckpt, std_meta = train_ppo_policy(
            cfg, paths, clean_bundle, budget_ratio=budget, ppo_seed=ppo_seed, device=device, variant="standard"
        )
        for cond in ["clean", "duplicate"]:
            b = clean_bundle if cond == "clean" else load_dataset_bundle(cfg, paths, condition=cond, seed=seed)
            for variant, ckpt, meta in [("global_topk", gk_ckpt, gk_meta), ("standard", std_ckpt, std_meta)]:
                run_formal_method(
                    cfg, paths, b, method="ppo_dynamic", budget_ratio=budget, classifier_seed=seed, device=device,
                    ppo_ckpt_path=ckpt, ppo_train_meta=meta, variant=variant, force_rerun=force,
                )


def run_opt_cross_dataset(c10_cfg: Dict, c100_cfg: Dict, paths: PathManager, seeds: List[int], device, force: bool = False) -> None:
    """Optional: Frozen CIFAR-10 50% PPO policy transferred directly to CIFAR-100 50%."""
    budget = float(c10_cfg["budgets"]["main_budget"])
    for seed in seeds:
        c10_bundle = load_dataset_bundle(c10_cfg, paths, condition="clean", seed=seed)
        c100_bundle = load_dataset_bundle(c100_cfg, paths, condition="clean", seed=seed)
        ppo_seed = derive_seeds(c10_cfg, seed)["ppo_seed"]
        c10_ppo_ckpt, c10_ppo_meta = train_ppo_policy(
            c10_cfg, paths, c10_bundle, budget_ratio=budget, ppo_seed=ppo_seed, device=device, variant="standard"
        )
        run_formal_method(
            c100_cfg, paths, c100_bundle, method="ppo_dynamic", budget_ratio=budget, classifier_seed=seed,
            device=device, ppo_ckpt_path=c10_ppo_ckpt, ppo_train_meta=c10_ppo_meta,
            method_tag_override="ppo_dynamic_from_cifar10", force_rerun=force,
        )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="PPO Dynamic Data Pruning - Experiment Suite Runner")
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=[
            "main_50", "multi_budget", "ablation_redundancy", "interval_sweep",
            "label_noise", "cifar100", "opt_state_ablation", "opt_duplicate",
            "opt_global_topk", "opt_cross_dataset", "all_mandatory", "analyze",
        ],
    )
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "tiny_imagenet", "cifar100", "synthetic"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seeds (default: [42] from config)")
    parser.add_argument("--output-root", type=str, default=None)
    parser.add_argument("--override", type=str, default=None)
    parser.add_argument("--include-90", action="store_true", help="Include optional 90%% budget in multi_budget")
    parser.add_argument("--force", action="store_true", help="Force re-running even if matching cached results exist")
    parser.add_argument("--no-analyze", action="store_true", help="Skip writing outputs/analysis/ at the end (use when running multiple suites in parallel)")
    args = parser.parse_args(argv)

    cfg = _load_ds_cfg(args.dataset, output_root=args.output_root, extra_override=args.override)
    paths = PathManager.from_config(cfg)
    device = resolve_device(cfg["project"].get("device", "auto"))
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["seeds"]["classifier_seeds"]]

    if args.exp == "main_50":
        run_budget_comparison(cfg, paths, seeds, device, [float(cfg["budgets"]["main_budget"])], force=args.force)
    elif args.exp == "multi_budget":
        budgets = list(cfg["budgets"]["multi_budgets"])
        if args.include_90:
            budgets.extend(cfg["budgets"].get("optional_budgets", [0.90]))
        run_budget_comparison(cfg, paths, seeds, device, budgets, force=args.force)
    elif args.exp == "ablation_redundancy":
        run_ppo_variant(cfg, paths, seeds, device, "no_redundancy_cluster", force=args.force)
    elif args.exp == "interval_sweep":
        run_exp5_interval_sweep(cfg, paths, seeds, device, force=args.force)
    elif args.exp == "label_noise":
        run_stress_conditions(cfg, paths, seeds, device, ["noise_10", "noise_20"], force=args.force)
    elif args.exp == "cifar100":
        c100_cfg = _load_ds_cfg("cifar100", output_root=args.output_root, extra_override=args.override)
        run_exp7_cifar100(c100_cfg, paths, seeds, device, force=args.force)
    elif args.exp == "opt_state_ablation":
        run_ppo_variant(cfg, paths, seeds, device, "state_epoch_only", force=args.force)
    elif args.exp == "opt_duplicate":
        run_stress_conditions(cfg, paths, seeds, device, ["duplicate"], force=args.force)
    elif args.exp == "opt_global_topk":
        run_opt_global_topk(cfg, paths, seeds, device, force=args.force)
    elif args.exp == "opt_cross_dataset":
        c10_cfg = _load_ds_cfg("cifar10", output_root=args.output_root, extra_override=args.override)
        c100_cfg = _load_ds_cfg("cifar100", output_root=args.output_root, extra_override=args.override)
        run_opt_cross_dataset(c10_cfg, c100_cfg, paths, seeds, device, force=args.force)
    elif args.exp == "all_mandatory":
        for ds in ["cifar10", "tiny_imagenet"]:
            ds_cfg = _load_ds_cfg(ds, output_root=args.output_root, extra_override=args.override)
            run_budget_comparison(ds_cfg, paths, seeds, device, list(ds_cfg["budgets"]["multi_budgets"]), force=args.force)
        c10_cfg = _load_ds_cfg("cifar10", output_root=args.output_root, extra_override=args.override)
        run_ppo_variant(c10_cfg, paths, seeds, device, "no_redundancy_cluster", force=args.force)
        run_stress_conditions(c10_cfg, paths, seeds, device, ["noise_10", "noise_20"], force=args.force)
        c100_cfg = _load_ds_cfg("cifar100", output_root=args.output_root, extra_override=args.override)
        run_exp7_cifar100(c100_cfg, paths, seeds, device, force=args.force)

    if args.exp == "analyze" or not args.no_analyze:
        csv_p, md_p = aggregate_summaries(paths)
        figs = generate_all_plots(paths)
        print(f"[suite] Done ({args.exp}). Summary table: {csv_p} | Report: {md_p} | Figures: {len(figs)}")
    else:
        print(f"[suite] Done ({args.exp}). Skipped analysis (--no-analyze).")


if __name__ == "__main__":
    main()
