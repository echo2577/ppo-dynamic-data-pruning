"""Granular CLI for running individual stages of the PPO Dynamic Data Pruning pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.aggregate import aggregate_summaries
from src.analysis.plots import generate_all_plots
from src.data.datasets import load_dataset_bundle
from src.engine.evaluator import run_formal_method
from src.engine.ppo_trainer import train_ppo_policy
from src.engine.trainer import get_or_run_shared_warmup
from src.utils.config import load_config, resolve_device
from src.utils.logging_utils import load_json, save_json
from src.utils.paths import PathManager
from src.utils.seed import derive_seeds


def _load_cfg(dataset_config: Optional[str], extra_config: Optional[str], output_root: Optional[str]) -> dict:
    paths_list = [ROOT / "configs" / "default.yaml"]
    if dataset_config:
        paths_list.append(Path(dataset_config))
    if extra_config:
        paths_list.append(Path(extra_config))
    overrides = {"project": {"output_root": output_root}} if output_root else None
    return load_config(paths_list, overrides=overrides)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="PPO Dynamic Data Pruning - Single Stage CLI")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "cifar10.yaml"), help="Dataset YAML config")
    parser.add_argument("--override", type=str, default=None, help="Optional extra override YAML")
    parser.add_argument("--output-root", type=str, default=None, help="Override output_root directory")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("prepare_splits", help="Generate and save deterministic dataset split manifest")
    p_split.add_argument("--condition", type=str, default="clean")
    p_split.add_argument("--seed", type=int, default=42)

    p_warm = sub.add_parser("warmup", help="Run or reuse shared warmup checkpoint & score/feature cache")
    p_warm.add_argument("--condition", type=str, default="clean")
    p_warm.add_argument("--seed", type=int, default=42)
    p_warm.add_argument("--force", action="store_true")

    p_ppo = sub.add_parser("train_ppo", help="Stage 1: Train PPO policy on ProxyCNN episodes")
    p_ppo.add_argument("--budget", type=float, default=0.50)
    p_ppo.add_argument("--seed", type=int, default=42, help="Classifier seed (ppo_seed derived automatically)")
    p_ppo.add_argument("--variant", type=str, default="standard",
                       choices=["standard", "no_redundancy_cluster", "state_epoch_only", "global_topk"])
    p_ppo.add_argument("--interval", type=int, default=None)
    p_ppo.add_argument("--force", action="store_true")

    p_eval = sub.add_parser("eval_method", help="Stage 2: Formal ResNet-18 training & evaluation for one method")
    p_eval.add_argument("--method", type=str, required=True,
                        choices=["full_ref", "full_budget", "random_static", "random_dynamic",
                                 "el2n_static", "fixed_multiscore", "ppo_dynamic"])
    p_eval.add_argument("--budget", type=float, default=0.50)
    p_eval.add_argument("--condition", type=str, default="clean")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--variant", type=str, default="standard")
    p_eval.add_argument("--ppo-ckpt", type=str, default=None, help="Explicit frozen PPO checkpoint path to reuse")
    p_eval.add_argument("--force", action="store_true")

    p_int = sub.add_parser("interval_sweep", help="Dev Exp 5: Compare proxy decision intervals (1, 3, 5)")
    p_int.add_argument("--intervals", type=int, nargs="+", default=[1, 3, 5])
    p_int.add_argument("--budget", type=float, default=0.50)
    p_int.add_argument("--seed", type=int, default=42)

    sub.add_parser("analyze", help="Aggregate all completed runs into CSV/Markdown tables and PNG figures")

    args = parser.parse_args(argv)
    cfg = _load_cfg(args.config, args.override, args.output_root)
    paths = PathManager.from_config(cfg)
    device = resolve_device(cfg["project"].get("device", "auto"))

    if args.cmd == "prepare_splits":
        bundle = load_dataset_bundle(cfg, paths, condition=args.condition, seed=args.seed)
        print(f"[prepare_splits] Ready: dataset={bundle.dataset_name} cond={bundle.condition} "
              f"train_pool={len(bundle.train_pool_aug)} ctrl_val={len(bundle.ctrl_val)} "
              f"model_val={len(bundle.model_val)} test={len(bundle.test_set)}")

    elif args.cmd == "warmup":
        bundle = load_dataset_bundle(cfg, paths, condition=args.condition, seed=args.seed)
        _, _, _, _, _, meta, reused = get_or_run_shared_warmup(
            cfg, paths, bundle, arch=cfg["model"]["formal_arch"],
            classifier_seed=args.seed, device=device, force_recompute=args.force,
        )
        print(f"[warmup] {'Reused' if reused else 'Completed'} shared warmup: samples={meta['samples_used']} "
              f"durations={meta['durations_sec']}")

    elif args.cmd == "train_ppo":
        bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=args.seed)
        seeds = derive_seeds(cfg, args.seed)
        ckpt_path, meta = train_ppo_policy(
            cfg=cfg, paths=paths, bundle=bundle, budget_ratio=args.budget,
            ppo_seed=seeds["ppo_seed"], device=device, variant=args.variant,
            decision_interval_override=args.interval, force_retrain=args.force,
        )
        print(f"[train_ppo] Best checkpoint: {ckpt_path} | best_proxy_mval_acc={meta['best_proxy_model_val_acc']} "
              f"| wall_sec={meta['total_wall_time_sec']}")

    elif args.cmd == "eval_method":
        bundle = load_dataset_bundle(cfg, paths, condition=args.condition, seed=args.seed)
        seeds = derive_seeds(cfg, args.seed)
        ppo_ckpt: Optional[Path] = Path(args.ppo_ckpt) if args.ppo_ckpt else None
        ppo_meta = None
        if args.method == "ppo_dynamic":
            if ppo_ckpt is None:
                ppo_dir = paths.ppo_dir(
                    bundle.dataset_name, args.budget, args.variant,
                    seeds["ppo_seed"], int(cfg["training"]["decision_interval"]),
                )
                ppo_ckpt = paths.ppo_best_ckpt_path(ppo_dir)
                meta_p = paths.ppo_meta_path(ppo_dir)
                if meta_p.exists():
                    ppo_meta = load_json(meta_p)
            else:
                meta_p = ppo_ckpt.parent / "ppo_train_summary.json"
                if meta_p.exists():
                    ppo_meta = load_json(meta_p)

        summary = run_formal_method(
            cfg=cfg, paths=paths, bundle=bundle, method=args.method,
            budget_ratio=1.0 if args.method == "full_ref" else args.budget,
            classifier_seed=args.seed, device=device,
            ppo_ckpt_path=ppo_ckpt, ppo_train_meta=ppo_meta,
            variant=args.variant, force_rerun=args.force,
        )
        print(f"[eval_method] {summary['method_tag']} | test_acc={summary['test_accuracy']} "
              f"| macro_f1={summary['test_macro_f1']} | warmup_reused={summary['warmup_reused']}")

    elif args.cmd == "interval_sweep":
        bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=args.seed)
        seeds = derive_seeds(cfg, args.seed)
        results = []
        for iv in args.intervals:
            _, meta = train_ppo_policy(
                cfg=cfg, paths=paths, bundle=bundle, budget_ratio=args.budget,
                ppo_seed=seeds["ppo_seed"], device=device, variant="standard",
                decision_interval_override=iv,
            )
            results.append(meta)
            print(f"[interval_sweep] interval={iv} | transitions={meta['total_transitions']} "
                  f"| updates={meta['num_updates']} | best_mval_acc={meta['best_proxy_model_val_acc']} "
                  f"| wall_sec={meta['total_wall_time_sec']}")
        save_json({"results": results}, paths.output_root / "dev" / "interval_sweep" / bundle.dataset_name / "sweep_summary.json")

    elif args.cmd == "analyze":
        csv_p, md_p = aggregate_summaries(paths)
        figs = generate_all_plots(paths)
        print(f"[analyze] Tables: {csv_p}, {md_p}")
        print(f"[analyze] Figures: {[str(p) for p in figs]}")


if __name__ == "__main__":
    main()
