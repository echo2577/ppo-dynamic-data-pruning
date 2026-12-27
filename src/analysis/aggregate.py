"""Aggregate run summary.json files into CSV/Markdown comparison tables."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.utils.logging_utils import load_json
from src.utils.metrics import compute_breakeven_reuse, summarize_seeds
from src.utils.paths import PathManager


def collect_all_summaries(paths: PathManager) -> List[Dict[str, Any]]:
    runs_root = paths.output_root / "runs"
    if not runs_root.exists():
        return []
    summaries = []
    for sp in sorted(runs_root.rglob("summary.json")):
        try:
            summaries.append(load_json(sp))
        except Exception:
            continue
    return summaries


def aggregate_summaries(paths: PathManager) -> Tuple[Path, Path]:
    """Generate `summary_table.csv` and `summary_report.md` under `outputs/analysis/tables/`."""
    summaries = collect_all_summaries(paths)
    tables_dir = paths.tables_dir()
    tables_dir.mkdir(parents=True, exist_ok=True)

    grouped: Dict[Tuple[str, str, float, str], List[Dict[str, Any]]] = defaultdict(list)
    by_seed_key: Dict[Tuple[str, str, float, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for s in summaries:
        ds = str(s["dataset"])
        cond = str(s["condition"])
        b_target = float(s["budget"]["budget_ratio_target"])
        mtag = str(s["method_tag"])
        seed = int(s["seeds"]["classifier_seed"])
        grouped[(ds, cond, b_target, mtag)].append(s)
        by_seed_key[(ds, cond, b_target, seed)][mtag] = s

    rows: List[Dict[str, Any]] = []
    for (ds, cond, b_target, mtag), items in sorted(grouped.items()):
        acc_s = summarize_seeds([x["test_accuracy"] for x in items])
        f1_s = summarize_seeds([x["test_macro_f1"] for x in items])
        bud_s = summarize_seeds([x["budget"]["actual_budget_ratio"] for x in items])
        fwd_s = summarize_seeds([x["budget"]["scoring_forward_passes"] for x in items])
        dep_h = summarize_seeds([x["cost"]["deploy_gpu_hours"] for x in items])
        cs_h = summarize_seeds([x["cost"]["cold_start_gpu_hours"] for x in items])
        dep_sec = summarize_seeds([x["cost"]["deploy_time_sec"] for x in items])
        ppo_sec = summarize_seeds([x["cost"]["ppo_train_time_sec"] for x in items])

        tta_vals = [x["time_to_target_deploy_sec"] for x in items if x.get("time_to_target_deploy_sec") is not None]
        tta_mean = summarize_seeds(tta_vals)["mean"] if tta_vals else None
        tta_cs_vals = [x["time_to_target_cold_start_sec"] for x in items if x.get("time_to_target_cold_start_sec") is not None]
        tta_cs_mean = summarize_seeds(tta_cs_vals)["mean"] if tta_cs_vals else None

        # Paired diffs against random_dynamic and fixed_multiscore (both mean and per-seed)
        diff_rd, diff_fm = [], []
        diff_rd_str, diff_fm_str = [], []
        for x in sorted(items, key=lambda r: int(r["seeds"]["classifier_seed"])):
            seed = int(x["seeds"]["classifier_seed"])
            peers = by_seed_key.get((ds, cond, b_target, seed), {})
            if "random_dynamic" in peers and mtag != "random_dynamic":
                d = x["test_accuracy"] - peers["random_dynamic"]["test_accuracy"]
                diff_rd.append(d)
                diff_rd_str.append(f"s{seed}:{d:+.4f}")
            if "fixed_multiscore" in peers and mtag != "fixed_multiscore":
                d = x["test_accuracy"] - peers["fixed_multiscore"]["test_accuracy"]
                diff_fm.append(d)
                diff_fm_str.append(f"s{seed}:{d:+.4f}")

        # Break-even M vs full_ref (100% budget, same dataset & condition)
        ref_items = grouped.get((ds, cond, 1.0, "full_ref"), [])
        breakeven_int = None
        if ref_items and ppo_sec["mean"] > 0:
            ref_dep_sec = summarize_seeds([r["cost"]["deploy_time_sec"] for r in ref_items])["mean"]
            be = compute_breakeven_reuse(ppo_sec["mean"], ref_dep_sec, dep_sec["mean"])
            if be is not None:
                breakeven_int = be["breakeven_int"]

        rows.append({
            "dataset": ds,
            "condition": cond,
            "budget_target": b_target,
            "method": mtag,
            "n_seeds": acc_s["n"],
            "test_acc_mean": round(acc_s["mean"], 4),
            "test_acc_std": round(acc_s["std"], 4),
            "macro_f1_mean": round(f1_s["mean"], 4),
            "actual_budget_mean": round(bud_s["mean"], 4),
            "scoring_fwd_mean": int(round(fwd_s["mean"])),
            "deploy_gpu_h": round(dep_h["mean"], 5),
            "cold_start_gpu_h": round(cs_h["mean"], 5),
            "tta_reached": f"{len(tta_vals)}/{acc_s['n']}",
            "tta_deploy_sec": round(tta_mean, 2) if tta_mean is not None else "",
            "tta_cold_start_sec": round(tta_cs_mean, 2) if tta_cs_mean is not None else "",
            "paired_diff_vs_rand_dyn": round(summarize_seeds(diff_rd)["mean"], 4) if diff_rd else "",
            "paired_diffs_vs_rand_dyn_seeds": ";".join(diff_rd_str),
            "paired_diff_vs_fixed": round(summarize_seeds(diff_fm)["mean"], 4) if diff_fm else "",
            "paired_diffs_vs_fixed_seeds": ";".join(diff_fm_str),
            "breakeven_M": breakeven_int if breakeven_int is not None else "",
        })

    csv_path = tables_dir / "summary_table.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    md_path = tables_dir / "summary_report.md"
    lines = ["# Experiment Summary Report", ""]
    if not rows:
        lines.append("No completed runs found under `outputs/runs/`.")
    else:
        headers = [
            "Dataset", "Condition", "Budget", "Method", "Seeds",
            "Test Acc", "Macro-F1", "Actual Budget", "Deploy GPU-h",
            "Cold-Start GPU-h", "TTA Reached", "TTA Deploy(s)", "TTA Cold(s)",
            "Diff vs RandDyn", "Diff vs Fixed", "Break-even M",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"] * len(headers)) + "|")
        for r in rows:
            acc_str = f"{r['test_acc_mean']:.4f} ± {r['test_acc_std']:.4f}"
            rd_cell = f"{r['paired_diff_vs_rand_dyn']} ({r['paired_diffs_vs_rand_dyn_seeds']})" if r["paired_diffs_vs_rand_dyn_seeds"] else ""
            fm_cell = f"{r['paired_diff_vs_fixed']} ({r['paired_diffs_vs_fixed_seeds']})" if r["paired_diffs_vs_fixed_seeds"] else ""
            lines.append(
                f"| {r['dataset']} | {r['condition']} | {r['budget_target']:.2f} | {r['method']} | {r['n_seeds']} | "
                f"{acc_str} | {r['macro_f1_mean']:.4f} | {r['actual_budget_mean']:.4f} | {r['deploy_gpu_h']:.5f} | "
                f"{r['cold_start_gpu_h']:.5f} | {r['tta_reached']} | {r['tta_deploy_sec']} | {r['tta_cold_start_sec']} | "
                f"{rd_cell} | {fm_cell} | {r['breakeven_M']} |"
            )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
