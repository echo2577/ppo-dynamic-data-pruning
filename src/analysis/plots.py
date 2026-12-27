"""Plotting utilities for Accuracy vs Budget, Time-to-Accuracy, and Cost Breakdown."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.aggregate import collect_all_summaries
from src.utils.paths import PathManager


def generate_all_plots(paths: PathManager) -> List[Path]:
    """Generate summary figures under `outputs/analysis/figures/` from completed runs."""
    summaries = collect_all_summaries(paths)
    fig_dir = paths.figures_dir()
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    if not summaries:
        return generated

    by_ds: Dict[str, List[dict]] = defaultdict(list)
    for s in summaries:
        if s.get("condition") == "clean":
            by_ds[str(s["dataset"])].append(s)

    for ds, items in by_ds.items():
        # 1. Accuracy vs Cumulative Budget curve
        by_method: Dict[str, Dict[float, List[float]]] = defaultdict(lambda: defaultdict(list))
        for x in items:
            m = str(x["method_tag"])
            b = float(x["budget"]["actual_budget_ratio"])
            by_method[m][round(b, 2)].append(float(x["test_accuracy"]))

        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for m, bmap in sorted(by_method.items()):
            xs = sorted(bmap.keys())
            ys = [float(np.mean(bmap[k])) for k in xs]
            ax.plot(xs, ys, marker="o", label=m)
        ax.set_xlabel("Actual Cumulative Budget Ratio")
        ax.set_ylabel("Test Accuracy")
        ax.set_title(f"{ds}: Test Accuracy vs Budget")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        p1 = fig_dir / f"acc_vs_budget_{ds}.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

        # 2. Cost breakdown at 50% budget (plus Full Ref)
        b50 = [x for x in items if abs(float(x["budget"]["budget_ratio_target"]) - 0.5) < 1e-3 or x["method_tag"] == "full_ref"]
        if b50:
            methods = sorted({str(x["method_tag"]) for x in b50})
            deploy_secs = []
            ppo_secs = []
            for m in methods:
                m_items = [x for x in b50 if str(x["method_tag"]) == m]
                deploy_secs.append(float(np.mean([x["cost"]["deploy_time_sec"] for x in m_items])))
                ppo_secs.append(float(np.mean([x["cost"]["ppo_train_time_sec"] for x in m_items])))

            x_pos = np.arange(len(methods))
            fig, ax = plt.subplots(figsize=(8.0, 4.6))
            ax.bar(x_pos, deploy_secs, label="Deploy Time (sec)")
            ax.bar(x_pos, ppo_secs, bottom=deploy_secs, label="PPO One-Time Learn (sec)")
            ax.set_xticks(x_pos)
            ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("Time (seconds)")
            ax.set_title(f"{ds}: Deploy vs Cold-Start Cost (50% Budget)")
            ax.legend()
            ax.grid(True, axis="y", alpha=0.3)
            p2 = fig_dir / f"cost_breakdown_{ds}_b50.png"
            fig.tight_layout()
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            generated.append(p2)

            # 3. Time-to-Target-Accuracy comparison (Deploy vs Cold-Start)
            tta_dep, tta_cs, reached_labels = [], [], []
            for m in methods:
                m_items = [x for x in b50 if str(x["method_tag"]) == m]
                d_vals = [x["time_to_target_deploy_sec"] for x in m_items if x.get("time_to_target_deploy_sec") is not None]
                c_vals = [x["time_to_target_cold_start_sec"] for x in m_items if x.get("time_to_target_cold_start_sec") is not None]
                tta_dep.append(float(np.mean(d_vals)) if d_vals else 0.0)
                tta_cs.append(float(np.mean(c_vals)) if c_vals else 0.0)
                reached_labels.append(f"{len(d_vals)}/{len(m_items)}")

            fig, ax = plt.subplots(figsize=(8.2, 4.6))
            width = 0.36
            ax.bar(x_pos - width / 2, tta_dep, width, label="TTA Deploy (sec)")
            ax.bar(x_pos + width / 2, tta_cs, width, label="TTA Cold-Start (sec)")
            for idx_m, lbl in enumerate(reached_labels):
                top_y = max(tta_dep[idx_m], tta_cs[idx_m])
                ax.text(idx_m, top_y, f" {lbl}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel("Time to Target Accuracy (seconds)")
            ax.set_title(f"{ds}: Time-to-Target-Accuracy (50% Budget, labels = reached/total)")
            ax.legend()
            ax.grid(True, axis="y", alpha=0.3)
            p3 = fig_dir / f"time_to_accuracy_{ds}_b50.png"
            fig.tight_layout()
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            generated.append(p3)

    return generated
