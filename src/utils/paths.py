"""Centralized deterministic path resolver for all project artifacts and outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def format_budget_tag(budget_ratio: float) -> str:
    return f"b{int(round(budget_ratio * 100))}"


class PathManager:
    """Resolves deterministic paths so checkpoints and logs are cleanly shared/reused."""

    def __init__(self, output_root: str | Path = "outputs", data_root: str | Path = "data"):
        self.output_root = Path(output_root)
        self.data_root = Path(data_root)

    # ---- Data Splits ----
    def split_dir(self, dataset: str) -> Path:
        return self.output_root / "splits" / dataset

    def split_manifest_path(self, dataset: str, condition: str = "clean", seed: int = 42) -> Path:
        """Clean split is shared across all seeds; noisy/duplicate manifests are per-seed."""
        if condition == "clean":
            return self.split_dir(dataset) / "clean_split.json"
        return self.split_dir(dataset) / f"{condition}_seed{seed}.json"

    # ---- Shared Warmup Checkpoints & Feature/Cluster/Score Caches ----
    def warmup_dir(
        self,
        dataset: str,
        condition: str,
        arch: str,
        seed: int,
        warmup_epochs: int,
        lr: float,
    ) -> Path:
        lr_tag = f"lr{lr:g}".replace(".", "p")
        return (
            self.output_root
            / "warmups"
            / dataset
            / condition
            / f"{arch}_w{warmup_epochs}_{lr_tag}_seed{seed}"
        )

    def warmup_ckpt_path(self, warmup_dir: Path) -> Path:
        return warmup_dir / "warmup_ckpt.pt"

    def warmup_cache_path(self, warmup_dir: Path) -> Path:
        return warmup_dir / "warmup_cache.npz"

    def warmup_meta_path(self, warmup_dir: Path) -> Path:
        return warmup_dir / "warmup_meta.json"

    # ---- PPO Policy Checkpoints & Learning Logs ----
    def ppo_dir(
        self,
        dataset: str,
        budget_ratio: float,
        variant: str,
        ppo_seed: int,
        interval: int = 5,
    ) -> Path:
        btag = format_budget_tag(budget_ratio)
        return self.output_root / "ppo_policies" / dataset / f"{btag}_{variant}_int{interval}_seed{ppo_seed}"

    def ppo_best_ckpt_path(self, ppo_dir: Path) -> Path:
        return ppo_dir / "ppo_best.pt"

    def ppo_final_ckpt_path(self, ppo_dir: Path) -> Path:
        return ppo_dir / "ppo_final.pt"

    def ppo_meta_path(self, ppo_dir: Path) -> Path:
        return ppo_dir / "ppo_train_summary.json"

    # ---- Formal Classifier Runs ----
    def run_dir(
        self,
        dataset: str,
        condition: str,
        budget_ratio: float,
        method_tag: str,
        classifier_seed: int,
    ) -> Path:
        btag = format_budget_tag(budget_ratio)
        return (
            self.output_root
            / "runs"
            / dataset
            / condition
            / btag
            / method_tag
            / f"seed{classifier_seed}"
        )

    # ---- Aggregated Analysis Tables & Figures ----
    def analysis_dir(self) -> Path:
        return self.output_root / "analysis"

    def tables_dir(self) -> Path:
        return self.analysis_dir() / "tables"

    def figures_dir(self) -> Path:
        return self.analysis_dir() / "figures"

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "PathManager":
        proj = cfg.get("project", {})
        return cls(
            output_root=proj.get("output_root", "outputs"),
            data_root=proj.get("data_root", "data"),
        )
