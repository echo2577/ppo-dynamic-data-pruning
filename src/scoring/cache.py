"""Per-sample metric cache, round-robin partial refresh, and within-class percentile normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.datasets import IndexedPoolDataset, make_loader


def _average_percentile_ranks(values: np.ndarray) -> np.ndarray:
    """Convert 1D values into percentile ranks in [0, 1] with identical scores for ties."""
    n = len(values)
    if n <= 1:
        return np.full(n, 0.5, dtype=np.float32)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j

    return (ranks / float(n - 1)).astype(np.float32)


def normalize_within_class_percentile(values: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Map raw scores to [0, 1] via within-class percentile rank (ties share same score)."""
    out = np.zeros(len(values), dtype=np.float32)
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        if len(idx) > 0:
            out[idx] = _average_percentile_ranks(values[idx])
    return out


class ScoreCache:
    """Maintains EL2N, prediction entropy, observation age, low-redundancy, clusters, and train counts."""

    def __init__(
        self,
        labels: np.ndarray,
        num_classes: int,
        age_cap: int = 20,
        refresh_seed: int = 42,
    ):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.num_classes = int(num_classes)
        self.age_cap = max(1, int(age_cap))
        self.n = len(self.labels)

        self.el2n = np.zeros(self.n, dtype=np.float32)
        self.entropy = np.zeros(self.n, dtype=np.float32)
        self.age = np.zeros(self.n, dtype=np.float32)
        self.low_redundancy = np.ones(self.n, dtype=np.float32)
        self.cluster_ids = np.zeros(self.n, dtype=np.int32)
        self.train_counts = np.zeros(self.n, dtype=np.int64)

        rng = np.random.default_rng(refresh_seed)
        self.refresh_order = rng.permutation(self.n).astype(np.int64)
        self.refresh_cursor = 0
        self.scoring_forward_passes = 0

    def set_static_feature_scores(self, low_redundancy: np.ndarray, cluster_ids: np.ndarray) -> None:
        self.low_redundancy = np.asarray(low_redundancy, dtype=np.float32).copy()
        self.cluster_ids = np.asarray(cluster_ids, dtype=np.int32).copy()

    @torch.no_grad()
    def score_indices(
        self,
        model: nn.Module,
        pool_eval_dataset: IndexedPoolDataset,
        indices: Sequence[int],
        batch_size: int,
        device: torch.device,
        cfg: Dict[str, Any],
    ) -> int:
        """Forward-only scoring of specified pool IDs; updates EL2N & entropy and resets age to 0."""
        idx_list = [int(i) for i in indices]
        if not idx_list:
            return 0
        sub_ds = pool_eval_dataset.subset_by_pool_ids(idx_list)
        loader = make_loader(sub_ds, batch_size=batch_size, shuffle=False, cfg=cfg)

        was_training = model.training
        model.eval()
        for images, targets, sample_ids, _ in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            probs = F.softmax(logits.float(), dim=1)

            one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
            el2n_batch = torch.norm(probs - one_hot, p=2, dim=1)
            ent_batch = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)

            sids = sample_ids.numpy()
            self.el2n[sids] = el2n_batch.cpu().numpy()
            self.entropy[sids] = ent_batch.cpu().numpy()
            self.age[sids] = 0.0

        if was_training:
            model.train()

        self.scoring_forward_passes += len(idx_list)
        return len(idx_list)

    def score_full_pool(
        self,
        model: nn.Module,
        pool_eval_dataset: IndexedPoolDataset,
        batch_size: int,
        device: torch.device,
        cfg: Dict[str, Any],
    ) -> int:
        return self.score_indices(
            model=model,
            pool_eval_dataset=pool_eval_dataset,
            indices=range(self.n),
            batch_size=batch_size,
            device=device,
            cfg=cfg,
        )

    def refresh_partial(
        self,
        model: nn.Module,
        pool_eval_dataset: IndexedPoolDataset,
        refresh_fraction: float,
        batch_size: int,
        device: torch.device,
        cfg: Dict[str, Any],
    ) -> int:
        """Refresh a fixed round-robin slice of the entire pool (including unselected samples)."""
        count = max(1, min(self.n, int(round(self.n * float(refresh_fraction)))))
        end = self.refresh_cursor + count
        if end <= self.n:
            slice_ids = self.refresh_order[self.refresh_cursor : end]
        else:
            part1 = self.refresh_order[self.refresh_cursor :]
            part2 = self.refresh_order[: end - self.n]
            slice_ids = np.concatenate([part1, part2])
        self.refresh_cursor = end % self.n
        return self.score_indices(
            model=model,
            pool_eval_dataset=pool_eval_dataset,
            indices=slice_ids.tolist(),
            batch_size=batch_size,
            device=device,
            cfg=cfg,
        )

    def advance_age(self, delta_epochs: float) -> None:
        self.age += float(delta_epochs)

    def record_training_uses(self, selected_ids: Sequence[int], epochs: int = 1) -> None:
        if len(selected_ids) == 0 or epochs <= 0:
            return
        idx = np.asarray(selected_ids, dtype=np.int64)
        np.add.at(self.train_counts, idx, int(epochs))

    def get_normalized_matrix(self) -> np.ndarray:
        """Return (N, 4) normalized metrics in [0, 1]: [EL2N, Entropy, Age, LowRedundancy]."""
        el2n_n = normalize_within_class_percentile(self.el2n, self.labels, self.num_classes)
        ent_n = normalize_within_class_percentile(self.entropy, self.labels, self.num_classes)
        age_n = np.clip(self.age / float(self.age_cap), 0.0, 1.0).astype(np.float32)
        red_n = normalize_within_class_percentile(self.low_redundancy, self.labels, self.num_classes)
        return np.stack([el2n_n, ent_n, age_n, red_n], axis=1)

    def save_warmup_state(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            el2n=self.el2n,
            entropy=self.entropy,
            age=self.age,
            low_redundancy=self.low_redundancy,
            cluster_ids=self.cluster_ids,
        )

    def load_warmup_state(self, path: str | Path) -> None:
        data = np.load(path)
        self.el2n = data["el2n"].astype(np.float32).copy()
        self.entropy = data["entropy"].astype(np.float32).copy()
        self.age = data["age"].astype(np.float32).copy()
        self.low_redundancy = data["low_redundancy"].astype(np.float32).copy()
        self.cluster_ids = data["cluster_ids"].astype(np.int32).copy()
