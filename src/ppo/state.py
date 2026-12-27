"""Global 3-dim state extraction on fixed train_pool probe IDs and serializable state scaling."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.datasets import IndexedPoolDataset, make_loader


class StateNormalizer:
    """Running/frozen z-score normalizer saved alongside the PPO policy."""

    def __init__(self, dim: int, clip_val: float = 5.0):
        self.dim = int(dim)
        self.clip_val = float(clip_val)
        self.count = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.m2 = np.zeros(self.dim, dtype=np.float64)
        self.frozen = False

    def update(self, x: np.ndarray) -> None:
        if self.frozen:
            return
        x = np.asarray(x, dtype=np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.dim, dtype=np.float64)
        var = self.m2 / float(self.count - 1)
        return np.sqrt(np.maximum(var, 1e-6))

    def normalize(self, x: np.ndarray, update_stats: bool = False) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if update_stats and not self.frozen:
            self.update(x_arr)
        if self.count < 2:
            return np.clip(x_arr, -self.clip_val, self.clip_val).astype(np.float32)
        normed = (x_arr - self.mean) / self.std
        return np.clip(normed, -self.clip_val, self.clip_val).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "clip_val": self.clip_val,
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
            "frozen": self.frozen,
        }

    @classmethod
    def from_state_dict(cls, d: Dict[str, Any]) -> "StateNormalizer":
        obj = cls(dim=int(d["dim"]), clip_val=float(d.get("clip_val", 5.0)))
        obj.count = int(d["count"])
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.m2 = np.asarray(d["m2"], dtype=np.float64)
        obj.frozen = bool(d.get("frozen", True))
        return obj


class StateExtractor:
    """Computes `[epoch_ratio, loss_improvement, class_loss_spread]` on fixed train_pool probe IDs."""

    def __init__(
        self,
        pool_eval_dataset: IndexedPoolDataset,
        probe_ids: List[int],
        num_classes: int,
        batch_size: int,
        cfg: Dict[str, Any],
        epoch_only: bool = False,
    ):
        self.probe_dataset = pool_eval_dataset.subset_by_pool_ids(probe_ids)
        self.probe_loader = make_loader(self.probe_dataset, batch_size=batch_size, shuffle=False, cfg=cfg)
        self.num_classes = int(num_classes)
        self.epoch_only = bool(epoch_only)
        self.probe_size = len(probe_ids)
        self.prev_mean_loss: Optional[float] = None
        self.prev_epoch: Optional[int] = None

    def reset(self) -> None:
        self.prev_mean_loss = None
        self.prev_epoch = None

    @torch.no_grad()
    def measure_probe(self, model: nn.Module, device: torch.device) -> Tuple[float, float, int]:
        """Return `(mean_loss, class_loss_spread, forward_passes)` on the fixed probe subset."""
        was_training = model.training
        model.eval()
        total_loss = 0.0
        total_count = 0
        cls_loss_sum = np.zeros(self.num_classes, dtype=np.float64)
        cls_count = np.zeros(self.num_classes, dtype=np.int64)

        for images, targets, _, _ in self.probe_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            losses = F.cross_entropy(logits.float(), targets, reduction="none")

            losses_np = losses.cpu().numpy()
            targets_np = targets.cpu().numpy()
            total_loss += float(losses_np.sum())
            total_count += len(losses_np)

            for c in np.unique(targets_np):
                mask = targets_np == c
                cls_loss_sum[c] += float(losses_np[mask].sum())
                cls_count[c] += int(mask.sum())

        if was_training:
            model.train()

        mean_loss = total_loss / max(1, total_count)
        valid = cls_count > 0
        if valid.sum() >= 2:
            cls_means = cls_loss_sum[valid] / cls_count[valid]
            spread = float(np.std(cls_means))
        else:
            spread = 0.0
        return mean_loss, spread, total_count

    def record_anchor(self, model: nn.Module, device: torch.device, completed_epochs: int) -> int:
        """Record baseline probe loss (e.g., right before final warmup epoch)."""
        if self.epoch_only:
            self.prev_epoch = int(completed_epochs)
            return 0
        mean_loss, _, fwd = self.measure_probe(model, device)
        self.prev_mean_loss = mean_loss
        self.prev_epoch = int(completed_epochs)
        return fwd

    def extract(
        self,
        model: nn.Module,
        device: torch.device,
        completed_epochs: int,
        total_epochs: int,
    ) -> Tuple[np.ndarray, Dict[str, float], int]:
        """Compute raw state vector, diagnostic dict, and forward-pass count."""
        epoch_ratio = float(completed_epochs) / float(max(1, total_epochs))
        if self.epoch_only:
            raw = np.array([epoch_ratio], dtype=np.float32)
            info = {"epoch_ratio": epoch_ratio, "loss_improvement": 0.0, "class_loss_spread": 0.0}
            self.prev_epoch = int(completed_epochs)
            return raw, info, 0

        mean_loss, spread, fwd = self.measure_probe(model, device)
        if self.prev_mean_loss is None or self.prev_epoch is None:
            loss_imp = 0.0
        else:
            delta_ep = max(1, int(completed_epochs) - int(self.prev_epoch))
            loss_imp = (self.prev_mean_loss - mean_loss) / float(delta_ep)

        self.prev_mean_loss = mean_loss
        self.prev_epoch = int(completed_epochs)

        raw = np.array([epoch_ratio, loss_imp, spread], dtype=np.float32)
        info = {
            "epoch_ratio": epoch_ratio,
            "probe_mean_loss": mean_loss,
            "loss_improvement": loss_imp,
            "class_loss_spread": spread,
        }
        return raw, info, fwd
