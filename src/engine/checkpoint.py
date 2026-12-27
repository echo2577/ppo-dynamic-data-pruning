"""Shared warmup checkpoint persistence and reuse utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.utils.logging_utils import load_json, save_json
from src.utils.seed import capture_rng_state, restore_rng_state


def save_warmup_checkpoint(
    ckpt_path: str | Path,
    meta_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Optional[torch.amp.GradScaler],
    completed_epochs: int,
    samples_used: int,
    meta: Dict[str, Any],
) -> None:
    """Save full resumable warmup state (weights, buffers, opt, sched, scaler, RNG)."""
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "completed_epochs": int(completed_epochs),
        "samples_used": int(samples_used),
        "rng_state": capture_rng_state(),
    }
    torch.save(payload, ckpt_path)
    save_json(meta, meta_path)


def load_warmup_checkpoint(
    ckpt_path: str | Path,
    meta_path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Load shared warmup checkpoint into model/optimizer/scheduler/scaler and return metadata."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])

    meta = load_json(meta_path)
    meta["completed_epochs"] = int(ckpt["completed_epochs"])
    meta["samples_used"] = int(ckpt["samples_used"])
    return meta
