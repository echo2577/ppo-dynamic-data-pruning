"""Reproducible seeding and full RNG state capture/restoration."""

from __future__ import annotations

import random
from typing import Any, Dict

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> Dict[str, Any]:
    """Capture RNG states for exact checkpoint resumption (shared warmup)."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore previously captured RNG states."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda"]])


def derive_seeds(cfg: Dict[str, Any], classifier_seed: int) -> Dict[str, int]:
    """Independently record classifier_seed, selection_seed, and ppo_seed."""
    seeds_cfg = cfg.get("seeds", {})
    return {
        "classifier_seed": int(classifier_seed),
        "selection_seed": int(classifier_seed) + int(seeds_cfg.get("selection_seed_offset", 1000)),
        "ppo_seed": int(classifier_seed) + int(seeds_cfg.get("ppo_seed_offset", 2000)),
    }
