"""Configuration loading, deep merging, and runtime resolution."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into a deep copy of `base`."""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def save_yaml(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_config(
    config_paths: Iterable[str | Path],
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load and merge one or more YAML config files, then apply optional overrides."""
    cfg: Dict[str, Any] = {}
    for p in config_paths:
        if p is not None:
            cfg = deep_merge(cfg, load_yaml(p))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def resolve_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def should_use_amp(cfg: Dict[str, Any], device: torch.device) -> bool:
    return bool(cfg.get("project", {}).get("use_amp", False)) and device.type == "cuda"


def compute_fingerprint(payload: Any) -> str:
    """Deterministic 12-char SHA-256 fingerprint for cache/reuse validation."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def compute_file_sha256(path: str | Path) -> str:
    """Compute 16-char SHA-256 digest of a file's raw bytes (e.g., PPO checkpoint weights)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def split_fingerprint(cfg: Dict[str, Any], condition: str, seed: int) -> str:
    ds = cfg["dataset"]
    return compute_fingerprint({
        "dataset": ds["name"],
        "num_classes": int(ds["num_classes"]),
        "split_sizes": ds["split_sizes"],
        "state_probe_per_class": int(ds["state_probe_per_class"]),
        "condition": condition,
        "duplicate_remove_count": int(ds.get("duplicate_remove_count", 9000)) if condition == "duplicate" else 0,
        "seed": int(seed) if condition != "clean" else 2025,
    })


def warmup_fingerprint(cfg: Dict[str, Any], condition: str, arch: str, seed: int) -> str:
    tr = cfg["training"]
    sc = cfg["scoring"]
    return compute_fingerprint({
        "accounting_version": 2,
        "split_fp": split_fingerprint(cfg, condition, seed),
        "arch": arch,
        "seed": int(seed),
        "warmup_epochs": int(tr["warmup_epochs"]),
        "total_epochs": int(tr["total_epochs"]),
        "batch_size": int(tr["batch_size"]),
        "lr": float(tr["lr"]),
        "momentum": float(tr.get("momentum", 0.9)),
        "weight_decay": float(tr.get("weight_decay", 5e-4)),
        "lr_scheduler": str(tr.get("lr_scheduler", "cosine")),
        "neighbor_sample_size": int(sc.get("neighbor_sample_size", 256)),
        "neighbor_top_k": int(sc.get("neighbor_top_k", 10)),
        "clusters_per_class": int(sc.get("clusters_per_class", 5)),
        "age_cap": int(sc.get("age_cap", 20)),
    })


def ppo_fingerprint(
    cfg: Dict[str, Any],
    budget_ratio: float,
    variant: str,
    interval: int,
    ppo_seed: int,
) -> str:
    return compute_fingerprint({
        "accounting_version": 2,
        "split_fp": split_fingerprint(cfg, "clean", 42),
        "proxy_arch": cfg["model"].get("proxy_arch", "proxy_cnn"),
        "proxy": cfg["proxy"],
        "ppo": cfg["ppo"],
        "scoring": cfg["scoring"],
        "budget_ratio": round(float(budget_ratio), 6),
        "variant": variant,
        "interval": int(interval),
        "ppo_seed": int(ppo_seed),
    })


def run_fingerprint(
    cfg: Dict[str, Any],
    condition: str,
    method: str,
    budget_ratio: float,
    variant: str,
    classifier_seed: int,
    ppo_fp: Optional[str] = None,
    ppo_ckpt_sha256: Optional[str] = None,
) -> str:
    return compute_fingerprint({
        "accounting_version": 2,
        "split_fp": split_fingerprint(cfg, condition, classifier_seed),
        "formal_arch": cfg["model"].get("formal_arch", "resnet18"),
        "training": cfg["training"],
        "scoring": cfg["scoring"],
        "method": method,
        "budget_ratio": round(float(budget_ratio), 6),
        "variant": variant,
        "classifier_seed": int(classifier_seed),
        "ppo_fp": ppo_fp,
        "ppo_ckpt_sha256": ppo_ckpt_sha256,
    })
