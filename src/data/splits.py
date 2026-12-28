"""Stratified data splitting, state probe selection, label noise, and duplicate pool manifests."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.selection.selector import allocate_quotas_largest_remainder
from src.utils.config import split_fingerprint
from src.utils.logging_utils import load_json, save_json
from src.utils.paths import PathManager


def stratified_split_indices(
    labels: np.ndarray,
    sizes: Tuple[int, int, int],
    seed: int = 0,
) -> Tuple[List[int], List[int], List[int]]:
    """Stratified 3-way split of indices by label into (train_pool, ctrl_val, model_val)."""
    rng = np.random.default_rng(seed)
    n_total = len(labels)
    s_train, s_ctrl, s_model = sizes
    if s_train + s_ctrl + s_model > n_total:
        raise ValueError(
            f"Requested split sizes {sizes} exceed dataset size {n_total}."
        )

    classes = np.unique(labels)
    cls_buckets = []
    for c in classes:
        cls_indices = np.where(labels == c)[0].copy()
        rng.shuffle(cls_indices)
        cls_buckets.append(cls_indices)

    caps_all = [len(b) for b in cls_buckets]
    ctrl_counts = allocate_quotas_largest_remainder(s_ctrl, caps_all)
    rem_after_ctrl = [c - k for c, k in zip(caps_all, ctrl_counts)]
    model_counts = allocate_quotas_largest_remainder(s_model, rem_after_ctrl)
    rem_after_model = [c - k for c, k in zip(rem_after_ctrl, model_counts)]
    train_counts = allocate_quotas_largest_remainder(s_train, rem_after_model)

    train_idx: List[int] = []
    ctrl_idx: List[int] = []
    model_idx: List[int] = []

    for bucket, n_ctrl_c, n_model_c, n_train_c in zip(cls_buckets, ctrl_counts, model_counts, train_counts):
        ctrl_idx.extend(bucket[:n_ctrl_c].tolist())
        model_idx.extend(bucket[n_ctrl_c : n_ctrl_c + n_model_c].tolist())
        train_idx.extend(bucket[n_ctrl_c + n_model_c : n_ctrl_c + n_model_c + n_train_c].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(ctrl_idx)
    rng.shuffle(model_idx)
    return train_idx, ctrl_idx, model_idx


def select_stratified_subset(
    pool_labels: np.ndarray,
    total_count: int,
    seed: int = 0,
) -> List[int]:
    """Select stratified pool-local indices (0..len(pool_labels)-1) of exact `total_count`."""
    rng = np.random.default_rng(seed)
    classes = np.unique(pool_labels)
    per_class = total_count // len(classes)
    rem = total_count % len(classes)
    selected: List[int] = []
    for i, c in enumerate(classes):
        cls_local = np.where(pool_labels == c)[0].copy()
        rng.shuffle(cls_local)
        take = min(len(cls_local), per_class + (1 if i < rem else 0))
        selected.extend(cls_local[:take].tolist())
    rng.shuffle(selected)
    return selected


def build_clean_split_manifest(
    raw_train_labels: np.ndarray,
    split_sizes: Dict[str, int],
    state_probe_per_class: int,
    num_classes: int,
    split_seed: int = 2025,
) -> Dict[str, Any]:
    """Build clean stratified split manifest shared by all methods."""
    train_idx, ctrl_idx, model_idx = stratified_split_indices(
        raw_train_labels,
        (
            int(split_sizes["train_pool"]),
            int(split_sizes["ctrl_val"]),
            int(split_sizes["model_val"]),
        ),
        seed=split_seed,
    )
    pool_labels = raw_train_labels[train_idx]
    probe_total = min(len(train_idx), int(state_probe_per_class) * int(num_classes))
    state_probe_pool_ids = select_stratified_subset(
        pool_labels, total_count=probe_total, seed=split_seed + 1
    )

    return {
        "condition": "clean",
        "split_seed": split_seed,
        "train_raw_indices": train_idx,
        "ctrl_val_raw_indices": ctrl_idx,
        "model_val_raw_indices": model_idx,
        "train_labels": pool_labels.tolist(),
        "clean_labels": pool_labels.tolist(),
        "is_noisy": [False] * len(train_idx),
        "source_ids": list(range(len(train_idx))),
        "state_probe_pool_ids": state_probe_pool_ids,
    }


def apply_label_noise_manifest(
    clean_manifest: Dict[str, Any],
    noise_rate: float,
    num_classes: int,
    seed: int,
) -> Dict[str, Any]:
    """Corrupt `noise_rate` fraction of train_pool labels to random OTHER classes.

    Validation and test labels remain untouched. Clean labels & is_noisy are stored
    strictly for post-hoc evaluation/statistics.
    """
    rng = np.random.default_rng(seed + 777)
    clean_labels = np.asarray(clean_manifest["clean_labels"], dtype=np.int64)
    n = len(clean_labels)
    n_noisy = int(round(n * noise_rate))
    noisy_positions = set(rng.choice(n, size=n_noisy, replace=False).tolist())

    noisy_labels = clean_labels.copy()
    is_noisy = [False] * n
    for idx in noisy_positions:
        orig = int(clean_labels[idx])
        choices = [c for c in range(num_classes) if c != orig]
        noisy_labels[idx] = int(rng.choice(choices))
        is_noisy[idx] = True

    manifest = dict(clean_manifest)
    manifest["condition"] = f"noise_{int(round(noise_rate * 100))}"
    manifest["noise_rate"] = float(noise_rate)
    manifest["noise_seed"] = int(seed)
    manifest["train_labels"] = noisy_labels.tolist()
    manifest["is_noisy"] = is_noisy
    return manifest


def apply_duplicate_manifest(
    clean_manifest: Dict[str, Any],
    remove_count: int,
    seed: int,
) -> Dict[str, Any]:
    """Remove `remove_count` records stratified by class and replace with same-class duplicates.

    Resulting pool keeps the same total length (e.g., 45,000), with (N - remove_count)
    unique source_ids. `source_id` is stored only for post-hoc coverage/duplication analysis.
    """
    rng = np.random.default_rng(seed + 888)
    raw_indices = np.asarray(clean_manifest["train_raw_indices"], dtype=np.int64)
    clean_labels = np.asarray(clean_manifest["clean_labels"], dtype=np.int64)
    classes = np.unique(clean_labels)
    per_class_remove = remove_count // len(classes)
    rem = remove_count % len(classes)

    new_raw_indices: List[int] = []
    new_labels: List[int] = []
    new_source_ids: List[int] = []

    for i, c in enumerate(classes):
        cls_pos = np.where(clean_labels == c)[0].copy()
        rng.shuffle(cls_pos)
        n_rem = min(len(cls_pos) - 1, per_class_remove + (1 if i < rem else 0))
        kept = cls_pos[n_rem:]
        dup_sources = rng.choice(kept, size=n_rem, replace=True)

        for pos in kept:
            new_raw_indices.append(int(raw_indices[pos]))
            new_labels.append(int(clean_labels[pos]))
            new_source_ids.append(int(pos))
        for pos in dup_sources:
            new_raw_indices.append(int(raw_indices[pos]))
            new_labels.append(int(clean_labels[pos]))
            new_source_ids.append(int(pos))

    perm = rng.permutation(len(new_raw_indices))
    new_raw_indices = [new_raw_indices[i] for i in perm]
    new_labels = [new_labels[i] for i in perm]
    new_source_ids = [new_source_ids[i] for i in perm]

    # Re-sample state probe stratified on the new duplicate pool
    orig_probe_size = len(clean_manifest["state_probe_pool_ids"])
    probe_ids = select_stratified_subset(
        np.asarray(new_labels, dtype=np.int64), total_count=orig_probe_size, seed=seed + 889
    )

    manifest = dict(clean_manifest)
    manifest["condition"] = "duplicate"
    manifest["duplicate_remove_count"] = int(remove_count)
    manifest["duplicate_seed"] = int(seed)
    manifest["train_raw_indices"] = new_raw_indices
    manifest["train_labels"] = new_labels
    manifest["clean_labels"] = new_labels
    manifest["is_noisy"] = [False] * len(new_raw_indices)
    manifest["source_ids"] = new_source_ids
    manifest["state_probe_pool_ids"] = probe_ids
    return manifest


def get_or_create_split_manifest(
    cfg: Dict[str, Any],
    paths: PathManager,
    raw_train_labels: np.ndarray,
    condition: str = "clean",
    seed: int = 42,
) -> Dict[str, Any]:
    """Load existing split manifest if present, otherwise generate and save it."""
    ds_cfg = cfg["dataset"]
    dataset_name = ds_cfg["name"]
    clean_path = paths.split_manifest_path(dataset_name, "clean", seed)
    clean_fp = split_fingerprint(cfg, "clean", seed)

    clean_manifest = None
    if clean_path.exists():
        cand = load_json(clean_path)
        if cand.get("fingerprint") == clean_fp:
            clean_manifest = cand
    if clean_manifest is None:
        clean_manifest = build_clean_split_manifest(
            raw_train_labels=raw_train_labels,
            split_sizes=ds_cfg["split_sizes"],
            state_probe_per_class=int(ds_cfg["state_probe_per_class"]),
            num_classes=int(ds_cfg["num_classes"]),
            split_seed=2025,
        )
        clean_manifest["fingerprint"] = clean_fp
        save_json(clean_manifest, clean_path)

    if condition == "clean":
        return clean_manifest

    cond_path = paths.split_manifest_path(dataset_name, condition, seed)
    cond_fp = split_fingerprint(cfg, condition, seed)
    if cond_path.exists():
        cand = load_json(cond_path)
        if cand.get("fingerprint") == cond_fp:
            return cand

    if condition.startswith("noise_"):
        pct = int(condition.split("_")[1])
        manifest = apply_label_noise_manifest(
            clean_manifest,
            noise_rate=pct / 100.0,
            num_classes=int(ds_cfg["num_classes"]),
            seed=seed,
        )
    elif condition == "duplicate":
        manifest = apply_duplicate_manifest(
            clean_manifest,
            remove_count=int(ds_cfg.get("duplicate_remove_count", 9000)),
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported dataset condition: {condition}")

    manifest["fingerprint"] = cond_fp
    save_json(manifest, cond_path)
    return manifest
