"""Warmup feature extraction, sampled-neighbor low-redundancy score, and within-class clustering."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from src.data.datasets import IndexedPoolDataset, make_loader


@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    dataset: IndexedPoolDataset,
    batch_size: int,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, int]:
    """Extract L2-normalized penultimate features for all samples in `dataset`."""
    was_training = model.training
    model.eval()
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, cfg=cfg)
    n = len(dataset)
    feats_list = []
    sample_ids_list = []

    for images, _, sample_ids, _ in loader:
        images = images.to(device, non_blocking=True)
        feats = model.forward_features(images)
        feats = F.normalize(feats.float(), p=2, dim=1)
        feats_list.append(feats.cpu().numpy())
        sample_ids_list.append(sample_ids.numpy())

    if was_training:
        model.train()

    all_feats = np.concatenate(feats_list, axis=0)
    all_ids = np.concatenate(sample_ids_list, axis=0)
    ordered = np.zeros_like(all_feats)
    ordered[all_ids] = all_feats
    return ordered, n


def compute_low_redundancy_and_clusters(
    embeddings: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    neighbor_sample_size: int = 256,
    neighbor_top_k: int = 10,
    clusters_per_class: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-sample low-redundancy score (via sampled same-class neighbors) and within-class clusters."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    low_redundancy = np.ones(n, dtype=np.float32)
    cluster_ids = np.zeros(n, dtype=np.int32)

    for c in range(num_classes):
        cls_idx = np.where(labels == c)[0]
        n_c = len(cls_idx)
        if n_c == 0:
            continue
        cls_emb = embeddings[cls_idx]  # Already L2-normalized

        # 1. Sampled-neighbor low-redundancy score (avoids full O(N^2))
        if n_c == 1:
            low_redundancy[cls_idx[0]] = 1.0
        else:
            cand_size = min(n_c - 1, int(neighbor_sample_size))
            k = min(cand_size, int(neighbor_top_k))
            if n_c <= neighbor_sample_size + 1:
                sim_mat = cls_emb @ cls_emb.T
                np.fill_diagonal(sim_mat, -2.0)
                top_sims = np.partition(sim_mat, n_c - k, axis=1)[:, -k:]
                mean_sim = top_sims.mean(axis=1)
                low_redundancy[cls_idx] = (1.0 - mean_sim).astype(np.float32)
            else:
                for local_i in range(n_c):
                    # Draw candidate neighbors without self
                    cands = rng.integers(0, n_c - 1, size=cand_size)
                    cands = np.where(cands >= local_i, cands + 1, cands)
                    sims = cls_emb[cands] @ cls_emb[local_i]
                    if k < len(sims):
                        top_k = np.partition(sims, len(sims) - k)[-k:]
                    else:
                        top_k = sims
                    low_redundancy[cls_idx[local_i]] = float(1.0 - top_k.mean())

        # 2. Within-class K-Means clustering for quota allocation
        n_clusters = min(int(clusters_per_class), n_c)
        if n_clusters <= 1:
            cluster_ids[cls_idx] = 0
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")
                km = KMeans(n_clusters=n_clusters, n_init=5, random_state=int(seed + c))
                assigned = km.fit_predict(cls_emb)
            cluster_ids[cls_idx] = assigned.astype(np.int32)

    return low_redundancy, cluster_ids
