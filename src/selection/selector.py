"""Sample selection with class/cluster quota allocation, exploration, and baseline selectors."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def allocate_quotas_largest_remainder(
    total_quota: int,
    capacities: Sequence[int],
) -> List[int]:
    """Allocate `total_quota` proportionally to group capacities using largest-remainder method.

    Respects per-group capacity caps and redistributes any overflow cleanly.
    """
    caps = np.asarray(capacities, dtype=np.int64)
    n_groups = len(caps)
    if n_groups == 0 or total_quota <= 0:
        return [0] * n_groups

    total_cap = int(caps.sum())
    target = min(int(total_quota), total_cap)
    if target == total_cap:
        return caps.tolist()

    raw = caps.astype(np.float64) * (target / float(total_cap))
    alloc = np.minimum(np.floor(raw).astype(np.int64), caps)
    rem = int(target - alloc.sum())

    if rem > 0:
        order = np.argsort(-(raw - np.floor(raw)), kind="mergesort")
        for idx in order:
            if rem <= 0:
                break
            if alloc[idx] < caps[idx]:
                alloc[idx] += 1
                rem -= 1

    return alloc.tolist()


def _select_from_group(
    group_ids: np.ndarray,
    group_scores: np.ndarray,
    quota: int,
    explore_ratio: float,
    rng: np.random.Generator,
) -> List[int]:
    """Select `quota` unique IDs from `group_ids`: top-(1-explore_ratio) + random exploration."""
    n = len(group_ids)
    quota = min(int(quota), n)
    if quota <= 0:
        return []
    if quota == n:
        return group_ids.tolist()

    n_explore = int(round(quota * float(explore_ratio)))
    n_explore = min(n_explore, quota)
    n_top = quota - n_explore

    # Break ties randomly via tiny jitter so identical scores don't bias toward low IDs
    jitter = rng.uniform(0.0, 1e-7, size=n)
    order = np.argsort(-(group_scores + jitter), kind="mergesort")
    top_selected = group_ids[order[:n_top]].tolist()

    if n_explore > 0:
        remaining = group_ids[order[n_top:]]
        exp_selected = rng.choice(remaining, size=n_explore, replace=False).tolist()
        return top_selected + exp_selected
    return top_selected


def select_weighted_samples(
    scores_matrix: np.ndarray,
    weights: Sequence[float],
    labels: np.ndarray,
    cluster_ids: np.ndarray,
    num_classes: int,
    num_select: int,
    explore_ratio: float,
    rng: np.random.Generator,
    use_cluster_quota: bool = True,
    global_topk: bool = False,
) -> Tuple[List[int], Dict[str, float]]:
    """Select `num_select` unique pool IDs using weighted 4-metric scores and quota rules."""
    w = np.asarray(weights, dtype=np.float32)
    total_scores = scores_matrix @ w
    n_pool = len(labels)
    num_select = min(int(num_select), n_pool)

    if num_select <= 0:
        return [], {"num_selected": 0}

    selected: List[int] = []
    if global_topk:
        all_ids = np.arange(n_pool, dtype=np.int64)
        selected = _select_from_group(all_ids, total_scores, num_select, explore_ratio, rng)
    else:
        class_groups: List[np.ndarray] = [np.where(labels == c)[0] for c in range(num_classes)]
        class_caps = [len(g) for g in class_groups]
        class_quotas = allocate_quotas_largest_remainder(num_select, class_caps)

        for c, (cls_ids, cls_q) in enumerate(zip(class_groups, class_quotas)):
            if cls_q <= 0:
                continue
            if not use_cluster_quota:
                selected.extend(
                    _select_from_group(cls_ids, total_scores[cls_ids], cls_q, explore_ratio, rng)
                )
            else:
                cls_clusters = cluster_ids[cls_ids]
                unique_clusters = np.unique(cls_clusters)
                sub_groups = [cls_ids[cls_clusters == cid] for cid in unique_clusters]
                sub_caps = [len(sg) for sg in sub_groups]
                sub_quotas = allocate_quotas_largest_remainder(cls_q, sub_caps)
                for sg, sq in zip(sub_groups, sub_quotas):
                    if sq > 0:
                        selected.extend(
                            _select_from_group(sg, total_scores[sg], sq, explore_ratio, rng)
                        )

    if len(selected) != len(set(selected)):
        raise RuntimeError("Duplicate sample IDs detected in selection output!")

    stats = {
        "num_selected": len(selected),
        "mean_selected_score": float(total_scores[selected].mean()) if selected else 0.0,
    }
    return selected, stats


def select_random_stratified(
    labels: np.ndarray,
    num_classes: int,
    num_select: int,
    rng: np.random.Generator,
) -> List[int]:
    """Stratified uniform random selection without replacement (Random Static / Random Dynamic)."""
    class_groups = [np.where(labels == c)[0] for c in range(num_classes)]
    class_quotas = allocate_quotas_largest_remainder(num_select, [len(g) for g in class_groups])
    selected: List[int] = []
    for cls_ids, q in zip(class_groups, class_quotas):
        if q > 0:
            selected.extend(rng.choice(cls_ids, size=q, replace=False).tolist())
    return selected


def select_el2n_static(
    el2n_scores: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    num_select: int,
    rng: np.random.Generator,
) -> List[int]:
    """Static EL2N selection (stratified by class, top EL2N within each class)."""
    class_groups = [np.where(labels == c)[0] for c in range(num_classes)]
    class_quotas = allocate_quotas_largest_remainder(num_select, [len(g) for g in class_groups])
    selected: List[int] = []
    for cls_ids, q in zip(class_groups, class_quotas):
        if q > 0:
            selected.extend(
                _select_from_group(cls_ids, el2n_scores[cls_ids], q, explore_ratio=0.0, rng=rng)
            )
    return selected
