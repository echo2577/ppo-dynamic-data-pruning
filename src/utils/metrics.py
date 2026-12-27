"""Classification metrics, paired comparison stats, and cost break-even calculation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np


def compute_accuracy_and_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> Tuple[float, float]:
    """Compute overall top-1 accuracy and unweighted Macro-F1 across all classes."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        return 0.0, 0.0
    acc = float((y_true == y_pred).mean())

    f1_sum = 0.0
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
    macro_f1 = f1_sum / float(num_classes)
    return acc, macro_f1


def summarize_seeds(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "n": int(len(arr))}


def compute_breakeven_reuse(
    extra_one_time_cost_sec: float,
    reference_deploy_sec: float,
    method_deploy_sec: float,
) -> Optional[Dict[str, float]]:
    """Compute break-even reuse count M if per-deploy time is lower than reference."""
    saving_per_deploy = reference_deploy_sec - method_deploy_sec
    if saving_per_deploy <= 0.0 or extra_one_time_cost_sec <= 0.0:
        return None
    exact_m = extra_one_time_cost_sec / saving_per_deploy
    # First integer count strictly saving time (exact tie is break-even, so floor + 1)
    first_saving_int = int(math.floor(exact_m)) + 1
    return {
        "saving_per_deploy_sec": round(saving_per_deploy, 4),
        "breakeven_exact": round(exact_m, 4),
        "breakeven_int": first_saving_int,
    }
