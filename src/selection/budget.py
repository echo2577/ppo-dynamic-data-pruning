"""Exact cumulative sample-use budget planner and tracker."""

from __future__ import annotations

from typing import Dict, List, Tuple


class BudgetTracker:
    """Tracks sample-use budget (warmup + dynamic/static training) and forward-pass counts.

    Plan Sec 3.4 & 4:
    - 1 sample used in 1 training epoch counts as 1 sample use.
    - Warmup sample uses are deducted from total budget first.
    - Remaining budget is distributed evenly across remaining epochs; any rounding
      remainder is absorbed in the final epoch so total uses never exceed the budget.
    """

    def __init__(
        self,
        pool_size: int,
        total_epochs: int,
        warmup_epochs: int,
        budget_ratio: float,
        decision_interval: int,
    ):
        self.pool_size = int(pool_size)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.budget_ratio = float(budget_ratio)
        self.decision_interval = max(1, int(decision_interval))

        self.full_reference_budget = self.pool_size * self.total_epochs
        self.target_budget = int(round(self.budget_ratio * self.full_reference_budget))
        self.warmup_budget = self.pool_size * self.warmup_epochs
        if self.warmup_budget > self.target_budget:
            raise ValueError(
                f"Warmup sample uses ({self.warmup_budget}) exceed target budget ({self.target_budget})."
            )

        self.used_train_samples = 0
        self.extra_scoring_train_samples = 0  # e.g., static EL2N scoring model training
        self.scoring_forward_passes = 0
        self.state_probe_forward_passes = 0
        self.cycle_retention_rates: List[float] = []

    @property
    def remaining_budget(self) -> int:
        return max(0, self.target_budget - self.used_train_samples - self.extra_scoring_train_samples)

    def plan_post_warmup_cycles(self) -> List[Tuple[int, int]]:
        """Return list of `(cycle_epochs, num_samples_per_epoch)` for post-warmup cycles.

        Guarantees `sum(cycle_epochs * num_samples_per_epoch) <= remaining_post_warmup_budget`
        and uses the last epoch to absorb any integer-division remainder cleanly.
        """
        rem_epochs = self.total_epochs - self.warmup_epochs
        if rem_epochs <= 0:
            return []
        rem_budget = self.target_budget - self.warmup_budget - self.extra_scoring_train_samples
        if rem_budget <= 0:
            return []

        base_per_epoch = min(self.pool_size, rem_budget // rem_epochs)
        leftover = rem_budget - base_per_epoch * rem_epochs

        # Build cycles of length `decision_interval`
        cycles: List[Tuple[int, int]] = []
        ep_left = rem_epochs
        while ep_left > 0:
            c_ep = min(self.decision_interval, ep_left)
            ep_left -= c_ep
            if ep_left == 0 and leftover > 0:
                # Split last cycle if leftover > 0 so only the very last epoch absorbs remainder
                if c_ep > 1:
                    cycles.append((c_ep - 1, base_per_epoch))
                    last_n = min(self.pool_size, base_per_epoch + leftover)
                    cycles.append((1, last_n))
                else:
                    last_n = min(self.pool_size, base_per_epoch + leftover)
                    cycles.append((1, last_n))
            else:
                cycles.append((c_ep, base_per_epoch))
        return cycles

    def record_train_uses(self, count: int) -> None:
        self.used_train_samples += int(count)

    def record_cycle_retention(self, num_selected: int) -> None:
        self.cycle_retention_rates.append(num_selected / float(self.pool_size))

    def summary(self, unique_samples_seen: int) -> Dict[str, object]:
        total_method_samples = self.used_train_samples + self.extra_scoring_train_samples
        mean_ret = (
            float(sum(self.cycle_retention_rates) / len(self.cycle_retention_rates))
            if self.cycle_retention_rates
            else 0.0
        )
        return {
            "budget_ratio_target": self.budget_ratio,
            "target_budget_samples": self.target_budget,
            "actual_train_samples": self.used_train_samples,
            "extra_scoring_train_samples": self.extra_scoring_train_samples,
            "total_method_train_samples": total_method_samples,
            "actual_budget_ratio": round(total_method_samples / float(self.full_reference_budget), 6),
            "scoring_forward_passes": self.scoring_forward_passes,
            "state_probe_forward_passes": self.state_probe_forward_passes,
            "unique_samples_seen": int(unique_samples_seen),
            "unique_coverage_ratio": round(unique_samples_seen / float(self.pool_size), 6),
            "mean_cycle_retention_rate": round(mean_ret, 6),
        }
