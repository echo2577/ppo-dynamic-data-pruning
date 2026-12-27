"""Episode-aware rollout buffer and GAE advantage computation for PPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    log_prob: float
    value: float
    reward: float
    next_state: np.ndarray
    done: bool          # True when episode finished naturally or budget exhausted
    truncated: bool     # True when paused mid-episode solely because buffer reached rollout_size
    episode_id: int


class RolloutBuffer:
    """Stores RL step transitions and computes GAE strictly without crossing episode boundaries."""

    def __init__(self):
        self.transitions: List[Transition] = []

    def __len__(self) -> int:
        return len(self.transitions)

    def clear(self) -> None:
        self.transitions.clear()

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        truncated: bool,
        episode_id: int,
    ) -> None:
        self.transitions.append(
            Transition(
                state=np.asarray(state, dtype=np.float32).copy(),
                action=np.asarray(action, dtype=np.float32).copy(),
                log_prob=float(log_prob),
                value=float(value),
                reward=float(reward),
                next_state=np.asarray(next_state, dtype=np.float32).copy(),
                done=bool(done),
                truncated=bool(truncated),
                episode_id=int(episode_id),
            )
        )

    def compute_returns_and_advantages(
        self,
        gamma: float,
        gae_lambda: float,
        value_fn: Callable[[np.ndarray], float],
    ) -> Dict[str, np.ndarray]:
        """Compute GAE advantages and value targets respecting episode boundaries.

        - If `done` is True: bootstrap value is 0.0.
        - If `truncated` is True (buffer full mid-episode): bootstrap with `value_fn(next_state)`.
        - Never carries GAE across two different `episode_id`s.
        """
        n = len(self.transitions)
        if n == 0:
            raise RuntimeError("Cannot compute GAE on an empty RolloutBuffer.")

        states = np.stack([t.state for t in self.transitions], axis=0).astype(np.float32)
        actions = np.stack([t.action for t in self.transitions], axis=0).astype(np.float32)
        old_log_probs = np.array([t.log_prob for t in self.transitions], dtype=np.float32)
        values = np.array([t.value for t in self.transitions], dtype=np.float32)
        rewards = np.array([t.reward for t in self.transitions], dtype=np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0

        for i in reversed(range(n)):
            tr = self.transitions[i]
            is_last_of_segment = (
                tr.done
                or tr.truncated
                or i == n - 1
                or self.transitions[i + 1].episode_id != tr.episode_id
            )
            if is_last_of_segment:
                gae = 0.0
                if tr.done:
                    next_val = 0.0
                else:
                    next_val = float(value_fn(tr.next_state))
            else:
                next_val = float(self.transitions[i + 1].value)

            delta = tr.reward + gamma * next_val - tr.value
            gae = delta + gamma * gae_lambda * (0.0 if is_last_of_segment else gae)
            advantages[i] = gae

        returns = advantages + values
        return {
            "states": states,
            "actions": actions,
            "old_log_probs": old_log_probs,
            "values": values,
            "rewards": rewards,
            "advantages": advantages,
            "returns": returns,
        }
