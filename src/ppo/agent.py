"""PPO-Clip agent with 2x128 Tanh Actor/Critic MLPs and softmax weight parameterization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from src.ppo.buffer import RolloutBuffer
from src.ppo.state import StateNormalizer


def _build_mlp(in_dim: int, hidden_dim: int, num_layers: int, out_dim: int) -> nn.Sequential:
    layers = []
    cur = in_dim
    for _ in range(num_layers):
        layers.append(nn.Linear(cur, hidden_dim))
        layers.append(nn.Tanh())
        cur = hidden_dim
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class ActorNetwork(nn.Module):
    """Outputs Gaussian mean for `action_dim` raw logits plus learnable `log_std`."""

    def __init__(self, state_dim: int, action_dim: int = 3, hidden_dim: int = 128, num_layers: int = 2, init_log_std: float = 0.0):
        super().__init__()
        self.net = _build_mlp(state_dim, hidden_dim, num_layers, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

    def distribution(self, states: torch.Tensor) -> Normal:
        mean = self.net(states)
        std = torch.exp(self.log_std.clamp(-4.0, 2.0)).expand_as(mean)
        return Normal(mean, std)


class CriticNetwork(nn.Module):
    """Estimates scalar state value V(s)."""

    def __init__(self, state_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.net = _build_mlp(state_dim, hidden_dim, num_layers, 1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states).squeeze(-1)


def raw_action_to_weights(raw_action: np.ndarray, disable_low_redundancy: bool = False) -> np.ndarray:
    """Append 0 and apply softmax to get valid 4-metric weights summing to 1.

    Order: [EL2N, Entropy, Age, LowRedundancy].
    When `disable_low_redundancy` is True (Experiment 4 ablation), raw_action has dim=2 ->
    append 0 -> softmax over 3 active metrics -> append 0.0 for LowRedundancy.
    """
    a = np.asarray(raw_action, dtype=np.float64)
    logits = np.concatenate([a, np.array([0.0], dtype=np.float64)])
    logits = logits - np.max(logits)
    exp_l = np.exp(logits)
    probs = (exp_l / np.sum(exp_l)).astype(np.float32)
    if disable_low_redundancy:
        return np.array([probs[0], probs[1], probs[2], 0.0], dtype=np.float32)
    return probs


def compute_effective_gamma(base_gamma: float, decision_interval: int, reference_interval: int = 5) -> float:
    """Scale discount factor gamma when comparing decision intervals (Plan Sec 3.6)."""
    return float(base_gamma) ** (float(decision_interval) / float(max(1, reference_interval)))


class PPOAgent:
    """PPO-Clip agent with independent Actor & Critic optimizers and serializable StateNormalizer."""

    def __init__(
        self,
        state_dim: int = 3,
        action_dim: int = 3,
        disable_low_redundancy: bool = False,
        ppo_cfg: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ):
        cfg = ppo_cfg or {}
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.disable_low_redundancy = bool(disable_low_redundancy)
        self.device = device or torch.device("cpu")

        hidden_dim = int(cfg.get("hidden_dim", 128))
        num_layers = int(cfg.get("num_layers", 2))
        init_log_std = float(cfg.get("init_log_std", 0.0))

        self.actor = ActorNetwork(self.state_dim, self.action_dim, hidden_dim, num_layers, init_log_std).to(self.device)
        self.critic = CriticNetwork(self.state_dim, hidden_dim, num_layers).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(cfg.get("actor_lr", 3e-4)))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(cfg.get("critic_lr", 1e-3)))

        self.clip_eps = float(cfg.get("clip_eps", 0.2))
        self.value_loss_coef = float(cfg.get("value_loss_coef", 0.5))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.01))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 0.5))
        self.minibatch_size = int(cfg.get("minibatch_size", 32))
        self.update_epochs = int(cfg.get("update_epochs", 4))
        self.target_kl = float(cfg.get("target_kl", 0.01))
        self.eval_stochastic = bool(cfg.get("eval_stochastic", True))

        self.state_normalizer = StateNormalizer(dim=self.state_dim)

    @torch.no_grad()
    def act(
        self,
        raw_state: np.ndarray,
        stochastic: bool = True,
        update_normalizer: bool = False,
        torch_generator: Optional[torch.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Select raw action and 4-metric weights.

        Returns `(norm_state, raw_action, weights_4d, log_prob, value)`.
        """
        norm_state = self.state_normalizer.normalize(raw_state, update_stats=update_normalizer)
        s_t = torch.from_numpy(norm_state).unsqueeze(0).to(self.device)
        dist = self.actor.distribution(s_t)

        if stochastic:
            if torch_generator is not None:
                eps = torch.randn(dist.mean.shape, generator=torch_generator, device="cpu").to(self.device)
                action_t = dist.mean + dist.stddev * eps
            else:
                action_t = dist.sample()
        else:
            action_t = dist.mean

        log_prob = float(dist.log_prob(action_t).sum(dim=-1).item())
        value = float(self.critic(s_t).item())
        raw_action = action_t.squeeze(0).cpu().numpy().astype(np.float32)
        weights_4d = raw_action_to_weights(raw_action, disable_low_redundancy=self.disable_low_redundancy)
        return norm_state, raw_action, weights_4d, log_prob, value

    @torch.no_grad()
    def predict_value(self, norm_state: np.ndarray) -> float:
        s_t = torch.from_numpy(np.asarray(norm_state, dtype=np.float32)).unsqueeze(0).to(self.device)
        return float(self.critic(s_t).item())

    def evaluate_actions(
        self,
        states_t: torch.Tensor,
        actions_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.actor.distribution(states_t)
        log_probs = dist.log_prob(actions_t).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic(states_t)
        return log_probs, entropy, values

    def update(
        self,
        buffer: RolloutBuffer,
        gamma: float,
        gae_lambda: float,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, float]:
        """Run PPO-Clip update epochs on the collected rollout buffer."""
        batch = buffer.compute_returns_and_advantages(
            gamma=gamma,
            gae_lambda=gae_lambda,
            value_fn=self.predict_value,
        )
        states_t = torch.from_numpy(batch["states"]).to(self.device)
        actions_t = torch.from_numpy(batch["actions"]).to(self.device)
        old_lp_t = torch.from_numpy(batch["old_log_probs"]).to(self.device)
        returns_t = torch.from_numpy(batch["returns"]).to(self.device)
        adv_t = torch.from_numpy(batch["advantages"]).to(self.device)

        if len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        n = len(states_t)
        mb = min(self.minibatch_size, n)
        rng = rng or np.random.default_rng(0)

        actor_losses, critic_losses, entropies, clip_fracs, approx_kls = [], [], [], [], []
        kl_triggered = False

        for _ in range(self.update_epochs):
            perm = rng.permutation(n)
            for start in range(0, n, mb):
                idx = torch.from_numpy(perm[start : start + mb]).long().to(self.device)
                new_lp, ent, vals = self.evaluate_actions(states_t[idx], actions_t[idx])

                log_ratio = new_lp - old_lp_t[idx]
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > self.clip_eps).float().mean().item())

                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * ent.mean()
                critic_loss = self.value_loss_coef * ((vals - returns_t[idx]) ** 2).mean()

                self.actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                self.critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                actor_losses.append(float(actor_loss.item()))
                critic_losses.append(float(critic_loss.item()))
                entropies.append(float(ent.mean().item()))
                clip_fracs.append(clip_frac)
                approx_kls.append(approx_kl)

            if approx_kls and approx_kls[-1] > 1.5 * self.target_kl:
                kl_triggered = True
                break

        return {
            "num_transitions": n,
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "approx_kl": float(np.mean(approx_kls)),
            "kl_early_stop": float(kl_triggered),
            "mean_reward": float(batch["rewards"].mean()),
            "std_reward": float(batch["rewards"].std()),
        }

    def freeze(self) -> None:
        self.state_normalizer.frozen = True
        self.actor.eval()
        self.critic.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        for p in self.critic.parameters():
            p.requires_grad_(False)

    def save_checkpoint(self, path: str | Path, meta: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "disable_low_redundancy": self.disable_low_redundancy,
            "eval_stochastic": self.eval_stochastic,
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "state_normalizer": self.state_normalizer.state_dict(),
            "meta": meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: torch.device,
        ppo_cfg: Optional[Dict[str, Any]] = None,
        freeze_policy: bool = True,
    ) -> Tuple["PPOAgent", Dict[str, Any]]:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = cls(
            state_dim=int(ckpt["state_dim"]),
            action_dim=int(ckpt["action_dim"]),
            disable_low_redundancy=bool(ckpt.get("disable_low_redundancy", False)),
            ppo_cfg=ppo_cfg,
            device=device,
        )
        agent.eval_stochastic = bool(ckpt.get("eval_stochastic", True))
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        agent.critic.load_state_dict(ckpt["critic_state_dict"])
        agent.state_normalizer = StateNormalizer.from_state_dict(ckpt["state_normalizer"])
        if freeze_policy:
            agent.freeze()
        return agent, ckpt.get("meta", {})
