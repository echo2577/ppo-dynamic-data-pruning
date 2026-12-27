"""Stage 1: PPO policy learning across multiple short ProxyCNN episodes."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from src.data.datasets import DatasetBundle, make_loader
from src.data.splits import select_stratified_subset
from src.engine.trainer import build_optimizer_and_scheduler, evaluate_classifier, train_one_epoch
from src.models.factory import build_model
from src.ppo.agent import PPOAgent, compute_effective_gamma
from src.ppo.buffer import RolloutBuffer
from src.ppo.state import StateExtractor
from src.scoring.cache import ScoreCache
from src.scoring.features import compute_low_redundancy_and_clusters, extract_embeddings
from src.selection.budget import BudgetTracker
from src.selection.selector import select_weighted_samples
from src.utils.config import ppo_fingerprint, should_use_amp
from src.utils.logging_utils import JsonlLogger, PhaseTimer, load_json, save_json
from src.utils.paths import PathManager
from src.utils.seed import seed_everything


def _setup_and_warmup_proxy_episode(
    cfg: Dict[str, Any],
    proxy_aug,
    proxy_eval,
    proxy_labels: np.ndarray,
    proxy_probe_ids,
    num_classes: int,
    input_size: int,
    budget_ratio: float,
    interval: int,
    variant: str,
    ep_seed: int,
    device: torch.device,
    timer: Optional[PhaseTimer] = None,
) -> Tuple[Any, Any, Any, Any, ScoreCache, StateExtractor, BudgetTracker, int, int, int]:
    """Initialize a fresh ProxyCNN episode, run warmup, and compute initial scores/clusters."""
    proxy_cfg = cfg["proxy"]
    sc_cfg = cfg["scoring"]
    use_amp = should_use_amp(cfg, device)
    proxy_size = len(proxy_aug)
    proxy_arch = cfg["model"].get("proxy_arch", "proxy_cnn")
    proxy_total_epochs = int(proxy_cfg.get("total_epochs", 40))
    proxy_warmup_epochs = int(proxy_cfg.get("warmup_epochs", 5))
    proxy_bsz = int(proxy_cfg.get("batch_size", 128))
    proxy_lr = float(proxy_cfg.get("lr", 0.05))
    eval_bsz = int(cfg["training"].get("eval_batch_size", 256))
    disable_low_red = variant == "no_redundancy_cluster"
    epoch_only = variant == "state_epoch_only"

    seed_everything(ep_seed)
    model = build_model(proxy_arch, num_classes=num_classes, input_size=input_size).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        total_epochs=proxy_total_epochs,
        lr=proxy_lr,
        momentum=float(proxy_cfg.get("momentum", 0.9)),
        weight_decay=float(proxy_cfg.get("weight_decay", 5e-4)),
        scheduler_name="cosine",
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None
    score_cache = ScoreCache(
        labels=proxy_labels,
        num_classes=num_classes,
        age_cap=int(sc_cfg.get("age_cap", 20)),
        refresh_seed=ep_seed + 50,
    )
    state_ext = StateExtractor(
        pool_eval_dataset=proxy_eval,
        probe_ids=proxy_probe_ids,
        num_classes=num_classes,
        batch_size=eval_bsz,
        cfg=cfg,
        epoch_only=epoch_only,
    )
    budget = BudgetTracker(
        pool_size=proxy_size,
        total_epochs=proxy_total_epochs,
        warmup_epochs=proxy_warmup_epochs,
        budget_ratio=budget_ratio,
        decision_interval=interval,
    )

    train_samples = 0
    state_fwd = 0
    if timer is not None:
        timer.start("proxy_warmup")
    for w_ep in range(proxy_warmup_epochs):
        if w_ep == proxy_warmup_epochs - 1:
            state_fwd += state_ext.record_anchor(model, device, completed_epochs=w_ep)
        loader = make_loader(proxy_aug, batch_size=proxy_bsz, shuffle=True, cfg=cfg, seed=ep_seed + w_ep)
        _, n_seen, _ = train_one_epoch(model, loader, optimizer, device, scaler=scaler, use_amp=use_amp)
        scheduler.step()
        budget.record_train_uses(n_seen)
        train_samples += n_seen
    if timer is not None:
        timer.stop("proxy_warmup")

    if timer is not None:
        timer.start("proxy_scoring")
    scoring_fwd = score_cache.score_full_pool(model, proxy_eval, eval_bsz, device, cfg)
    if not disable_low_red:
        embs, feature_fwd = extract_embeddings(model, proxy_eval, eval_bsz, device, cfg)
        scoring_fwd += feature_fwd
        low_red, clusters = compute_low_redundancy_and_clusters(
            embeddings=embs,
            labels=proxy_labels,
            num_classes=num_classes,
            neighbor_sample_size=int(sc_cfg.get("neighbor_sample_size", 256)),
            neighbor_top_k=int(sc_cfg.get("neighbor_top_k", 10)),
            clusters_per_class=int(sc_cfg.get("clusters_per_class", 5)),
            seed=ep_seed,
        )
        score_cache.set_static_feature_scores(low_red, clusters)
    if timer is not None:
        timer.stop("proxy_scoring")

    return model, optimizer, scheduler, scaler, score_cache, state_ext, budget, train_samples, scoring_fwd, state_fwd


def _evaluate_frozen_policy_on_proxy(
    agent: PPOAgent,
    cfg: Dict[str, Any],
    proxy_aug,
    proxy_eval,
    proxy_labels: np.ndarray,
    proxy_probe_ids,
    model_val_loader,
    num_classes: int,
    input_size: int,
    budget_ratio: float,
    interval: int,
    variant: str,
    eval_seed: int,
    device: torch.device,
) -> Tuple[float, float, int, int, int, int]:
    """Run an independent, fixed-seed proxy episode with the current frozen policy.

    Returns validation metrics, training samples, and scoring, state and validation forward counts.
    """
    proxy_cfg = cfg["proxy"]
    sc_cfg = cfg["scoring"]
    use_amp = should_use_amp(cfg, device)
    proxy_total_epochs = int(proxy_cfg.get("total_epochs", 40))
    proxy_warmup_epochs = int(proxy_cfg.get("warmup_epochs", 5))
    proxy_bsz = int(proxy_cfg.get("batch_size", 128))
    eval_bsz = int(cfg["training"].get("eval_batch_size", 256))
    refresh_fraction = float(sc_cfg.get("refresh_fraction", 0.25))
    explore_ratio = float(sc_cfg.get("explore_ratio", 0.10))
    use_cluster_quota = variant != "no_redundancy_cluster"
    global_topk = variant == "global_topk"

    eval_rng = np.random.default_rng(eval_seed)
    actor_gen = torch.Generator(device="cpu")
    actor_gen.manual_seed(eval_seed + 17)

    model, optimizer, scheduler, scaler, score_cache, state_ext, budget, train_samples, scoring_fwd, state_fwd = (
        _setup_and_warmup_proxy_episode(
            cfg=cfg,
            proxy_aug=proxy_aug,
            proxy_eval=proxy_eval,
            proxy_labels=proxy_labels,
            proxy_probe_ids=proxy_probe_ids,
            num_classes=num_classes,
            input_size=input_size,
            budget_ratio=budget_ratio,
            interval=interval,
            variant=variant,
            ep_seed=eval_seed,
            device=device,
            timer=None,
        )
    )

    completed_epochs = proxy_warmup_epochs
    cycles = budget.plan_post_warmup_cycles()
    for cyc_idx, (cycle_epochs, num_select) in enumerate(cycles):
        raw_s, _, probe_fwd = state_ext.extract(model, device, completed_epochs, proxy_total_epochs)
        state_fwd += probe_fwd
        _, _, weights_4d, _, _ = agent.act(
            raw_s,
            stochastic=agent.eval_stochastic,
            update_normalizer=False,
            torch_generator=actor_gen,
        )
        scores_mat = score_cache.get_normalized_matrix()
        selected_ids, _ = select_weighted_samples(
            scores_matrix=scores_mat,
            weights=weights_4d,
            labels=proxy_labels,
            cluster_ids=score_cache.cluster_ids,
            num_classes=num_classes,
            num_select=num_select,
            explore_ratio=explore_ratio,
            rng=eval_rng,
            use_cluster_quota=use_cluster_quota,
            global_topk=global_topk,
        )
        sub_ds = proxy_aug.subset_by_pool_ids(selected_ids)
        for c_ep in range(cycle_epochs):
            loader = make_loader(
                sub_ds,
                batch_size=proxy_bsz,
                shuffle=True,
                cfg=cfg,
                seed=eval_seed * 100 + completed_epochs + c_ep,
            )
            _, n_seen, _ = train_one_epoch(model, loader, optimizer, device, scaler=scaler, use_amp=use_amp)
            scheduler.step()
            budget.record_train_uses(n_seen)
            train_samples += n_seen
        completed_epochs += cycle_epochs
        score_cache.advance_age(cycle_epochs)
        if cyc_idx < len(cycles) - 1:
            scoring_fwd += score_cache.refresh_partial(model, proxy_eval, refresh_fraction, eval_bsz, device, cfg)

    mval = evaluate_classifier(model, model_val_loader, num_classes, device)
    return (
        float(mval["accuracy"]), float(mval["loss"]), train_samples,
        scoring_fwd, state_fwd, int(mval["num_samples"]),
    )


def train_ppo_policy(
    cfg: Dict[str, Any],
    paths: PathManager,
    bundle: DatasetBundle,
    budget_ratio: float,
    ppo_seed: int,
    device: torch.device,
    variant: str = "standard",
    decision_interval_override: Optional[int] = None,
    output_dir_override: Optional[Path] = None,
    force_retrain: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Train PPO agent on proxy episodes and save best + final frozen checkpoints.

    Variants:
    - "standard": 3-dim state, 4-metric weights, class+cluster quotas
    - "no_redundancy_cluster": 3-dim state, 3-metric weights (LowRedundancy=0), class quota only
    - "state_epoch_only": 1-dim state (epoch_ratio only), 4-metric weights, class+cluster quotas
    - "global_topk": 3-dim state, 4-metric weights, global top-k + 10% random
    """
    run_started = perf_counter()
    proxy_cfg = cfg["proxy"]
    ppo_cfg = cfg["ppo"]
    sc_cfg = cfg["scoring"]
    interval = int(decision_interval_override or proxy_cfg.get("decision_interval", 5))

    ppo_dir = output_dir_override or paths.ppo_dir(
        dataset=bundle.dataset_name,
        budget_ratio=budget_ratio,
        variant=variant,
        ppo_seed=ppo_seed,
        interval=interval,
    )
    best_ckpt_path = paths.ppo_best_ckpt_path(ppo_dir)
    final_ckpt_path = paths.ppo_final_ckpt_path(ppo_dir)
    meta_path = paths.ppo_meta_path(ppo_dir)

    current_fp = ppo_fingerprint(cfg, budget_ratio, variant, interval, ppo_seed)
    reuse_ppo = bool(cfg.get("reuse", {}).get("reuse_ppo_policy", True)) and not force_retrain
    if reuse_ppo and best_ckpt_path.exists() and meta_path.exists():
        stored_meta = load_json(meta_path)
        if stored_meta.get("fingerprint") == current_fp and int(stored_meta.get("best_update_idx", 0)) >= 1:
            return best_ckpt_path, stored_meta

    ppo_dir.mkdir(parents=True, exist_ok=True)
    update_logger = JsonlLogger(ppo_dir / "ppo_updates.jsonl")
    episode_logger = JsonlLogger(ppo_dir / "ppo_episodes.jsonl")

    seed_everything(ppo_seed)
    np_rng = np.random.default_rng(ppo_seed)
    use_amp = should_use_amp(cfg, device)

    disable_low_red = variant == "no_redundancy_cluster"
    use_cluster_quota = variant != "no_redundancy_cluster"
    epoch_only = variant == "state_epoch_only"
    global_topk = variant == "global_topk"

    state_dim = 1 if epoch_only else 3
    action_dim = 2 if disable_low_red else 3

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        disable_low_redundancy=disable_low_red,
        ppo_cfg=ppo_cfg,
        device=device,
    )
    buffer = RolloutBuffer()

    # Build stratified proxy subset from train_pool
    pool_size = len(bundle.train_pool_aug)
    proxy_size = min(pool_size, int(proxy_cfg.get("subset_size", 10000)))
    proxy_pool_ids = select_stratified_subset(bundle.train_labels, total_count=proxy_size, seed=ppo_seed + 11)
    proxy_aug = bundle.train_pool_aug.subset_by_pool_ids(proxy_pool_ids)
    proxy_eval = bundle.train_pool_eval.subset_by_pool_ids(proxy_pool_ids)
    # Re-index sample_ids to 0..proxy_size-1 for local proxy ScoreCache
    proxy_aug.sample_ids = list(range(proxy_size))
    proxy_eval.sample_ids = list(range(proxy_size))
    proxy_labels = np.asarray(proxy_aug.labels, dtype=np.int64)

    probe_count = min(proxy_size, max(bundle.num_classes * 2, len(bundle.state_probe_ids)))
    proxy_probe_ids = select_stratified_subset(proxy_labels, total_count=probe_count, seed=ppo_seed + 12)

    eval_bsz = int(cfg["training"].get("eval_batch_size", 256))
    ctrl_val_loader = make_loader(bundle.ctrl_val, batch_size=eval_bsz, shuffle=False, cfg=cfg)
    model_val_loader = make_loader(bundle.model_val, batch_size=eval_bsz, shuffle=False, cfg=cfg)

    proxy_total_epochs = int(proxy_cfg.get("total_epochs", 40))
    proxy_warmup_epochs = int(proxy_cfg.get("warmup_epochs", 5))
    proxy_bsz = int(proxy_cfg.get("batch_size", 128))
    num_episodes = int(proxy_cfg.get("num_episodes", 20))

    rollout_size = int(ppo_cfg.get("rollout_size", 128))
    reward_scale = float(ppo_cfg.get("reward_scale", 0.1))
    base_gamma = float(ppo_cfg.get("gamma", 0.99))
    ref_interval = int(ppo_cfg.get("reference_interval", 5))
    gamma = compute_effective_gamma(base_gamma, interval, ref_interval)
    gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))

    refresh_fraction = float(sc_cfg.get("refresh_fraction", 0.25))
    explore_ratio = float(sc_cfg.get("explore_ratio", 0.10))

    timer = PhaseTimer()
    total_proxy_train_samples = 0
    total_proxy_scoring_fwd = 0
    total_proxy_ctrl_val_fwd = 0
    total_proxy_state_fwd = 0
    total_proxy_model_val_fwd = 0
    total_transitions = 0
    update_count = 0
    best_model_val_acc = -1.0
    best_update_idx = 0
    best_transitions_seen = 0
    eval_every_updates = max(1, int(proxy_cfg.get("eval_every_updates", 1)))
    fixed_eval_seed = ppo_seed * 10 + 999
    all_rewards = []

    def evaluate_and_maybe_save_best(cur_update_idx: int, cur_transitions: int, force_eval: bool = False) -> Optional[float]:
        nonlocal best_model_val_acc, best_update_idx, best_transitions_seen, total_proxy_train_samples
        nonlocal total_proxy_scoring_fwd, total_proxy_state_fwd, total_proxy_model_val_fwd
        if cur_update_idx < 1:
            return None
        if (not force_eval) and (cur_update_idx % eval_every_updates != 0):
            return None
        timer.start("proxy_policy_eval")
        eval_acc, eval_loss, eval_samples, score_fwd, probe_fwd, val_fwd = _evaluate_frozen_policy_on_proxy(
            agent=agent,
            cfg=cfg,
            proxy_aug=proxy_aug,
            proxy_eval=proxy_eval,
            proxy_labels=proxy_labels,
            proxy_probe_ids=proxy_probe_ids,
            model_val_loader=model_val_loader,
            num_classes=bundle.num_classes,
            input_size=bundle.input_size,
            budget_ratio=budget_ratio,
            interval=interval,
            variant=variant,
            eval_seed=fixed_eval_seed,
            device=device,
        )
        total_proxy_train_samples += eval_samples
        total_proxy_scoring_fwd += score_fwd
        total_proxy_state_fwd += probe_fwd
        total_proxy_model_val_fwd += val_fwd
        timer.stop("proxy_policy_eval")
        if eval_acc >= best_model_val_acc:
            best_model_val_acc = eval_acc
            best_update_idx = cur_update_idx
            best_transitions_seen = cur_transitions
            agent.save_checkpoint(
                best_ckpt_path,
                meta={
                    "fingerprint": current_fp,
                    "dataset": bundle.dataset_name,
                    "budget_ratio": budget_ratio,
                    "variant": variant,
                    "decision_interval": interval,
                    "ppo_seed": ppo_seed,
                    "update_idx": cur_update_idx,
                    "transitions_seen": cur_transitions,
                    "frozen_eval_model_val_acc": round(eval_acc, 6),
                    "frozen_eval_model_val_loss": round(eval_loss, 6),
                },
            )
        return eval_acc

    for ep_id in range(num_episodes):
        ep_seed = ppo_seed * 1000 + ep_id
        ep_rng = np.random.default_rng(ep_seed)

        model, optimizer, scheduler, scaler, score_cache, state_ext, budget, w_samples, w_score_fwd, w_state_fwd = (
            _setup_and_warmup_proxy_episode(
                cfg=cfg,
                proxy_aug=proxy_aug,
                proxy_eval=proxy_eval,
                proxy_labels=proxy_labels,
                proxy_probe_ids=proxy_probe_ids,
                num_classes=bundle.num_classes,
                input_size=bundle.input_size,
                budget_ratio=budget_ratio,
                interval=interval,
                variant=variant,
                ep_seed=ep_seed,
                device=device,
                timer=timer,
            )
        )
        total_proxy_train_samples += w_samples
        total_proxy_scoring_fwd += w_score_fwd
        total_proxy_state_fwd += w_state_fwd

        # Initial ctrl_val loss & initial state after warmup
        completed_epochs = proxy_warmup_epochs
        timer.start("proxy_reward_eval")
        val_before = evaluate_classifier(model, ctrl_val_loader, bundle.num_classes, device)
        total_proxy_ctrl_val_fwd += int(val_before["num_samples"])
        timer.stop("proxy_reward_eval")

        raw_state, _, probe_fwd = state_ext.extract(model, device, completed_epochs, proxy_total_epochs)
        total_proxy_state_fwd += probe_fwd
        cycles = budget.plan_post_warmup_cycles()
        ep_reward_sum = 0.0

        for step_idx, (cycle_epochs, num_select) in enumerate(cycles):
            norm_state, raw_action, weights_4d, log_prob, value = agent.act(
                raw_state, stochastic=True, update_normalizer=True
            )

            scores_mat = score_cache.get_normalized_matrix()
            selected_ids, _ = select_weighted_samples(
                scores_matrix=scores_mat,
                weights=weights_4d,
                labels=proxy_labels,
                cluster_ids=score_cache.cluster_ids,
                num_classes=bundle.num_classes,
                num_select=num_select,
                explore_ratio=explore_ratio,
                rng=ep_rng,
                use_cluster_quota=use_cluster_quota,
                global_topk=global_topk,
            )

            timer.start("proxy_train")
            sub_ds = proxy_aug.subset_by_pool_ids(selected_ids)
            for c_ep in range(cycle_epochs):
                loader = make_loader(
                    sub_ds,
                    batch_size=proxy_bsz,
                    shuffle=True,
                    cfg=cfg,
                    seed=ep_seed * 100 + completed_epochs + c_ep,
                )
                _, n_seen, _ = train_one_epoch(model, loader, optimizer, device, scaler=scaler, use_amp=use_amp)
                scheduler.step()
                budget.record_train_uses(n_seen)
                total_proxy_train_samples += n_seen
            completed_epochs += cycle_epochs
            score_cache.advance_age(cycle_epochs)
            timer.stop("proxy_train")

            # Partial refresh of proxy pool
            timer.start("proxy_scoring")
            total_proxy_scoring_fwd += score_cache.refresh_partial(
                model, proxy_eval, refresh_fraction, eval_bsz, device, cfg
            )
            timer.stop("proxy_scoring")

            # Measure ctrl_val loss after cycle -> reward
            timer.start("proxy_reward_eval")
            val_after = evaluate_classifier(model, ctrl_val_loader, bundle.num_classes, device)
            total_proxy_ctrl_val_fwd += int(val_after["num_samples"])
            timer.stop("proxy_reward_eval")

            reward = (val_before["loss"] - val_after["loss"]) / reward_scale
            ep_reward_sum += reward
            all_rewards.append(reward)
            val_before = val_after

            next_raw_state, _, probe_fwd = state_ext.extract(model, device, completed_epochs, proxy_total_epochs)
            total_proxy_state_fwd += probe_fwd
            next_norm_state = agent.state_normalizer.normalize(next_raw_state, update_stats=False)

            done = (step_idx == len(cycles) - 1) or (budget.remaining_budget <= 0)
            will_update = (len(buffer) + 1) >= rollout_size
            truncated = (not done) and will_update

            buffer.add(
                state=norm_state,
                action=raw_action,
                log_prob=log_prob,
                value=value,
                reward=reward,
                next_state=next_norm_state,
                done=done,
                truncated=truncated,
                episode_id=ep_id,
            )
            total_transitions += 1
            raw_state = next_raw_state

            if len(buffer) >= rollout_size:
                timer.start("ppo_update")
                upd_stats = agent.update(buffer, gamma=gamma, gae_lambda=gae_lambda, rng=np_rng)
                buffer.clear()
                update_count += 1
                timer.stop("ppo_update")
                eval_acc = evaluate_and_maybe_save_best(update_count, total_transitions, force_eval=False)
                upd_stats["update_idx"] = update_count
                upd_stats["episode_id"] = ep_id
                upd_stats["frozen_eval_model_val_acc"] = round(eval_acc, 6) if eval_acc is not None else None
                update_logger.log(upd_stats)

        # Log training episode diagnostics (never used directly to pick ppo_best.pt)
        timer.start("proxy_model_val")
        mval = evaluate_classifier(model, model_val_loader, bundle.num_classes, device)
        total_proxy_model_val_fwd += int(mval["num_samples"])
        timer.stop("proxy_model_val")

        episode_logger.log({
            "episode_id": ep_id,
            "ep_reward_sum": round(ep_reward_sum, 6),
            "ctrl_val_acc": round(val_before["accuracy"], 6),
            "train_ep_model_val_acc": round(mval["accuracy"], 6),
            "train_ep_model_val_loss": round(mval["loss"], 6),
            "updates_so_far": update_count,
            "transitions_so_far": total_transitions,
        })

    # Flush any remaining transitions in buffer at the end and evaluate the updated policy
    if len(buffer) > 0:
        timer.start("ppo_update")
        upd_stats = agent.update(buffer, gamma=gamma, gae_lambda=gae_lambda, rng=np_rng)
        buffer.clear()
        update_count += 1
        timer.stop("ppo_update")
        eval_acc = evaluate_and_maybe_save_best(update_count, total_transitions, force_eval=True)
        upd_stats["update_idx"] = update_count
        upd_stats["episode_id"] = num_episodes - 1
        upd_stats["frozen_eval_model_val_acc"] = round(eval_acc, 6) if eval_acc is not None else None
        update_logger.log(upd_stats)
    elif best_update_idx == 0 and update_count >= 1:
        evaluate_and_maybe_save_best(update_count, total_transitions, force_eval=True)

    elapsed = perf_counter() - run_started
    summary = {
        "fingerprint": current_fp,
        "dataset": bundle.dataset_name,
        "budget_ratio": budget_ratio,
        "variant": variant,
        "decision_interval": interval,
        "ppo_seed": ppo_seed,
        "num_episodes": num_episodes,
        "total_transitions": total_transitions,
        "num_updates": update_count,
        "best_update_idx": best_update_idx,
        "best_transitions_seen": best_transitions_seen,
        "effective_gamma": round(gamma, 6),
        "best_proxy_model_val_acc": round(best_model_val_acc, 6),
        "reward_mean": round(float(np.mean(all_rewards)), 6) if all_rewards else 0.0,
        "reward_std": round(float(np.std(all_rewards)), 6) if all_rewards else 0.0,
        "total_proxy_train_samples": total_proxy_train_samples,
        "total_proxy_scoring_fwd": total_proxy_scoring_fwd,
        "total_proxy_ctrl_val_fwd": total_proxy_ctrl_val_fwd,
        "total_proxy_state_fwd": total_proxy_state_fwd,
        "total_proxy_model_val_fwd": total_proxy_model_val_fwd,
        "device": str(device),
        "total_wall_time_sec": round(elapsed, 4),
        "total_gpu_hours": round(elapsed / 3600.0, 6) if device.type == "cuda" else 0.0,
        "phase_breakdown_sec": {k: round(v, 4) for k, v in timer.durations_sec.items()},
        "best_ckpt_path": str(best_ckpt_path),
        "final_ckpt_path": str(final_ckpt_path),
    }

    agent.save_checkpoint(final_ckpt_path, meta={**summary, "update_idx": update_count})
    if not best_ckpt_path.exists():
        agent.save_checkpoint(best_ckpt_path, meta={**summary, "update_idx": update_count})
    save_json(summary, meta_path)
    return best_ckpt_path, summary
