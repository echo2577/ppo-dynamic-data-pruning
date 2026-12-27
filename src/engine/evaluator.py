"""Stage 2: Formal ResNet-18 evaluation for all 7 methods, ablations, and stress tests."""

from __future__ import annotations

import math
from time import perf_counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.data.datasets import DatasetBundle, make_loader
from src.engine.trainer import (
    build_optimizer_and_scheduler,
    evaluate_classifier,
    get_or_run_shared_warmup,
    train_one_epoch,
)
from src.models.factory import build_model
from src.ppo.agent import PPOAgent
from src.ppo.state import StateExtractor
from src.selection.budget import BudgetTracker
from src.selection.selector import (
    select_el2n_static,
    select_random_stratified,
    select_weighted_samples,
)
from src.utils.config import compute_file_sha256, run_fingerprint, save_yaml, should_use_amp
from src.utils.logging_utils import CostReport, JsonlLogger, PhaseTimer, load_json, save_json
from src.utils.paths import PathManager
from src.utils.seed import derive_seeds, seed_everything


def _compute_selection_diagnostics(
    selected_ids: List[int],
    bundle: DatasetBundle,
) -> Dict[str, Any]:
    """Compute post-hoc noise & duplication diagnostics without ever feeding them to training."""
    n_sel = len(selected_ids)
    diag: Dict[str, Any] = {"num_selected": n_sel}
    if n_sel == 0:
        return diag

    idx = np.asarray(selected_ids, dtype=np.int64)
    if bundle.condition.startswith("noise_"):
        n_noisy = int(bundle.is_noisy[idx].sum())
        diag["noisy_selected_count"] = n_noisy
        diag["noisy_selection_rate"] = round(n_noisy / float(n_sel), 6)

    if bundle.condition == "duplicate":
        unique_sources = int(len(np.unique(bundle.source_ids[idx])))
        diag["unique_sources_selected"] = unique_sources
        diag["duplicate_ratio"] = round((n_sel - unique_sources) / float(n_sel), 6)

    return diag


def run_formal_method(
    cfg: Dict[str, Any],
    paths: PathManager,
    bundle: DatasetBundle,
    method: str,
    budget_ratio: float,
    classifier_seed: int,
    device: torch.device,
    ppo_ckpt_path: Optional[Path] = None,
    ppo_train_meta: Optional[Dict[str, Any]] = None,
    method_tag_override: Optional[str] = None,
    variant: str = "standard",
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Run one formal classifier training & evaluation and persist all logs and summary.json.

    Supported `method` values:
    - "full_ref"          (100% budget, full pool, reuses shared warmup)
    - "full_budget"       (target budget, full pool until budget cap, reuses shared warmup)
    - "random_static"     (target budget, stratified random fixed subset from scratch)
    - "random_dynamic"    (target budget, reuses shared warmup, stratified random per cycle)
    - "el2n_static"       (target budget, reuses warmup EL2N, trains fresh ResNet-18 on remaining budget)
    - "fixed_multiscore"  (target budget, reuses shared warmup+cache, locked fixed weights)
    - "ppo_dynamic"       (target budget, reuses shared warmup+cache + frozen PPO policy)
    """
    run_started = perf_counter()
    eff_budget = 1.0 if method == "full_ref" else float(budget_ratio)
    seeds = derive_seeds(cfg, classifier_seed)
    method_tag = method_tag_override or (
        method if variant == "standard" else f"{method}_{variant}"
    )
    run_dir = paths.run_dir(
        dataset=bundle.dataset_name,
        condition=bundle.condition,
        budget_ratio=eff_budget,
        method_tag=method_tag,
        classifier_seed=classifier_seed,
    )
    summary_path = run_dir / "summary.json"
    ppo_fp = (ppo_train_meta or {}).get("fingerprint") if method == "ppo_dynamic" else None
    ppo_ckpt_sha256 = (
        compute_file_sha256(ppo_ckpt_path)
        if (method == "ppo_dynamic" and ppo_ckpt_path is not None and Path(ppo_ckpt_path).exists())
        else None
    )
    current_fp = run_fingerprint(
        cfg=cfg,
        condition=bundle.condition,
        method=method,
        budget_ratio=eff_budget,
        variant=variant,
        classifier_seed=classifier_seed,
        ppo_fp=ppo_fp,
        ppo_ckpt_sha256=ppo_ckpt_sha256,
    )
    if bool(cfg.get("reuse", {}).get("skip_completed", True)) and not force_rerun and summary_path.exists():
        stored = load_json(summary_path)
        if stored.get("fingerprint") == current_fp:
            return stored

    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, run_dir / "config.yaml")

    train_logger = JsonlLogger(run_dir / "train_log.jsonl")
    eval_logger = JsonlLogger(run_dir / "eval_curve.jsonl")
    sel_logger = JsonlLogger(run_dir / "selection_log.jsonl")

    tr_cfg = cfg["training"]
    sc_cfg = cfg["scoring"]
    arch = cfg["model"].get("formal_arch", "resnet18")
    total_epochs = int(tr_cfg["total_epochs"])
    warmup_epochs = int(tr_cfg["warmup_epochs"])
    decision_interval = int(tr_cfg["decision_interval"])
    batch_size = int(tr_cfg["batch_size"])
    eval_bsz = int(tr_cfg["eval_batch_size"])
    target_acc = float(tr_cfg.get("target_accuracy", 0.90))
    max_wall_time_sec = float(tr_cfg.get("max_wall_time_sec", 0.0))
    refresh_fraction = float(sc_cfg.get("refresh_fraction", 0.25))
    explore_ratio = float(sc_cfg.get("explore_ratio", 0.10))
    use_amp = should_use_amp(cfg, device)

    pool_size = len(bundle.train_pool_aug)
    model_val_loader = make_loader(bundle.model_val, batch_size=eval_bsz, shuffle=False, cfg=cfg)
    test_loader = make_loader(bundle.test_set, batch_size=eval_bsz, shuffle=False, cfg=cfg)

    sel_rng = np.random.default_rng(seeds["selection_seed"])
    actor_gen = torch.Generator(device="cpu")
    actor_gen.manual_seed(seeds["selection_seed"])

    timer = PhaseTimer()
    standalone_extra_sec: Dict[str, float] = {}
    warmup_reused = False

    # Effective warmup_epochs in BudgetTracker (0 for methods starting from scratch)
    starts_from_warmup = method in ("full_ref", "full_budget", "random_dynamic", "fixed_multiscore", "ppo_dynamic")
    budget = BudgetTracker(
        pool_size=pool_size,
        total_epochs=total_epochs,
        warmup_epochs=warmup_epochs if starts_from_warmup else 0,
        budget_ratio=eff_budget,
        decision_interval=decision_interval,
    )

    sample_train_counts = np.zeros(pool_size, dtype=np.int64)
    total_noisy_train_uses = 0
    dup_ratios: List[float] = []
    noisy_rates: List[float] = []

    ppo_train_time_sec = float((ppo_train_meta or {}).get("total_wall_time_sec", 0.0))
    ppo_train_samples = int((ppo_train_meta or {}).get("total_proxy_train_samples", 0))

    # Time-to-target-accuracy tracking
    reached_target = False
    tta_deploy_sec: Optional[float] = None
    tta_cold_start_sec: Optional[float] = None
    tta_epoch: Optional[int] = None
    tta_samples: Optional[int] = None
    next_eval_threshold = pool_size
    best_model_val_acc = -1.0
    stop_reason = "completed"
    ppo_ckpt_update_idx: Optional[int] = None
    model_val_forward_samples = 0

    def current_deploy_sec() -> float:
        # Exact same formula as final CostReport: exclude warmup_actual so fresh vs reused warmup match
        post_warmup = sum(v for k, v in timer.durations_sec.items() if k != "warmup_actual")
        return post_warmup + sum(standalone_extra_sec.values())

    def wall_time_exceeded() -> bool:
        return max_wall_time_sec > 0.0 and current_deploy_sec() >= max_wall_time_sec

    def _record_eval_checkpoint(
        cur_epoch: int,
        cum_clf_samples: int,
        res: Dict[str, float],
        dep_sec: float,
    ) -> bool:
        """Log a unified checkpoint; only count TTA if evaluation finished within `max_wall_time_sec`.

        Returns True if `max_wall_time_sec` was exceeded.
        """
        nonlocal reached_target, tta_deploy_sec, tta_cold_start_sec, tta_epoch, tta_samples, best_model_val_acc, stop_reason
        nonlocal model_val_forward_samples
        model_val_forward_samples += int(res['num_samples'])
        within_time_limit = (max_wall_time_sec <= 0.0) or (dep_sec <= max_wall_time_sec)
        cs_sec = dep_sec + ppo_train_time_sec
        if within_time_limit and res["accuracy"] > best_model_val_acc:
            best_model_val_acc = res["accuracy"]
        if within_time_limit and (not reached_target) and (res["accuracy"] >= target_acc):
            reached_target = True
            tta_deploy_sec = dep_sec
            tta_cold_start_sec = cs_sec
            tta_epoch = cur_epoch
            tta_samples = cum_clf_samples
        if not within_time_limit:
            stop_reason = "max_wall_time_reached"

        eval_logger.log({
            "epoch": cur_epoch,
            "checkpoint_pass_idx": round(cum_clf_samples / float(pool_size), 4),
            "cum_clf_train_samples": cum_clf_samples,
            "cum_total_method_samples": cum_clf_samples + budget.extra_scoring_train_samples,
            "model_val_forward_samples": int(res["num_samples"]),
            "model_val_loss": round(res["loss"], 6),
            "model_val_acc": round(res["accuracy"], 6),
            "model_val_macro_f1": round(res["macro_f1"], 6),
            "deploy_time_sec": round(dep_sec, 4),
            "cold_start_time_sec": round(cs_sec, 4),
            "within_time_limit": within_time_limit,
        })
        return not within_time_limit

    def make_mid_epoch_ckpt_cb(cur_epoch: int):
        """Callback invoked by `train_one_epoch` at exact multiples of `pool_size` classifier samples."""
        def _cb(cum_clf_samples: int) -> bool:
            nonlocal next_eval_threshold
            timer.stop("train")
            timer.start("model_val_eval")
            res = evaluate_classifier(model, model_val_loader, bundle.num_classes, device)
            timer.stop("model_val_eval")
            dep_sec = current_deploy_sec()
            timed_out = _record_eval_checkpoint(cur_epoch, cum_clf_samples, res, dep_sec)
            while cum_clf_samples >= next_eval_threshold:
                next_eval_threshold += pool_size
            timer.start("train")
            return timed_out
        return _cb

    def _init_fresh_classifier(init_seed: int):
        seed_everything(init_seed)
        m = build_model(arch, num_classes=bundle.num_classes, input_size=bundle.input_size).to(device)
        opt, sched = build_optimizer_and_scheduler(
            model=m,
            total_epochs=total_epochs,
            lr=float(tr_cfg["lr"]),
            momentum=float(tr_cfg.get("momentum", 0.9)),
            weight_decay=float(tr_cfg.get("weight_decay", 5e-4)),
            scheduler_name=str(tr_cfg.get("lr_scheduler", "cosine")),
        )
        sc = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None
        return m, opt, sched, sc

    def run_train_epoch(ds, epoch_num: int, loader_seed: int, max_samples: Optional[int] = None) -> bool:
        """Run one timed classifier epoch with exact checkpoint callbacks and accounting.

        Returns True if training should stop due to `max_wall_time_sec`.
        """
        nonlocal total_noisy_train_uses, stop_reason
        if wall_time_exceeded():
            stop_reason = "max_wall_time_reached"
            return True
        timer.start("train")
        loader = make_loader(ds, batch_size=batch_size, shuffle=True, cfg=cfg, seed=loader_seed)
        loss, n_seen, used_ids = train_one_epoch(
            model, loader, optimizer, device, scaler=scaler, use_amp=use_amp, max_samples=max_samples,
            cum_samples_start=budget.used_train_samples,
            checkpoint_interval=pool_size,
            next_checkpoint_at=next_eval_threshold,
            on_checkpoint=make_mid_epoch_ckpt_cb(epoch_num),
            should_stop=wall_time_exceeded,
        )
        scheduler.step()
        timer.stop("train")

        budget.record_train_uses(n_seen)
        budget.record_cycle_retention(n_seen)
        np.add.at(sample_train_counts, used_ids, 1)
        if bundle.condition.startswith("noise_"):
            total_noisy_train_uses += int(bundle.is_noisy[used_ids].sum())
        train_logger.log({"phase": "classifier_train", "epoch": epoch_num, "train_loss": round(loss, 6), "samples": n_seen})
        return stop_reason == "max_wall_time_reached"

    # =========================================================================
    # Phase A: Initialization / Shared Warmup Reuse
    # =========================================================================
    score_cache = None
    warmup_meta: Dict[str, Any] = {}

    if starts_from_warmup:
        model, optimizer, scheduler, scaler, score_cache, warmup_meta, warmup_reused = get_or_run_shared_warmup(
            cfg=cfg,
            paths=paths,
            bundle=bundle,
            arch=arch,
            classifier_seed=classifier_seed,
            device=device,
        )
        # Account warmup training samples & standalone time
        w_samples = int(warmup_meta["samples_used"])
        budget.record_train_uses(w_samples)
        sample_train_counts += warmup_epochs
        if bundle.condition.startswith("noise_"):
            total_noisy_train_uses += int(bundle.is_noisy.sum()) * warmup_epochs

        w_durs = warmup_meta.get("durations_sec", {})
        # Every method using shared warmup accounts its own standalone warmup time
        standalone_extra_sec["warmup_train"] = float(w_durs.get("warmup_train", 0.0))
        standalone_extra_sec["warmup_model_val_eval"] = float(w_durs.get("warmup_model_val_eval", 0.0))
        if method in ("fixed_multiscore", "ppo_dynamic"):
            standalone_extra_sec["warmup_scoring"] = float(w_durs.get("warmup_scoring", 0.0))
            budget.scoring_forward_passes += int(warmup_meta.get("warmup_scoring_fwd", 0))
            if variant != "no_redundancy_cluster":
                standalone_extra_sec["warmup_feature_cluster"] = float(w_durs.get("warmup_feature_cluster", 0.0))
                budget.scoring_forward_passes += int(warmup_meta.get("warmup_feature_fwd", 0))
            if method == "ppo_dynamic":
                standalone_extra_sec["warmup_probe"] = float(w_durs.get("warmup_probe", 0.0))
                budget.state_probe_forward_passes += int(warmup_meta.get("anchor_probe_fwd", 0))

        # Replay exact per-full-pool-pass warmup checkpoints (1*P .. W*P)
        for w_ckpt in warmup_meta["warmup_eval_checkpoints"]:
            train_logger.log({
                "phase": "warmup",
                "epoch": w_ckpt["epoch"],
                "samples": w_ckpt["train_samples"],
                "train_loss": w_ckpt["train_loss"],
                "reused": warmup_reused,
            })
        for w_ckpt in warmup_meta["warmup_eval_checkpoints"]:
            w_dep = float(
                w_ckpt["elapsed_sec_with_probe"] if method == "ppo_dynamic" else w_ckpt["elapsed_sec_no_probe"]
            )
            timed_out = _record_eval_checkpoint(
                cur_epoch=int(w_ckpt["epoch"]),
                cum_clf_samples=int(w_ckpt["cum_clf_train_samples"]),
                res={
                    "num_samples": w_ckpt["model_val_forward_samples"],
                    "loss": float(w_ckpt["model_val_loss"]),
                    "accuracy": float(w_ckpt["model_val_acc"]),
                    "macro_f1": float(w_ckpt["model_val_macro_f1"]),
                },
                dep_sec=w_dep,
            )
            if timed_out:
                break
        next_eval_threshold = (warmup_epochs + 1) * pool_size

        if not warmup_reused:
            timer.add("warmup_actual", sum(w_durs.values()))

    elif method == "el2n_static":
        # Reuse shared warmup model strictly as scoring model; count its training into budget!
        _, _, _, _, score_cache, warmup_meta, warmup_reused = get_or_run_shared_warmup(
            cfg=cfg,
            paths=paths,
            bundle=bundle,
            arch=arch,
            classifier_seed=classifier_seed,
            device=device,
        )
        budget.extra_scoring_train_samples = int(warmup_meta["samples_used"])
        if not warmup_reused:
            timer.add("warmup_actual", sum(warmup_meta["durations_sec"].values()))
        for w_ckpt in warmup_meta["warmup_eval_checkpoints"]:
            train_logger.log({
                "phase": "scoring_model_warmup",
                "epoch": w_ckpt["epoch"],
                "samples": w_ckpt["train_samples"],
                "train_loss": w_ckpt["train_loss"],
                "reused": warmup_reused,
            })
        budget.scoring_forward_passes += int(warmup_meta.get("warmup_scoring_fwd", 0))
        w_durs = warmup_meta.get("durations_sec", {})
        standalone_extra_sec["scoring_model_warmup"] = float(w_durs.get("warmup_train", 0.0))
        standalone_extra_sec["scoring_model_el2n"] = float(w_durs.get("warmup_scoring", 0.0))

        # Initialize a FRESH ResNet-18 from scratch for final training
        model, optimizer, scheduler, scaler = _init_fresh_classifier(classifier_seed + 10)

    elif method == "random_static":
        model, optimizer, scheduler, scaler = _init_fresh_classifier(classifier_seed)
    else:
        raise ValueError(f"Unsupported method: {method}")

    # =========================================================================
    # Phase B: Post-Warmup / Main Training Loop
    # =========================================================================
    if stop_reason == "max_wall_time_reached":
        pass
    elif method == "full_ref":
        for ep in range(warmup_epochs, total_epochs):
            if run_train_epoch(bundle.train_pool_aug, ep + 1, classifier_seed * 100 + ep):
                break

    elif method == "full_budget":
        ep = warmup_epochs
        while ep < total_epochs and budget.remaining_budget > 0:
            cap = min(pool_size, budget.remaining_budget)
            stopped = run_train_epoch(bundle.train_pool_aug, ep + 1, classifier_seed * 100 + ep, max_samples=cap)
            ep += 1
            if stopped:
                break
        if stop_reason == "completed" and budget.remaining_budget <= 0:
            stop_reason = "budget_exhausted"

    elif method in ("random_static", "el2n_static"):
        rem_budget = budget.remaining_budget
        # Ceiling ensures subset_size * total_epochs >= rem_budget; final epoch caps at exact remaining_budget
        subset_size = min(pool_size, max(bundle.num_classes, int(math.ceil(rem_budget / float(max(1, total_epochs))))))
        timer.start("selection")
        selected_ids = (
            select_random_stratified(bundle.train_labels, bundle.num_classes, subset_size, sel_rng)
            if method == "random_static"
            else select_el2n_static(score_cache.el2n, bundle.train_labels, bundle.num_classes, subset_size, sel_rng)
        )
        timer.stop("selection")

        diag = _compute_selection_diagnostics(selected_ids, bundle)
        sel_logger.log({"cycle": 0, **diag})
        if "noisy_selection_rate" in diag:
            noisy_rates.append(diag["noisy_selection_rate"])
        if "duplicate_ratio" in diag:
            dup_ratios.append(diag["duplicate_ratio"])

        sub_ds = bundle.train_pool_aug.subset_by_pool_ids(selected_ids)
        for ep in range(total_epochs):
            if budget.remaining_budget <= 0:
                stop_reason = "budget_exhausted"
                break
            cap = min(len(selected_ids), budget.remaining_budget)
            if run_train_epoch(sub_ds, ep + 1, classifier_seed * 100 + ep, max_samples=cap):
                break

    elif method in ("random_dynamic", "fixed_multiscore", "ppo_dynamic"):
        cycles = budget.plan_post_warmup_cycles()
        completed_epochs = warmup_epochs

        frozen_agent: Optional[PPOAgent] = None
        state_ext: Optional[StateExtractor] = None
        if method == "ppo_dynamic":
            if ppo_ckpt_path is None or not Path(ppo_ckpt_path).exists():
                raise FileNotFoundError(f"Frozen PPO checkpoint required for ppo_dynamic: {ppo_ckpt_path}")
            frozen_agent, ckpt_meta = PPOAgent.load_checkpoint(ppo_ckpt_path, device=device, ppo_cfg=cfg["ppo"], freeze_policy=True)
            ppo_ckpt_update_idx = int(ckpt_meta.get("update_idx", 0))
            state_ext = StateExtractor(
                pool_eval_dataset=bundle.train_pool_eval,
                probe_ids=bundle.state_probe_ids,
                num_classes=bundle.num_classes,
                batch_size=eval_bsz,
                cfg=cfg,
                epoch_only=(variant == "state_epoch_only") or (frozen_agent.state_dim == 1),
            )
            state_ext.prev_mean_loss = warmup_meta.get("anchor_probe_loss")
            state_ext.prev_epoch = warmup_meta.get("anchor_probe_epoch")

        fixed_w = np.asarray(sc_cfg.get("fixed_weights", [0.25, 0.25, 0.25, 0.25]), dtype=np.float32)
        if variant == "no_redundancy_cluster":
            fixed_w = np.array([fixed_w[0], fixed_w[1], fixed_w[2], 0.0], dtype=np.float32)
            fixed_w = fixed_w / max(1e-8, fixed_w.sum())

        use_cluster_quota = variant != "no_redundancy_cluster"
        global_topk = variant == "global_topk"

        for cyc_idx, (cycle_epochs, num_select) in enumerate(cycles):
            if wall_time_exceeded():
                stop_reason = "max_wall_time_reached"
                break
            weights_used: Optional[List[float]] = None
            state_info: Dict[str, float] = {}

            timer.start("selection")
            if method == "random_dynamic":
                selected_ids = select_random_stratified(bundle.train_labels, bundle.num_classes, num_select, sel_rng)
            else:
                if method == "ppo_dynamic":
                    raw_s, state_info, probe_fwd = state_ext.extract(model, device, completed_epochs, total_epochs)
                    budget.state_probe_forward_passes += probe_fwd
                    _, _, w_4d, _, _ = frozen_agent.act(
                        raw_s,
                        stochastic=frozen_agent.eval_stochastic,
                        update_normalizer=False,
                        torch_generator=actor_gen,
                    )
                else:
                    w_4d = fixed_w
                weights_used = [round(float(x), 4) for x in w_4d.tolist()]
                selected_ids, _ = select_weighted_samples(
                    scores_matrix=score_cache.get_normalized_matrix(),
                    weights=w_4d,
                    labels=bundle.train_labels,
                    cluster_ids=score_cache.cluster_ids,
                    num_classes=bundle.num_classes,
                    num_select=num_select,
                    explore_ratio=explore_ratio,
                    rng=sel_rng,
                    use_cluster_quota=use_cluster_quota,
                    global_topk=global_topk,
                )
            timer.stop("selection")

            diag = _compute_selection_diagnostics(selected_ids, bundle)
            sel_logger.log({"cycle": cyc_idx, "epoch_start": completed_epochs, "weights": weights_used, **state_info, **diag})
            if "noisy_selection_rate" in diag:
                noisy_rates.append(diag["noisy_selection_rate"])
            if "duplicate_ratio" in diag:
                dup_ratios.append(diag["duplicate_ratio"])

            sub_ds = bundle.train_pool_aug.subset_by_pool_ids(selected_ids)
            for c_ep in range(cycle_epochs):
                stopped = run_train_epoch(sub_ds, completed_epochs + 1, classifier_seed * 1000 + completed_epochs + c_ep)
                completed_epochs += 1
                if stopped:
                    break

            if stop_reason == "max_wall_time_reached":
                break
            if method in ("fixed_multiscore", "ppo_dynamic"):
                score_cache.advance_age(cycle_epochs)
                if cyc_idx < len(cycles) - 1:
                    timer.start("scoring_refresh")
                    budget.scoring_forward_passes += score_cache.refresh_partial(
                        model, bundle.train_pool_eval, refresh_fraction, eval_bsz, device, cfg
                    )
                    timer.stop("scoring_refresh")

    # =========================================================================
    # Phase C: Final Held-Out Test Evaluation + Cost Report
    # =========================================================================
    timer.start("test_eval")
    test_res = evaluate_classifier(model, test_loader, bundle.num_classes, device)
    timer.stop("test_eval")

    # Build clean standalone vs actual-rented cost report
    # Exclude "warmup_actual" from standalone deploy time because standalone_extra_sec holds exact standalone warmup share
    post_warmup_phases = {k: v for k, v in timer.durations_sec.items() if k != "warmup_actual"}
    phase_breakdown = {**standalone_extra_sec, **post_warmup_phases}
    deploy_time_sec = sum(phase_breakdown.values())

    cost = CostReport(
        deploy_time_sec=deploy_time_sec,
        device_type=device.type,
        ppo_gpu_hours=float((ppo_train_meta or {}).get("total_gpu_hours", 0.0)) if method == "ppo_dynamic" else 0.0,
        ppo_train_time_sec=ppo_train_time_sec if method == "ppo_dynamic" else 0.0,
        phase_breakdown_sec=phase_breakdown,
    )

    unique_seen = int((sample_train_counts > 0).sum())
    budget_summary = budget.summary(unique_samples_seen=unique_seen)

    summary: Dict[str, Any] = {
        "fingerprint": current_fp,
        "dataset": bundle.dataset_name,
        "condition": bundle.condition,
        "method": method,
        "method_tag": method_tag,
        "variant": variant,
        "seeds": seeds,
        "warmup_reused": warmup_reused,
        "ppo_ckpt_path": str(ppo_ckpt_path) if ppo_ckpt_path else None,
        "ppo_ckpt_sha256": ppo_ckpt_sha256,
        "ppo_ckpt_update_idx": ppo_ckpt_update_idx,
        "ppo_train_samples": ppo_train_samples if method == "ppo_dynamic" else 0,
        "stop_reason": stop_reason,
        "test_accuracy": round(test_res["accuracy"], 6),
        "test_macro_f1": round(test_res["macro_f1"], 6),
        "test_loss": round(test_res["loss"], 6),
        "best_model_val_acc": round(best_model_val_acc, 6),
        "target_accuracy": target_acc,
        "reached_target": reached_target,
        "time_to_target_deploy_sec": round(tta_deploy_sec, 4) if tta_deploy_sec is not None else None,
        "time_to_target_cold_start_sec": round(tta_cold_start_sec, 4) if tta_cold_start_sec is not None else None,
        "time_to_target_epoch": tta_epoch,
        "time_to_target_samples": tta_samples,
        "device": str(device),
        "budget": {
            **budget_summary,
            "model_val_forward_samples": model_val_forward_samples,
            "test_forward_samples": int(test_res["num_samples"]),
        },
    }

    if bundle.condition.startswith("noise_"):
        summary["noise_stats"] = {
            "total_noisy_train_uses": total_noisy_train_uses,
            "mean_cycle_noisy_selection_rate": round(float(np.mean(noisy_rates)), 6) if noisy_rates else None,
        }
    if bundle.condition == "duplicate":
        summary["duplicate_stats"] = {
            "mean_cycle_duplicate_ratio": round(float(np.mean(dup_ratios)), 6) if dup_ratios else None,
            "unique_sources_seen_total": int(len(np.unique(bundle.source_ids[sample_train_counts > 0]))),
        }

    torch.save({"model_state_dict": model.state_dict()}, run_dir / "final_model.pt")
    cost.actual_wall_time_sec = perf_counter() - run_started
    summary["cost"] = cost.to_dict()
    save_json(summary, summary_path)
    return summary
