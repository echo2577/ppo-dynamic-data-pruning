"""Core classifier training, evaluation, and shared warmup execution/reuse."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.datasets import DatasetBundle, make_loader
from src.engine.checkpoint import load_warmup_checkpoint, save_warmup_checkpoint
from src.models.factory import build_model
from src.ppo.state import StateExtractor
from src.scoring.cache import ScoreCache
from src.scoring.features import compute_low_redundancy_and_clusters, extract_embeddings
from src.utils.config import should_use_amp, warmup_fingerprint
from src.utils.logging_utils import PhaseTimer, load_json
from src.utils.metrics import compute_accuracy_and_macro_f1
from src.utils.paths import PathManager
from src.utils.seed import seed_everything


def build_optimizer_and_scheduler(
    model: nn.Module,
    total_epochs: int,
    lr: float,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    scheduler_name: str = "cosine",
) -> Tuple[torch.optim.Optimizer, Any]:
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(lr),
        momentum=float(momentum),
        weight_decay=float(weight_decay),
    )
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(total_epochs)))
    elif scheduler_name == "multistep":
        m1 = max(1, int(total_epochs * 0.5))
        m2 = max(m1 + 1, int(total_epochs * 0.75))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[m1, m2], gamma=0.1)
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    return optimizer, scheduler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    max_samples: Optional[int] = None,
    cum_samples_start: int = 0,
    checkpoint_interval: Optional[int] = None,
    next_checkpoint_at: Optional[int] = None,
    on_checkpoint: Optional[Callable[[int], bool]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Tuple[float, int, np.ndarray]:
    """Train classifier for one epoch (optionally capped at `max_samples`).

    When `on_checkpoint`, `checkpoint_interval`, and `next_checkpoint_at` are provided,
    any batch crossing `next_checkpoint_at` is split at the exact sample boundary so
    validation runs at identical cumulative classifier training sample counts across methods.
    Returns `(avg_loss, total_samples, used_sample_ids)`.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    used_ids_chunks = []
    stop_requested = False

    for images, targets, sample_ids, _ in loader:
        if stop_requested or (should_stop is not None and should_stop()):
            break
        if max_samples is not None and total_samples >= max_samples:
            break
        if max_samples is not None and total_samples + len(targets) > max_samples:
            keep = max_samples - total_samples
            images = images[:keep]
            targets = targets[:keep]
            sample_ids = sample_ids[:keep]

        offset = 0
        batch_len = int(targets.size(0))
        while offset < batch_len:
            if should_stop is not None and should_stop():
                stop_requested = True
                break
            take = batch_len - offset
            if on_checkpoint is not None and next_checkpoint_at is not None:
                until_ckpt = next_checkpoint_at - (cum_samples_start + total_samples)
                if until_ckpt > 0 and take > until_ckpt:
                    take = until_ckpt

            sub_img = images[offset : offset + take].to(device, non_blocking=True)
            sub_tgt = targets[offset : offset + take].to(device, non_blocking=True)
            sub_ids = sample_ids[offset : offset + take]
            optimizer.zero_grad(set_to_none=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast(device_type=device.type):
                    logits = model(sub_img)
                    loss = F.cross_entropy(logits, sub_tgt)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(sub_img)
                loss = F.cross_entropy(logits, sub_tgt)
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * take
            total_samples += take
            used_ids_chunks.append(sub_ids.numpy())
            offset += take

            if on_checkpoint is not None and next_checkpoint_at is not None:
                cur_cum = cum_samples_start + total_samples
                if cur_cum >= next_checkpoint_at:
                    stop_now = bool(on_checkpoint(cur_cum))
                    if checkpoint_interval is not None and checkpoint_interval > 0:
                        while cur_cum >= next_checkpoint_at:
                            next_checkpoint_at += checkpoint_interval
                    else:
                        next_checkpoint_at = None
                    model.train()
                    if stop_now:
                        stop_requested = True
                        break

        if stop_requested:
            break

    avg_loss = total_loss / max(1, total_samples)
    used_ids = np.concatenate(used_ids_chunks, axis=0).astype(np.int64) if used_ids_chunks else np.array([], dtype=np.int64)
    return avg_loss, total_samples, used_ids


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate classifier cross-entropy loss, top-1 accuracy, and Macro-F1."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true = []
    all_pred = []

    for images, targets, _, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits.float(), targets, reduction="sum")
        preds = logits.argmax(dim=1)

        total_loss += float(loss.item())
        total_samples += int(targets.size(0))
        all_true.append(targets.cpu().numpy())
        all_pred.append(preds.cpu().numpy())

    if was_training:
        model.train()

    y_true = np.concatenate(all_true, axis=0) if all_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_pred, axis=0) if all_pred else np.array([], dtype=np.int64)
    acc, macro_f1 = compute_accuracy_and_macro_f1(y_true, y_pred, num_classes=num_classes)
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "num_samples": total_samples,
    }


def get_or_run_shared_warmup(
    cfg: Dict[str, Any],
    paths: PathManager,
    bundle: DatasetBundle,
    arch: str,
    classifier_seed: int,
    device: torch.device,
    force_recompute: bool = False,
) -> Tuple[nn.Module, torch.optim.Optimizer, Any, Optional[torch.amp.GradScaler], ScoreCache, Dict[str, Any], bool]:
    """Run or reuse shared warmup checkpoint + initial full-pool score/feature/cluster cache.

    Returns `(model, optimizer, scheduler, scaler, score_cache, warmup_meta, was_reused)`.
    """
    tr_cfg = cfg["training"]
    sc_cfg = cfg["scoring"]
    warmup_epochs = int(tr_cfg["warmup_epochs"])
    total_epochs = int(tr_cfg["total_epochs"])
    lr = float(tr_cfg["lr"])
    batch_size = int(tr_cfg["batch_size"])
    eval_bsz = int(tr_cfg["eval_batch_size"])
    use_amp = should_use_amp(cfg, device)
    reuse_warmup = bool(cfg.get("reuse", {}).get("reuse_warmup", True)) and not force_recompute

    wdir = paths.warmup_dir(
        dataset=bundle.dataset_name,
        condition=bundle.condition,
        arch=arch,
        seed=classifier_seed,
        warmup_epochs=warmup_epochs,
        lr=lr,
    )
    ckpt_path = paths.warmup_ckpt_path(wdir)
    cache_path = paths.warmup_cache_path(wdir)
    meta_path = paths.warmup_meta_path(wdir)

    seed_everything(classifier_seed)
    model = build_model(arch, num_classes=bundle.num_classes, input_size=bundle.input_size).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        total_epochs=total_epochs,
        lr=lr,
        momentum=float(tr_cfg.get("momentum", 0.9)),
        weight_decay=float(tr_cfg.get("weight_decay", 5e-4)),
        scheduler_name=str(tr_cfg.get("lr_scheduler", "cosine")),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None
    score_cache = ScoreCache(
        labels=bundle.train_labels,
        num_classes=bundle.num_classes,
        age_cap=int(sc_cfg.get("age_cap", 20)),
        refresh_seed=classifier_seed + 500,
    )

    current_fp = warmup_fingerprint(cfg, bundle.condition, arch, classifier_seed)
    if reuse_warmup and ckpt_path.exists() and cache_path.exists() and meta_path.exists():
        stored_meta = load_json(meta_path)
        if stored_meta.get("fingerprint") == current_fp:
            meta = load_warmup_checkpoint(
                ckpt_path=ckpt_path,
                meta_path=meta_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                restore_rng=True,
            )
            score_cache.load_warmup_state(cache_path)
            score_cache.record_training_uses(range(len(bundle.train_pool_aug)), epochs=warmup_epochs)
            return model, optimizer, scheduler, scaler, score_cache, meta, True

    # Freshly run warmup + anchor probe + initial full-pool scoring + feature/cluster extraction
    timer = PhaseTimer()
    state_probe = StateExtractor(
        pool_eval_dataset=bundle.train_pool_eval,
        probe_ids=bundle.state_probe_ids,
        num_classes=bundle.num_classes,
        batch_size=eval_bsz,
        cfg=cfg,
        epoch_only=False,
    )

    model_val_loader = make_loader(bundle.model_val, batch_size=eval_bsz, shuffle=False, cfg=cfg)
    warmup_eval_checkpoints = []

    samples_used = 0
    anchor_probe_loss = None
    anchor_probe_fwd = 0
    for ep in range(warmup_epochs):
        if ep == warmup_epochs - 1:
            # Plan Sec 3.2: measure anchor right before final warmup epoch
            timer.start("warmup_probe")
            anchor_probe_fwd += state_probe.record_anchor(model, device, completed_epochs=ep)
            anchor_probe_loss = state_probe.prev_mean_loss
            timer.stop("warmup_probe")

        timer.start("warmup_train")
        loader = make_loader(
            bundle.train_pool_aug,
            batch_size=batch_size,
            shuffle=True,
            cfg=cfg,
            seed=classifier_seed * 100 + ep,
        )
        train_loss, n_seen, _ = train_one_epoch(model, loader, optimizer, device, scaler=scaler, use_amp=use_amp)
        scheduler.step()
        samples_used += n_seen
        timer.stop("warmup_train")

        # Unified per-full-pool-pass checkpoint on model_val during warmup
        timer.start("warmup_model_val_eval")
        w_eval = evaluate_classifier(model, model_val_loader, bundle.num_classes, device)
        timer.stop("warmup_model_val_eval")
        w_elapsed_no_probe = (
            timer.durations_sec.get("warmup_train", 0.0)
            + timer.durations_sec.get("warmup_model_val_eval", 0.0)
        )
        w_elapsed_with_probe = w_elapsed_no_probe + timer.durations_sec.get("warmup_probe", 0.0)
        warmup_eval_checkpoints.append({
            "epoch": ep + 1,
            "cum_clf_train_samples": samples_used,
            "train_loss": round(train_loss, 6),
            "train_samples": n_seen,
            "model_val_forward_samples": int(w_eval["num_samples"]),
            "model_val_loss": round(w_eval["loss"], 6),
            "model_val_acc": round(w_eval["accuracy"], 6),
            "model_val_macro_f1": round(w_eval["macro_f1"], 6),
            "elapsed_sec_no_probe": round(w_elapsed_no_probe, 4),
            "elapsed_sec_with_probe": round(w_elapsed_with_probe, 4),
        })
    score_cache.record_training_uses(range(len(bundle.train_pool_aug)), epochs=warmup_epochs)

    # Full-pool initial scoring (EL2N + Entropy, age=0)
    timer.start("warmup_scoring")
    scoring_fwd = score_cache.score_full_pool(model, bundle.train_pool_eval, eval_bsz, device, cfg)
    timer.stop("warmup_scoring")

    # Feature extraction + sampled-neighbor low-redundancy + within-class K-Means clusters
    timer.start("warmup_feature_cluster")
    embeddings, feat_fwd = extract_embeddings(model, bundle.train_pool_eval, eval_bsz, device, cfg)
    low_red, clusters = compute_low_redundancy_and_clusters(
        embeddings=embeddings,
        labels=bundle.train_labels,
        num_classes=bundle.num_classes,
        neighbor_sample_size=int(sc_cfg.get("neighbor_sample_size", 256)),
        neighbor_top_k=int(sc_cfg.get("neighbor_top_k", 10)),
        clusters_per_class=int(sc_cfg.get("clusters_per_class", 5)),
        seed=classifier_seed,
    )
    score_cache.set_static_feature_scores(low_red, clusters)
    timer.stop("warmup_feature_cluster")

    meta = {
        "fingerprint": current_fp,
        "dataset": bundle.dataset_name,
        "condition": bundle.condition,
        "arch": arch,
        "classifier_seed": int(classifier_seed),
        "warmup_epochs": warmup_epochs,
        "total_epochs": total_epochs,
        "lr": lr,
        "samples_used": samples_used,
        "anchor_probe_loss": anchor_probe_loss,
        "anchor_probe_epoch": max(0, warmup_epochs - 1),
        "anchor_probe_fwd": anchor_probe_fwd,
        "warmup_scoring_fwd": scoring_fwd,
        "warmup_feature_fwd": feat_fwd,
        "warmup_eval_checkpoints": warmup_eval_checkpoints,
        "durations_sec": {k: round(v, 4) for k, v in timer.durations_sec.items()},
    }

    save_warmup_checkpoint(
        ckpt_path=ckpt_path,
        meta_path=meta_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        completed_epochs=warmup_epochs,
        samples_used=samples_used,
        meta=meta,
    )
    score_cache.save_warmup_state(cache_path)
    return model, optimizer, scheduler, scaler, score_cache, meta, False
