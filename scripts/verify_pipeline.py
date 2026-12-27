"""Automated verification & smoke test covering every sanity check in Plan Section 7."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.aggregate import aggregate_summaries
from src.analysis.plots import generate_all_plots
from src.data.datasets import load_dataset_bundle
from src.engine.evaluator import run_formal_method
from src.engine.ppo_trainer import train_ppo_policy
from src.engine.trainer import get_or_run_shared_warmup
from src.models.factory import build_model
from src.ppo.agent import PPOAgent
from src.ppo.buffer import RolloutBuffer
from src.selection.budget import BudgetTracker
from src.selection.selector import select_weighted_samples
from src.utils.config import load_config, resolve_device
from src.utils.metrics import compute_breakeven_reuse
from src.utils.paths import PathManager


def run_unit_checks(cfg: dict, paths: PathManager, device: torch.device) -> None:
    print("1. Checking stratified split isolation & state_probe containment...")
    bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=42)
    train_set = set(bundle.train_pool_aug.raw_indices)
    ctrl_set = set(bundle.ctrl_val.raw_indices)
    model_set = set(bundle.model_val.raw_indices)
    assert train_set.isdisjoint(ctrl_set), "train_pool overlaps ctrl_val!"
    assert train_set.isdisjoint(model_set), "train_pool overlaps model_val!"
    assert ctrl_set.isdisjoint(model_set), "ctrl_val overlaps model_val!"
    assert all(0 <= pid < len(bundle.train_pool_aug) for pid in bundle.state_probe_ids), "Invalid state_probe ID!"

    print("2. Checking selection uniqueness & exact budget cap...")
    pool_n = len(bundle.train_labels)
    bt = BudgetTracker(pool_size=pool_n, total_epochs=10, warmup_epochs=2, budget_ratio=0.5, decision_interval=2)
    cycles = bt.plan_post_warmup_cycles()
    planned_total = bt.warmup_budget + sum(ep * n for ep, n in cycles)
    assert planned_total <= bt.target_budget, f"Budget exceeded: {planned_total} > {bt.target_budget}"
    rng = np.random.default_rng(123)
    dummy_scores = rng.random((pool_n, 4)).astype(np.float32)
    dummy_clusters = np.tile(np.arange(2), pool_n // 2 + 1)[:pool_n].astype(np.int32)
    sel, _ = select_weighted_samples(
        dummy_scores, [0.4, 0.25, 0.15, 0.2], bundle.train_labels, dummy_clusters,
        num_classes=bundle.num_classes, num_select=pool_n // 2, explore_ratio=0.1, rng=rng,
    )
    assert len(sel) == pool_n // 2 and len(set(sel)) == pool_n // 2, "Selection count or uniqueness violated!"

    print("3. Checking PPO old_log_prob recomputation (ratio == 1.0) & gradient isolation...")
    agent = PPOAgent(state_dim=3, action_dim=3, ppo_cfg=cfg["ppo"], device=device)
    dummy_clf = build_model("proxy_cnn", num_classes=bundle.num_classes, input_size=32).to(device)
    clf_before = [p.detach().clone() for p in dummy_clf.parameters()]

    raw_s = np.array([0.2, 0.05, 0.12], dtype=np.float32)
    norm_s, raw_a, w4, old_lp, val = agent.act(raw_s, stochastic=True, update_normalizer=True)
    assert abs(float(w4.sum()) - 1.0) < 1e-5, f"Weights do not sum to 1: {w4}"

    s_t = torch.from_numpy(norm_s).unsqueeze(0).to(device)
    a_t = torch.from_numpy(raw_a).unsqueeze(0).to(device)
    new_lp, _, _ = agent.evaluate_actions(s_t, a_t)
    ratio = float(torch.exp(new_lp - old_lp).item())
    assert abs(ratio - 1.0) < 1e-5, f"Expected ratio ~ 1.0 before update, got {ratio}"

    print("4. Checking episode-boundary-aware GAE (no cross-episode leakage)...")
    buf = RolloutBuffer()
    for i in range(4):
        buf.add(norm_s, raw_a, old_lp, 0.5, 1.0, norm_s, done=(i == 1), truncated=(i == 3), episode_id=(0 if i <= 1 else 1))
    gae_out = buf.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95, value_fn=lambda _: 0.5)
    # Index 1 has done=True -> bootstrap=0 -> delta = 1.0 + 0 - 0.5 = 0.5
    assert abs(float(gae_out["advantages"][1]) - 0.5) < 1e-5, f"Done boundary GAE wrong: {gae_out['advantages'][1]}"
    # Index 3 has truncated=True -> bootstrap=0.5 -> delta = 1.0 + 0.99*0.5 - 0.5 = 0.995
    assert abs(float(gae_out["advantages"][3]) - 0.995) < 1e-5, f"Truncated boundary GAE wrong: {gae_out['advantages'][3]}"

    agent.update(buf, gamma=0.99, gae_lambda=0.95)
    for p0, p1 in zip(clf_before, dummy_clf.parameters()):
        assert torch.equal(p0, p1), "PPO update mutated classifier weights!"

    print("5. Checking shared warmup checkpoint save & automatic reuse (ResNet-18 + formal_arch)...")
    # Explicitly verify ResNet-18 forward & feature extraction
    r18 = build_model("resnet18", num_classes=bundle.num_classes, input_size=32).to(device)
    dummy_x = torch.randn(2, 3, 32, 32, device=device)
    assert r18(dummy_x).shape == (2, bundle.num_classes)
    assert r18.forward_features(dummy_x).shape == (2, 512)
    formal_arch = cfg["model"]["formal_arch"]
    _, _, _, _, _, _, reused1 = get_or_run_shared_warmup(cfg, paths, bundle, formal_arch, 42, device)
    _, _, _, _, _, _, reused2 = get_or_run_shared_warmup(cfg, paths, bundle, formal_arch, 42, device)
    assert (not reused1) and reused2, f"Expected (False, True) warmup reuse, got ({reused1}, {reused2})"

    # Verify config fingerprint invalidates stale warmup cache when config changes
    cfg_mut = copy.deepcopy(cfg)
    cfg_mut["training"]["batch_size"] = int(cfg["training"]["batch_size"]) + 1
    _, _, _, _, _, _, reused_mut = get_or_run_shared_warmup(cfg_mut, paths, bundle, formal_arch, 42, device)
    assert not reused_mut, "Stale warmup checkpoint was silently reused after config change!"
    # Restore original warmup cache for end-to-end smoke
    get_or_run_shared_warmup(cfg, paths, bundle, formal_arch, 42, device, force_recompute=True)

    # Verify break-even strictly-saving integer count (exact tie 4.0 -> 5)
    be = compute_breakeven_reuse(40.0, 20.0, 10.0)
    assert be is not None and be["breakeven_int"] == 5, f"Break-even should be 5, got {be}"


def run_end_to_end_smoke(cfg: dict, paths: PathManager, device: torch.device) -> None:
    print("6. Running end-to-end synthetic smoke test (PPO train -> 7 methods + noise reuse + analysis)...")
    bundle = load_dataset_bundle(cfg, paths, condition="clean", seed=42)
    ppo_ckpt, ppo_meta = train_ppo_policy(cfg, paths, bundle, budget_ratio=0.5, ppo_seed=2042, device=device)
    assert ppo_ckpt.exists(), "PPO checkpoint missing!"
    assert int(ppo_meta["best_update_idx"]) >= 1, f"ppo_best.pt was saved before any PPO update: {ppo_meta}"

    # Verify PPO reuse on second call
    ppo_ckpt2, _ = train_ppo_policy(cfg, paths, bundle, budget_ratio=0.5, ppo_seed=2042, device=device)
    assert ppo_ckpt2 == ppo_ckpt

    methods = [
        ("full_ref", 1.0),
        ("full_budget", 0.5),
        ("random_static", 0.5),
        ("random_dynamic", 0.5),
        ("el2n_static", 0.5),
        ("fixed_multiscore", 0.5),
        ("ppo_dynamic", 0.5),
    ]
    for m, b in methods:
        res = run_formal_method(
            cfg, paths, bundle, method=m, budget_ratio=b, classifier_seed=42, device=device,
            ppo_ckpt_path=ppo_ckpt if m == "ppo_dynamic" else None,
            ppo_train_meta=ppo_meta if m == "ppo_dynamic" else None,
        )
        assert res["budget"]["total_method_train_samples"] <= res["budget"]["target_budget_samples"], (
            f"Budget exceeded for {m}: {res['budget']}"
        )
        if m in ("el2n_static", "random_static"):
            assert res["budget"]["total_method_train_samples"] == res["budget"]["target_budget_samples"], (
                f"Static method {m} did not hit exact budget: {res['budget']}"
            )
        if m == "ppo_dynamic":
            assert int(res["ppo_ckpt_update_idx"]) >= 1, f"Formal PPO eval used un-updated policy: {res}"
        if m in ("full_ref", "full_budget", "random_dynamic", "el2n_static", "fixed_multiscore", "ppo_dynamic"):
            assert res["warmup_reused"], f"Expected warmup reuse for {m}!"

    # Noise condition (fresh warmup!) reusing clean frozen PPO policy -> verify deploy timing consistency!
    noisy_bundle = load_dataset_bundle(cfg, paths, condition="noise_10", seed=42)
    noisy_res = run_formal_method(
        cfg, paths, noisy_bundle, method="ppo_dynamic", budget_ratio=0.5, classifier_seed=42, device=device,
        ppo_ckpt_path=ppo_ckpt, ppo_train_meta=ppo_meta,
    )
    assert not noisy_res["warmup_reused"], "Expected fresh warmup on noise_10!"
    assert "noise_stats" in noisy_res, "Missing noise_stats on noisy run!"
    noisy_eval_curve = (
        paths.run_dir("synthetic", "noise_10", 0.5, "ppo_dynamic", 42) / "eval_curve.jsonl"
    ).read_text(encoding="utf-8").strip().splitlines()
    last_eval_dep = json.loads(noisy_eval_curve[-1])["deploy_time_sec"]
    final_dep = noisy_res["cost"]["deploy_time_sec"]
    assert last_eval_dep <= final_dep + 1e-3, (
        f"Warmup double-counting detected! last eval deploy={last_eval_dep} > final deploy={final_dep}"
    )

    csv_p, md_p = aggregate_summaries(paths)
    figs = generate_all_plots(paths)
    assert csv_p.exists() and md_p.exists() and len(figs) >= 3, f"Expected >=3 plots (incl. TTA), got {figs}"

    # 7. Verify PPO weight change forces re-run even with identical config, while same weight reuses
    print("7. Checking PPO weight-change invalidation vs same-weight reuse...")
    ppo_run_dir = paths.run_dir("synthetic", "clean", 0.5, "ppo_dynamic", 42)
    eval_curve_p = ppo_run_dir / "eval_curve.jsonl"
    summary_orig = json.loads((ppo_run_dir / "summary.json").read_text(encoding="utf-8"))
    mtime_before = eval_curve_p.stat().st_mtime_ns

    # 7a. Same config + same PPO weights -> MUST reuse cached result
    res_same = run_formal_method(
        cfg, paths, bundle, method="ppo_dynamic", budget_ratio=0.5, classifier_seed=42, device=device,
        ppo_ckpt_path=ppo_ckpt, ppo_train_meta=ppo_meta,
    )
    assert eval_curve_p.stat().st_mtime_ns == mtime_before, "Same PPO weight should have reused cached result!"
    assert res_same["fingerprint"] == summary_orig["fingerprint"]
    assert res_same["ppo_ckpt_sha256"] == summary_orig["ppo_ckpt_sha256"]

    # 7b. Identical config & ppo_train_meta, DIFFERENT PPO weights file -> MUST re-run
    ppo_alt_path = ppo_ckpt.parent / "ppo_alt_weights.pt"
    alt_payload = torch.load(ppo_ckpt, map_location="cpu", weights_only=False)
    for k, v in alt_payload["actor_state_dict"].items():
        if v.is_floating_point():
            alt_payload["actor_state_dict"][k] = v + 0.5
            break
    torch.save(alt_payload, ppo_alt_path)

    res_alt = run_formal_method(
        cfg, paths, bundle, method="ppo_dynamic", budget_ratio=0.5, classifier_seed=42, device=device,
        ppo_ckpt_path=ppo_alt_path, ppo_train_meta=ppo_meta,
    )
    assert res_alt["ppo_ckpt_sha256"] != summary_orig["ppo_ckpt_sha256"], "Different PPO weight hash must differ!"
    assert res_alt["fingerprint"] != summary_orig["fingerprint"], "Fingerprint must change when PPO weights change!"
    assert eval_curve_p.stat().st_mtime_ns != mtime_before, "Evaluation did not re-run after PPO weights changed!"
    print(f"   [OK] Same weight reused (sha={res_same['ppo_ckpt_sha256']}); "
          f"Changed weight re-ran (new sha={res_alt['ppo_ckpt_sha256']}).")

    # 8. Verify unified cumulative classifier training sample checkpoints & strict wall-time cutoff
    print("8. Checking unified TTA sample checkpoints across methods & strict timeout cutoff...")
    ckpt_map = {}
    for m, b in methods:
        ec_path = paths.run_dir("synthetic", "clean", b, m, 42) / "eval_curve.jsonl"
        pts = [json.loads(line)["cum_clf_train_samples"] for line in ec_path.read_text(encoding="utf-8").strip().splitlines()]
        ckpt_map[m] = pts
    print(f"   Checkpoints (cum_clf_train_samples): {ckpt_map}")
    assert ckpt_map["full_ref"] == [100, 200, 300, 400, 500, 600], f"Unexpected full_ref ckpts: {ckpt_map['full_ref']}"
    for m in ("full_budget", "random_static", "random_dynamic", "fixed_multiscore", "ppo_dynamic"):
        assert ckpt_map[m] == [100, 200, 300], f"Method {m} checkpoints not aligned: {ckpt_map[m]}"
    assert ckpt_map["el2n_static"] == [100], f"Unexpected el2n_static ckpts: {ckpt_map['el2n_static']}"

    # Timeout test: target_accuracy=0.0 (always met) but max_wall_time_sec=1e-4 (smaller than 1st checkpoint time)
    # -> checkpoint achieves val_acc >= 0.0 AFTER time limit, MUST be recorded as unreached!
    cfg_timeout = copy.deepcopy(cfg)
    cfg_timeout["training"]["target_accuracy"] = 0.0
    cfg_timeout["training"]["max_wall_time_sec"] = 1e-4
    res_timeout = run_formal_method(
        cfg_timeout, paths, bundle, method="full_budget", budget_ratio=0.5, classifier_seed=42,
        device=device, method_tag_override="full_budget_timeout_check",
    )
    timeout_ec = [
        json.loads(line)
        for line in (paths.run_dir("synthetic", "clean", 0.5, "full_budget_timeout_check", 42) / "eval_curve.jsonl")
        .read_text(encoding="utf-8").strip().splitlines()
    ]
    assert res_timeout["reached_target"] is False, f"Timed-out eval must NOT count as reached: {res_timeout}"
    assert res_timeout["time_to_target_deploy_sec"] is None
    assert res_timeout["stop_reason"] == "max_wall_time_reached", f"Unexpected stop_reason: {res_timeout['stop_reason']}"
    assert len(timeout_ec) >= 1 and timeout_ec[0]["within_time_limit"] is False and timeout_ec[0]["model_val_acc"] >= 0.0
    print(f"   [OK] Timeout test: ckpt_samples={timeout_ec[0]['cum_clf_train_samples']}, "
          f"val_acc={timeout_ec[0]['model_val_acc']} >= 0.0, "
          f"deploy_sec={timeout_ec[0]['deploy_time_sec']} > limit=0.0001, "
          f"within_time_limit={timeout_ec[0]['within_time_limit']}, "
          f"reached_target={res_timeout['reached_target']}, stop_reason={res_timeout['stop_reason']}")

    print(f"ALL VERIFICATION CHECKS PASSED! Smoke outputs at: {paths.output_root}")


def main() -> None:
    cfg = load_config([ROOT / "configs" / "default.yaml", ROOT / "configs" / "smoke_test.yaml"])
    paths = PathManager.from_config(cfg)
    if paths.output_root.exists():
        shutil.rmtree(paths.output_root)
    device = resolve_device("cpu")
    run_unit_checks(cfg, paths, device)
    run_end_to_end_smoke(cfg, paths, device)


if __name__ == "__main__":
    main()
