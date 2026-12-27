"""Publish completed runs from one experiment output directory."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile


RUN_FILES = (
    "summary.json", "train_log.jsonl", "eval_curve.jsonl",
    "selection_log.jsonl", "config.yaml", "final_model.pt",
)
POLICY_FILES = ("ppo_best.pt", "ppo_final.pt", "ppo_train_summary.json",
                "ppo_updates.jsonl", "ppo_episodes.jsonl")


def read_rows(path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def numbers(values, prefix):
    for key, value in values.items():
        name = f"{prefix}/{key}"
        if isinstance(value, dict):
            yield from numbers(value, name)
        elif isinstance(value, list):
            yield from numbers(dict(enumerate(value)), name)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            yield name, value


def publish_swanlab(root, runs, policies, project, workspace):
    import swanlab

    swanlab.login(api_key=os.environ["SWANLAB_API_KEY"])
    for summary_file in runs:
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        run_dir = summary_file.parent
        label = "/".join(run_dir.relative_to(root / "runs").parts)
        options = {"workspace": workspace} if workspace else {}
        swanlab.init(
            project=project, experiment_name=label.replace("/", "-"),
            config={"run": label, "seeds": summary.get("seeds", {}),
                    "device": summary.get("device")}, mode="cloud", **options,
        )
        try:
            # Each series keeps its own order. Log its actual epoch/sample count with it.
            for filename, prefix in (
                ("train_log.jsonl", "train"),
                ("eval_curve.jsonl", "validation"),
                ("selection_log.jsonl", "selection"),
            ):
                for row in read_rows(run_dir / filename):
                    phase = row.pop("phase", None)
                    scope = f"{prefix}/{phase}" if phase else prefix
                    swanlab.log(dict(numbers(row, scope)))
            swanlab.log(dict(numbers({
                "test_accuracy": summary.get("test_accuracy"),
                "test_macro_f1": summary.get("test_macro_f1"),
                "test_loss": summary.get("test_loss"),
                "reached_target": summary.get("reached_target"),
                "time_to_target_deploy_sec": summary.get("time_to_target_deploy_sec"),
                "time_to_target_cold_start_sec": summary.get("time_to_target_cold_start_sec"),
                "budget": summary.get("budget", {}),
                "cost": summary.get("cost", {}),
                "noise_stats": summary.get("noise_stats", {}),
                "duplicate_stats": summary.get("duplicate_stats", {}),
            }, "final")))
        finally:
            swanlab.finish()

    for metadata in policies:
        label = metadata.parent.relative_to(root).as_posix()
        summary = json.loads(metadata.read_text(encoding="utf-8"))
        options = {"workspace": workspace} if workspace else {}
        swanlab.init(
            project=project, experiment_name=label.replace("/", "-"),
            config={"run": label, "dataset": summary.get("dataset"),
                    "variant": summary.get("variant")}, mode="cloud", **options,
        )
        try:
            for filename, prefix in (("ppo_episodes.jsonl", "episode"), ("ppo_updates.jsonl", "update")):
                for row in read_rows(metadata.with_name(filename)):
                    swanlab.log(dict(numbers(row, prefix)))
            swanlab.log(dict(numbers(summary, "final")))
        finally:
            swanlab.finish()


def stage_artifacts(root, runs, policies, stage):
    def copy(path):
        if path.is_file() and not path.is_symlink():
            target = stage / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    for summary in runs:
        for name in RUN_FILES:
            copy(summary.with_name(name))
    for metadata in policies:
        for name in POLICY_FILES:
            copy(metadata.with_name(name))
    for path in (root / "dev" / "interval_sweep").glob("*/sweep*.json"):
        copy(path)
    for directory, suffixes in (("tables", {".csv", ".md"}), ("figures", {".png"})):
        for path in (root / "analysis" / directory).glob("*"):
            if path.suffix in suffixes:
                copy(path)


def publish_modelscope(root, runs, policies, repo, prefix):
    from modelscope.hub.api import HubApi

    with tempfile.TemporaryDirectory(prefix="campus-lab-publish-") as temp:
        stage = Path(temp)
        stage_artifacts(root, runs, policies, stage)
        api = HubApi()
        api.login(os.environ["MODELSCOPE_API_TOKEN"])
        api.upload_folder(repo_id=repo, folder_path=str(stage), path_in_repo=prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--swanlab-project")
    parser.add_argument("--swanlab-workspace")
    parser.add_argument("--modelscope-repo", nargs="?", const="PPO_Data_Pruning/data_pruning",
                        help="Upload to ModelScope (default repository when flag is given: PPO_Data_Pruning/data_pruning)")
    parser.add_argument("--modelscope-prefix", default="experiments")
    args = parser.parse_args()
    if not (args.swanlab_project or args.modelscope_repo):
        parser.error("Choose at least one upload destination.")
    if args.swanlab_project and not os.environ.get("SWANLAB_API_KEY"):
        parser.error("Set SWANLAB_API_KEY on the cloud host.")
    if args.modelscope_repo and not os.environ.get("MODELSCOPE_API_TOKEN"):
        parser.error("Set MODELSCOPE_API_TOKEN on the cloud host.")
    root = args.output_root.resolve()
    runs = sorted(path for path in (root / "runs").rglob("summary.json")
                  if (path.parent / "final_model.pt").is_file())
    policies = sorted(path for directory in ("ppo_policies", "dev/interval_sweep")
                      for path in (root / directory).rglob("ppo_train_summary.json"))
    if not (runs or policies):
        parser.error(f"No completed classifier or PPO runs in {root}")

    destinations = (
        ("SwanLab", args.swanlab_project,
         lambda: publish_swanlab(root, runs, policies, args.swanlab_project, args.swanlab_workspace)),
        ("ModelScope", args.modelscope_repo,
         lambda: publish_modelscope(root, runs, policies, args.modelscope_repo, args.modelscope_prefix)),
    )
    failed = []
    for name, enabled, publish in destinations:
        if enabled:
            try:
                publish()
                print(f"{name}: published {len(runs)} classifier run(s) and {len(policies)} PPO run(s).")
            except Exception as error:
                print(f"{name}: upload failed ({type(error).__name__}).")
                failed.append(name)
    if failed:
        raise SystemExit("Upload incomplete: " + ", ".join(failed))


if __name__ == "__main__":
    main()
