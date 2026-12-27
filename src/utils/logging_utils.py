"""Structured JSON/JSONL logging and wall-clock / GPU-hour cost accounting."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class JsonlLogger:
    """Append-only JSONL logger for training steps, selection decisions, and eval curves."""

    def __init__(self, path: str | Path, reset: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if reset and self.path.exists():
            self.path.unlink()

    def log(self, record: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class PhaseTimer:
    """Tracks wall-clock duration per named phase (warmup, scoring, feature, train, eval, etc.)."""

    def __init__(self, sync_cuda: bool = True):
        self.sync_cuda = sync_cuda and torch.cuda.is_available()
        self.durations_sec: Dict[str, float] = {}
        self._starts: Dict[str, float] = {}

    def _now(self) -> float:
        if self.sync_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def start(self, phase: str) -> None:
        self._starts[phase] = self._now()

    def stop(self, phase: str) -> float:
        elapsed = self._now() - self._starts.pop(phase)
        self.durations_sec[phase] = self.durations_sec.get(phase, 0.0) + elapsed
        return elapsed

    def add(self, phase: str, seconds: float) -> None:
        self.durations_sec[phase] = self.durations_sec.get(phase, 0.0) + float(seconds)

    def total_sec(self) -> float:
        return sum(self.durations_sec.values())

    def to_gpu_hours(self, seconds: Optional[float] = None) -> float:
        sec = self.total_sec() if seconds is None else seconds
        return sec / 3600.0


@dataclass
class CostReport:
    """Separates standalone deployment cost, actual rented wall time (with reuse), and cold-start cost."""

    device_type: str = "cpu"
    ppo_gpu_hours: float = 0.0
    deploy_time_sec: float = 0.0
    actual_wall_time_sec: float = 0.0
    ppo_train_time_sec: float = 0.0
    phase_breakdown_sec: Dict[str, float] = field(default_factory=dict)

    @property
    def deploy_gpu_hours(self) -> float:
        return self.deploy_time_sec / 3600.0 if self.device_type == "cuda" else 0.0

    @property
    def cold_start_time_sec(self) -> float:
        return self.deploy_time_sec + self.ppo_train_time_sec

    @property
    def cold_start_gpu_hours(self) -> float:
        return self.deploy_gpu_hours + self.ppo_gpu_hours

    def to_dict(self) -> Dict[str, Any]:
        return {
            "deploy_time_sec": round(self.deploy_time_sec, 4),
            "deploy_gpu_hours": round(self.deploy_gpu_hours, 6),
            "actual_wall_time_sec": round(self.actual_wall_time_sec, 4),
            "ppo_train_time_sec": round(self.ppo_train_time_sec, 4),
            "ppo_train_gpu_hours": round(self.ppo_gpu_hours, 6),
            "cold_start_time_sec": round(self.cold_start_time_sec, 4),
            "cold_start_gpu_hours": round(self.cold_start_gpu_hours, 6),
            "phase_breakdown_sec": {k: round(v, 4) for k, v in self.phase_breakdown_sec.items()},
        }
