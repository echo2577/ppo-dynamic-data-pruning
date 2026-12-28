"""Dataset wrappers with stable sample_id/source_id tracking and standard augmentations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.data.splits import get_or_create_split_manifest
from src.utils.paths import PathManager


class SyntheticImageDataset(Dataset):
    """Deterministic synthetic image dataset for fast offline smoke tests."""

    def __init__(self, num_samples: int, num_classes: int, image_size: int = 32, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_classes = num_classes
        # Class prototypes + Gaussian noise so a classifier can genuinely learn > chance
        prototypes = rng.normal(0.0, 1.0, size=(num_classes, 3, image_size, image_size)).astype(np.float32)
        labels = (np.arange(num_samples, dtype=np.int64) % num_classes)
        rng.shuffle(labels)
        images = prototypes[labels] * 0.5 + rng.normal(0.0, 0.5, size=(num_samples, 3, image_size, image_size)).astype(np.float32)
        self.images = torch.from_numpy(images)
        self.targets = labels.tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.images[idx], int(self.targets[idx])


class TinyImageNetDataset(Dataset):
    """Loader for Tiny-ImageNet-200 (`train` and labeled `val` splits)."""

    def __init__(self, root: Path, split: str = "train", transform: Optional[Any] = None):
        self.root = Path(root) / "tiny-imagenet-200"
        self.split = split
        self.transform = transform
        if not self.root.exists():
            raise FileNotFoundError(
                f"Tiny-ImageNet directory not found at {self.root}. "
                "Please download and extract tiny-imagenet-200 into data/tiny-imagenet-200/."
            )

        wnids_path = self.root / "wnids.txt"
        wnids = [line.strip() for line in wnids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.class_to_idx = {w: i for i, w in enumerate(wnids)}

        self.samples: List[Tuple[Path, int]] = []
        self.targets: List[int] = []

        if split == "train":
            train_dir = self.root / "train"
            for wnid, cls_idx in self.class_to_idx.items():
                img_dir = train_dir / wnid / "images"
                for img_path in sorted(img_dir.glob("*.JPEG")):
                    self.samples.append((img_path, cls_idx))
                    self.targets.append(cls_idx)
        elif split == "val":
            ann_path = self.root / "val" / "val_annotations.txt"
            img_dir = self.root / "val" / "images"
            for line in ann_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split("\t")
                if len(parts) >= 2 and parts[1] in self.class_to_idx:
                    cls_idx = self.class_to_idx[parts[1]]
                    self.samples.append((img_dir / parts[0], cls_idx))
                    self.targets.append(cls_idx)
        else:
            raise ValueError(f"Unknown Tiny-ImageNet split: {split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        path, target = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


class IndexedPoolDataset(Dataset):
    """Wraps a base dataset with explicit pool IDs, overridden (possibly noisy) labels, and source IDs.

    Always returns `(image, train_label, sample_id, source_id)`.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        raw_indices: Sequence[int],
        labels: Sequence[int],
        source_ids: Optional[Sequence[int]] = None,
        sample_ids: Optional[Sequence[int]] = None,
    ):
        self.base_dataset = base_dataset
        self.raw_indices = list(raw_indices)
        self.labels = [int(y) for y in labels]
        self.sample_ids = list(range(len(self.raw_indices))) if sample_ids is None else list(sample_ids)
        self.source_ids = list(self.sample_ids) if source_ids is None else list(source_ids)

    def __len__(self) -> int:
        return len(self.raw_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, int]:
        img, _ = self.base_dataset[self.raw_indices[idx]]
        return img, self.labels[idx], self.sample_ids[idx], self.source_ids[idx]

    def subset_by_pool_ids(self, pool_ids: Sequence[int]) -> "IndexedPoolDataset":
        return IndexedPoolDataset(
            base_dataset=self.base_dataset,
            raw_indices=[self.raw_indices[i] for i in pool_ids],
            labels=[self.labels[i] for i in pool_ids],
            source_ids=[self.source_ids[i] for i in pool_ids],
            sample_ids=[self.sample_ids[i] for i in pool_ids],
        )


_TRANSFORM_SPECS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 4),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 4),
    "tiny_imagenet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821), 8),
}


def get_transforms(dataset_name: str, input_size: int) -> Tuple[Any, Any]:
    """Return `(train_transform, eval_transform)` for a dataset."""
    if dataset_name == "synthetic":
        return None, None
    if dataset_name not in _TRANSFORM_SPECS:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")
    mean, std, pad = _TRANSFORM_SPECS[dataset_name]
    train_tf = transforms.Compose([
        transforms.RandomCrop(input_size, padding=pad),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


@dataclass
class DatasetBundle:
    """All datasets and metadata for a single (dataset, condition, seed) setup."""

    dataset_name: str
    condition: str
    num_classes: int
    input_size: int
    train_pool_aug: IndexedPoolDataset   # With training augmentations (for classifier backprop)
    train_pool_eval: IndexedPoolDataset  # Deterministic eval transform (for scoring, features, state probe)
    ctrl_val: IndexedPoolDataset         # PPO reward evaluation set (clean)
    model_val: IndexedPoolDataset        # Model selection / time-to-accuracy validation set (clean)
    test_set: IndexedPoolDataset         # Final held-out test set (clean)
    state_probe_ids: List[int]           # Fixed pool IDs inside train_pool_eval for state calculation
    train_labels: np.ndarray             # Labels seen during training (may be noisy)
    clean_labels: np.ndarray             # Original clean labels (analysis only)
    is_noisy: np.ndarray                 # Boolean mask (analysis only)
    source_ids: np.ndarray               # Source IDs for duplicate analysis


def load_dataset_bundle(
    cfg: Dict[str, Any],
    paths: PathManager,
    condition: str = "clean",
    seed: int = 42,
) -> DatasetBundle:
    """Load raw datasets, build/load deterministic split manifest, and wrap into DatasetBundle."""
    ds_cfg = cfg["dataset"]
    name = ds_cfg["name"]
    num_classes = int(ds_cfg["num_classes"])
    input_size = int(ds_cfg["input_size"])
    data_root = paths.data_root
    data_root.mkdir(parents=True, exist_ok=True)

    train_tf, eval_tf = get_transforms(name, input_size)

    if name == "cifar10":
        raw_train_aug = datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=train_tf)
        raw_train_eval = datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=eval_tf)
        raw_test = datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=eval_tf)
        raw_train_labels = np.asarray(raw_train_aug.targets, dtype=np.int64)
        raw_test_labels = np.asarray(raw_test.targets, dtype=np.int64)
    elif name == "cifar100":
        raw_train_aug = datasets.CIFAR100(root=str(data_root), train=True, download=True, transform=train_tf)
        raw_train_eval = datasets.CIFAR100(root=str(data_root), train=True, download=True, transform=eval_tf)
        raw_test = datasets.CIFAR100(root=str(data_root), train=False, download=True, transform=eval_tf)
        raw_train_labels = np.asarray(raw_train_aug.targets, dtype=np.int64)
        raw_test_labels = np.asarray(raw_test.targets, dtype=np.int64)
    elif name == "tiny_imagenet":
        raw_train_aug = TinyImageNetDataset(root=data_root, split="train", transform=train_tf)
        raw_train_eval = TinyImageNetDataset(root=data_root, split="train", transform=eval_tf)
        raw_test = TinyImageNetDataset(root=data_root, split="val", transform=eval_tf)
        raw_train_labels = np.asarray(raw_train_aug.targets, dtype=np.int64)
        raw_test_labels = np.asarray(raw_test.targets, dtype=np.int64)
    elif name == "synthetic":
        sizes = ds_cfg["split_sizes"]
        n_train_total = int(sizes["train_pool"]) + int(sizes["ctrl_val"]) + int(sizes["model_val"])
        n_test = int(sizes.get("test", 50))
        raw_train_aug = SyntheticImageDataset(n_train_total, num_classes, input_size, seed=101)
        raw_train_eval = raw_train_aug
        raw_test = SyntheticImageDataset(n_test, num_classes, input_size, seed=202)
        raw_train_labels = np.asarray(raw_train_aug.targets, dtype=np.int64)
        raw_test_labels = np.asarray(raw_test.targets, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    manifest = get_or_create_split_manifest(
        cfg=cfg,
        paths=paths,
        raw_train_labels=raw_train_labels,
        condition=condition,
        seed=seed,
    )

    train_raw_idx = manifest["train_raw_indices"]
    ctrl_raw_idx = manifest["ctrl_val_raw_indices"]
    model_raw_idx = manifest["model_val_raw_indices"]

    train_pool_aug = IndexedPoolDataset(
        base_dataset=raw_train_aug,
        raw_indices=train_raw_idx,
        labels=manifest["train_labels"],
        source_ids=manifest["source_ids"],
    )
    train_pool_eval = IndexedPoolDataset(
        base_dataset=raw_train_eval,
        raw_indices=train_raw_idx,
        labels=manifest["train_labels"],
        source_ids=manifest["source_ids"],
    )
    ctrl_val = IndexedPoolDataset(
        base_dataset=raw_train_eval,
        raw_indices=ctrl_raw_idx,
        labels=raw_train_labels[ctrl_raw_idx].tolist(),
    )
    model_val = IndexedPoolDataset(
        base_dataset=raw_train_eval,
        raw_indices=model_raw_idx,
        labels=raw_train_labels[model_raw_idx].tolist(),
    )
    test_set = IndexedPoolDataset(
        base_dataset=raw_test,
        raw_indices=list(range(len(raw_test))),
        labels=raw_test_labels.tolist(),
    )

    return DatasetBundle(
        dataset_name=name,
        condition=condition,
        num_classes=num_classes,
        input_size=input_size,
        train_pool_aug=train_pool_aug,
        train_pool_eval=train_pool_eval,
        ctrl_val=ctrl_val,
        model_val=model_val,
        test_set=test_set,
        state_probe_ids=[int(i) for i in manifest["state_probe_pool_ids"]],
        train_labels=np.asarray(manifest["train_labels"], dtype=np.int64),
        clean_labels=np.asarray(manifest["clean_labels"], dtype=np.int64),
        is_noisy=np.asarray(manifest["is_noisy"], dtype=bool),
        source_ids=np.asarray(manifest["source_ids"], dtype=np.int64),
    )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    cfg: Dict[str, Any],
    seed: Optional[int] = None,
) -> DataLoader:
    proj = cfg.get("project", {})
    num_workers = int(proj.get("num_workers", 0))
    pin_memory = bool(proj.get("pin_memory", False)) and torch.cuda.is_available()
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        drop_last=False,
    )
