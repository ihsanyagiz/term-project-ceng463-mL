"""Unified loaders for EuroSAT, DTD and Flowers102 (torchvision backends).

Every dataset is exposed as a :class:`DatasetPool`: one indexable dataset that
yields ``(image, label)``, the label of every sample (read from metadata, without
decoding images), the class names used for prompting, and a **fixed** test index
set that never depends on the experiment seed:

  * DTD (partition 1) and Flowers102: pool = official train + val, test = official test.
  * EuroSAT (no official split): a stratified 30 % hold-out drawn once with
    ``EUROSAT_TEST_SEED`` (identical for all seeds/shots).

Few-shot train/val indices are then drawn with
:func:`src.data.splits.make_few_shot_splits` (``test_indices=pool.test_indices``).

Optional smoke check / download (needs internet, not used by unit tests)::

    python -m src.data.datasets --download --root data --dataset all
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

from torch.utils.data import ConcatDataset, Dataset, Subset

from src.data.prompts import get_class_names
from src.data.splits import make_few_shot_splits, stratified_holdout

PathLike = Union[str, Path]

DATASET_NAMES: Tuple[str, ...] = ("eurosat", "dtd", "flowers102")
EUROSAT_TEST_FRACTION = 0.3
EUROSAT_TEST_SEED = 0  # fixed project-wide; never the experiment seed


@dataclass
class DatasetPool:
    """A labelled image pool with a fixed held-out test set."""

    name: str
    dataset: Dataset
    labels: List[int]
    class_names: List[str]
    test_indices: List[int]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.dataset[idx]  # (image, label)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def subset(self, indices: Sequence[int]) -> Subset:
        return Subset(self.dataset, list(indices))


def _labels_of(ds: Dataset) -> List[int]:
    """Read labels from torchvision metadata without loading any image."""
    for attr in ("targets", "_labels"):
        if hasattr(ds, attr):
            return [int(y) for y in getattr(ds, attr)]
    raise AttributeError(f"Cannot read labels from {type(ds).__name__}.")


def build_pool(
    name: str,
    parts: Sequence[Tuple[Dataset, Sequence[int]]],
    test_part: Optional[int],
    class_names: List[str],
    test_fraction: float = EUROSAT_TEST_FRACTION,
    test_seed: int = EUROSAT_TEST_SEED,
) -> DatasetPool:
    """Concatenate dataset parts into one pool.

    If ``test_part`` is an index into ``parts``, that part becomes the test set;
    if it is ``None`` a stratified hold-out of ``test_fraction`` is drawn with
    the fixed ``test_seed``.
    """
    datasets = [ds for ds, _ in parts]
    labels: List[int] = []
    test_indices: List[int] = []
    offset = 0
    for i, (ds, lab) in enumerate(parts):
        lab = [int(y) for y in lab]
        if len(lab) != len(ds):
            raise ValueError(f"Part {i} of {name}: {len(lab)} labels for {len(ds)} samples.")
        if test_part is not None and i == test_part:
            test_indices.extend(range(offset, offset + len(lab)))
        labels.extend(lab)
        offset += len(lab)
    if test_part is None:
        _, test_indices = stratified_holdout(labels, test_fraction, test_seed)
    if labels and max(labels) >= len(class_names):
        raise ValueError(f"{name}: label id {max(labels)} but only {len(class_names)} class names.")
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return DatasetPool(name, dataset, labels, list(class_names), sorted(test_indices))


def load_dataset(
    name: str,
    root: PathLike = "data",
    transform: Optional[Callable] = None,
    download: bool = False,
) -> DatasetPool:
    """Load ``eurosat``, ``dtd`` or ``flowers102`` from ``root`` (optionally downloading)."""
    from torchvision import datasets as tvd

    key = name.lower()
    root = str(root)
    class_names = get_class_names(key)

    if key == "eurosat":
        ds = tvd.EuroSAT(root, transform=transform, download=download)
        expected = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
        if list(ds.classes) != expected:
            raise RuntimeError(f"Unexpected EuroSAT class folders: {ds.classes}")
        return build_pool(key, [(ds, _labels_of(ds))], None, class_names)

    if key == "dtd":
        parts = [tvd.DTD(root, split=s, partition=1, transform=transform, download=download)
                 for s in ("train", "val", "test")]
        return build_pool(key, [(p, _labels_of(p)) for p in parts], 2, class_names)

    if key == "flowers102":
        parts = [tvd.Flowers102(root, split=s, transform=transform, download=download)
                 for s in ("train", "val", "test")]
        return build_pool(key, [(p, _labels_of(p)) for p in parts], 2, class_names)

    raise KeyError(f"Unknown dataset '{name}'. Choose from {DATASET_NAMES}.")


def _smoke(names: Sequence[str], root: str, download: bool, shots: int, seed: int) -> None:
    for n in names:
        pool = load_dataset(n, root=root, download=download)
        split = make_few_shot_splits(pool.labels, shots, seed, test_indices=pool.test_indices)
        img, y = pool[split.train[0]]
        print(f"{n}: pool={len(pool)} classes={pool.num_classes} test={len(pool.test_indices)} | "
              f"K={shots}: train={len(split.train)} val={len(split.val)} | "
              f"sample={getattr(img, 'size', None)} label={y} ({pool.class_names[y]})")


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Download / smoke-check few-shot datasets.")
    p.add_argument("--dataset", default="all", choices=("all",) + DATASET_NAMES)
    p.add_argument("--root", default="data")
    p.add_argument("--download", action="store_true", help="download missing datasets")
    p.add_argument("--shots", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    names = DATASET_NAMES if a.dataset == "all" else (a.dataset,)
    _smoke(names, a.root, a.download, a.shots, a.seed)


if __name__ == "__main__":
    main()
