"""Deterministic few-shot train / validation / test splits.

Protocol (CoOp-style, leakage-free):
  * A fixed **test** set is held out first (the official test split for DTD and
    Flowers102, a fixed stratified hold-out for EuroSAT). It never depends on the
    experiment seed or on the number of shots.
  * From the remaining pool, for every class ``K`` training images and
    ``val_per_class`` validation images are drawn without replacement.
  * ``train``, ``val`` and ``test`` are pairwise disjoint by construction and this
    is re-checked before a split is returned or loaded.

Because every class is shuffled once per seed and the first ``K`` items form the
training set, the training sets for one seed are nested (K=1 ⊂ K=4 ⊂ K=16).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.utils.io import load_json, save_json

PathLike = Union[str, Path]


@dataclass
class FewShotSplit:
    """Index lists into a labelled pool plus the parameters that produced them."""

    train: List[int]
    val: List[int]
    test: List[int]
    shots: int
    seed: int
    val_per_class: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FewShotSplit":
        split = cls(
            train=[int(i) for i in d["train"]],
            val=[int(i) for i in d["val"]],
            test=[int(i) for i in d["test"]],
            shots=int(d["shots"]),
            seed=int(d["seed"]),
            val_per_class=int(d["val_per_class"]),
            meta=dict(d.get("meta", {})),
        )
        assert_disjoint(split)
        return split


def assert_disjoint(split: FewShotSplit) -> None:
    """Raise ``ValueError`` if any index appears twice or in more than one subset."""
    tr, va, te = set(split.train), set(split.val), set(split.test)
    if len(tr) != len(split.train) or len(va) != len(split.val) or len(te) != len(split.test):
        raise ValueError("Duplicate indices inside a split subset.")
    if tr & va or tr & te or va & te:
        raise ValueError("Data leakage: train/val/test index sets overlap.")


def _as_label_array(labels: Iterable[int]) -> np.ndarray:
    arr = np.asarray(list(labels), dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("labels must be a 1-D sequence of class ids.")
    return arr


def stratified_holdout(
    labels: Sequence[int], test_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Split indices into (pool, test) keeping ``test_fraction`` of every class in test.

    Used for datasets without an official test split (EuroSAT). Call it with a
    seed that is fixed for the whole project, *not* with the experiment seed, so
    the test set is identical across seeds and shot counts.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1).")
    y = _as_label_array(labels)
    rng = np.random.default_rng(seed)
    pool: List[int] = []
    test: List[int] = []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_test = int(round(len(idx) * test_fraction))
        test.extend(idx[:n_test].tolist())
        pool.extend(idx[n_test:].tolist())
    return sorted(pool), sorted(test)


def make_few_shot_splits(
    labels: Sequence[int],
    shots: int,
    seed: int,
    val_per_class: Optional[int] = None,
    test_indices: Optional[Sequence[int]] = None,
) -> FewShotSplit:
    """Draw a deterministic ``shots``-per-class train set and a validation set.

    Args:
        labels: class id of every sample in the pool (index = position).
        shots: number of training images per class (``K``).
        seed: experiment seed; same seed -> identical split.
        val_per_class: validation images per class. Defaults to ``min(shots, 4)``
            (the CoOp few-shot validation protocol).
        test_indices: fixed held-out test indices. If given, train/val are drawn
            only from the remaining samples. If ``None``, every sample not used for
            train/val becomes test.

    Raises:
        ValueError: if a class has too few samples or the subsets would overlap.
    """
    if shots < 1:
        raise ValueError("shots must be >= 1.")
    if val_per_class is None:
        val_per_class = min(shots, 4)
    if val_per_class < 0:
        raise ValueError("val_per_class must be >= 0.")

    y = _as_label_array(labels)
    n = len(y)
    test_set = set()
    if test_indices is not None:
        test_set = {int(i) for i in test_indices}
        if any(i < 0 or i >= n for i in test_set):
            raise ValueError("test_indices out of range.")
    available = np.array([i for i in range(n) if i not in test_set], dtype=np.int64)

    rng = np.random.default_rng(seed)
    train: List[int] = []
    val: List[int] = []
    for c in np.unique(y):
        cls_idx = available[y[available] == c]
        need = shots + val_per_class
        if len(cls_idx) < need:
            raise ValueError(
                f"Class {int(c)} has {len(cls_idx)} available samples, needs {need} "
                f"({shots} train + {val_per_class} val)."
            )
        perm = rng.permutation(cls_idx)
        train.extend(perm[:shots].tolist())
        val.extend(perm[shots:need].tolist())

    if test_indices is None:
        used = set(train) | set(val)
        test = [i for i in range(n) if i not in used]
    else:
        test = sorted(test_set)

    split = FewShotSplit(
        train=sorted(int(i) for i in train),
        val=sorted(int(i) for i in val),
        test=[int(i) for i in test],
        shots=int(shots),
        seed=int(seed),
        val_per_class=int(val_per_class),
    )
    assert_disjoint(split)
    return split


def split_path(root: PathLike, dataset: str, shots: int, seed: int) -> Path:
    """Canonical JSON location, e.g. ``<root>/eurosat/shots16_seed42.json``."""
    return Path(root) / dataset / f"shots{shots}_seed{seed}.json"


def save_splits(split: FewShotSplit, path: PathLike, **meta: Any) -> Path:
    """Write the split (and optional metadata, e.g. dataset name) as JSON."""
    assert_disjoint(split)
    if meta:
        split.meta.update(meta)
    return save_json(split.to_dict(), path)


def load_splits(path: PathLike) -> FewShotSplit:
    """Load a split saved with :func:`save_splits` (re-validates disjointness)."""
    return FewShotSplit.from_dict(load_json(path))
