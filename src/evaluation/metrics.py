"""Classification metrics, confusion analysis and inference latency measurement.

Conventions
-----------
* All scalar metrics (``top1_acc``, ``macro_f1``, ``macro_precision``,
  ``macro_recall``) are returned as floats in the closed interval ``[0, 1]``.
  Conversion to percentages is done at reporting time
  (see :func:`src.evaluation.stats.aggregate_seed_runs` with ``scale=100.0``).
* Every precision/recall/F1 computation uses ``zero_division=0`` so that
  classes that are never predicted (or never present) yield 0 instead of a
  warning / NaN.
* When ``num_classes`` is given, macro averages are taken over *all*
  ``num_classes`` labels (``labels=range(num_classes)``), including classes
  absent from ``y_true``; otherwise the label set is the union of the labels
  observed in ``y_true`` and ``y_pred``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

__all__ = [
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "top_confused_pairs",
    "measure_inference_latency",
]


def _to_1d_int(a: Any, name: str) -> np.ndarray:
    """Convert a list / numpy array / torch tensor of labels to a 1-D int64 array."""
    if hasattr(a, "detach"):  # torch.Tensor without importing torch
        a = a.detach().cpu().numpy()
    arr = np.asarray(a)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(np.mod(arr, 1), 0)):
            raise ValueError(f"{name} must contain integer class indices.")
    return arr.astype(np.int64, copy=False)


def _check_pair(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    yt = _to_1d_int(y_true, "y_true")
    yp = _to_1d_int(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    return yt, yp


def _resolve_labels(yt: np.ndarray, yp: np.ndarray, num_classes: int | None) -> np.ndarray:
    if num_classes is not None:
        if num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if yt.size and (yt.min() < 0 or yt.max() >= num_classes):
            raise ValueError("y_true contains labels outside [0, num_classes).")
        if yp.size and (yp.min() < 0 or yp.max() >= num_classes):
            raise ValueError("y_pred contains labels outside [0, num_classes).")
        return np.arange(num_classes)
    return np.unique(np.concatenate([yt, yp]))


def compute_classification_metrics(
    y_true: Any, y_pred: Any, num_classes: int | None = None
) -> dict:
    """Compute Top-1 accuracy and macro-averaged precision / recall / F1.

    Args:
        y_true: Ground-truth class indices, shape ``(N,)``.
        y_pred: Predicted class indices, shape ``(N,)``.
        num_classes: Total number of classes. If given, macro averages and
            ``per_class_*`` lists cover labels ``0 .. num_classes-1``.

    Returns:
        dict with keys ``top1_acc``, ``macro_f1``, ``macro_precision``,
        ``macro_recall`` (floats in ``[0, 1]``), ``per_class_f1``,
        ``per_class_precision``, ``per_class_recall`` (lists of floats),
        ``support`` (list of ints), ``labels`` (list of ints) and
        ``n_samples`` (int). An empty input yields all-zero metrics.
    """
    yt, yp = _check_pair(y_true, y_pred)
    labels = _resolve_labels(yt, yp, num_classes)
    n = int(yt.size)

    if n == 0:
        k = len(labels)
        zeros = [0.0] * k
        return {
            "top1_acc": 0.0,
            "macro_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "per_class_f1": list(zeros),
            "per_class_precision": list(zeros),
            "per_class_recall": list(zeros),
            "support": [0] * k,
            "labels": [int(c) for c in labels],
            "n_samples": 0,
        }

    p, r, f1, support = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    return {
        "top1_acc": float(np.mean(yt == yp)),
        "macro_f1": float(np.mean(f1)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "per_class_f1": [float(v) for v in f1],
        "per_class_precision": [float(v) for v in p],
        "per_class_recall": [float(v) for v in r],
        "support": [int(v) for v in support],
        "labels": [int(c) for c in labels],
        "n_samples": n,
    }


def compute_confusion_matrix(y_true: Any, y_pred: Any, num_classes: int | None = None) -> np.ndarray:
    """Return the un-normalised integer confusion matrix.

    Rows index the true class and columns the predicted class
    (``cm[i, j]`` = number of samples of class ``i`` predicted as ``j``).
    If ``num_classes`` is ``None`` it is inferred as ``max(label) + 1`` so that
    row/column ``c`` always corresponds to class index ``c``.
    """
    yt, yp = _check_pair(y_true, y_pred)
    if num_classes is None:
        num_classes = int(max(yt.max(initial=-1), yp.max(initial=-1)) + 1)
        if num_classes == 0:
            return np.zeros((0, 0), dtype=np.int64)
    labels = _resolve_labels(yt, yp, num_classes)
    if yt.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    return confusion_matrix(yt, yp, labels=labels).astype(np.int64)


def top_confused_pairs(
    cm: np.ndarray, class_names: Sequence[str] | None = None, top_k: int = 10
) -> list[dict]:
    """Return the most frequent off-diagonal (misclassification) entries.

    Args:
        cm: Square confusion matrix (rows = true, columns = predicted).
        class_names: Optional names, ``len(class_names) == cm.shape[0]``.
        top_k: Maximum number of pairs to return.

    Returns:
        List of dicts sorted by ``count`` (descending; ties broken by ``rate``
        descending, then by ``(true_idx, pred_idx)``) with keys ``true_idx``,
        ``pred_idx``, ``true_class``, ``pred_class``, ``count`` and ``rate``,
        where ``rate = count / row_total(true_idx)`` (fraction of the true
        class misrouted to ``pred_idx``; 0.0 for an empty row). Only pairs with
        ``count > 0`` are returned; the diagonal is always excluded.
    """
    cm = np.asarray(cm)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"cm must be a square 2-D matrix, got shape {cm.shape}.")
    c = cm.shape[0]
    if class_names is not None and len(class_names) != c:
        raise ValueError("len(class_names) must equal cm.shape[0].")
    if top_k <= 0 or c == 0:
        return []

    row_tot = cm.sum(axis=1)
    pairs: list[dict] = []
    for i in range(c):
        for j in range(c):
            if i == j or cm[i, j] <= 0:
                continue
            count = int(cm[i, j])
            rate = float(count / row_tot[i]) if row_tot[i] > 0 else 0.0
            pairs.append(
                {
                    "true_idx": i,
                    "pred_idx": j,
                    "true_class": class_names[i] if class_names is not None else i,
                    "pred_class": class_names[j] if class_names is not None else j,
                    "count": count,
                    "rate": rate,
                }
            )
    pairs.sort(key=lambda d: (-d["count"], -d["rate"], d["true_idx"], d["pred_idx"]))
    return pairs[:top_k]


def measure_inference_latency(
    fn: Callable[[], Any], n_samples: int, warmup: int = 2, repeats: int = 5
) -> dict:
    """Time a zero-argument inference callable that processes ``n_samples`` samples.

    ``fn`` is called ``warmup`` times (untimed) and then ``repeats`` times
    (timed with :func:`time.perf_counter`). If ``fn`` returns a CUDA tensor,
    the device is synchronised before stopping the clock so that asynchronous
    kernels are included.

    Returns:
        dict with ``total_ms`` (mean wall time per call), ``std_ms``,
        ``min_ms``, ``ms_per_sample`` (``total_ms / n_samples``),
        ``n_samples``, ``repeats`` and ``warmup``.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")

    def _sync(out: Any) -> None:
        if getattr(out, "is_cuda", False):
            import torch

            torch.cuda.synchronize(out.device)

    for _ in range(warmup):
        _sync(fn())

    times_ms = np.empty(repeats, dtype=np.float64)
    for k in range(repeats):
        t0 = time.perf_counter()
        _sync(fn())
        times_ms[k] = (time.perf_counter() - t0) * 1000.0

    total = float(times_ms.mean())
    return {
        "total_ms": total,
        "std_ms": float(times_ms.std(ddof=1)) if repeats > 1 else 0.0,
        "min_ms": float(times_ms.min()),
        "ms_per_sample": total / n_samples,
        "n_samples": int(n_samples),
        "repeats": int(repeats),
        "warmup": int(warmup),
    }
