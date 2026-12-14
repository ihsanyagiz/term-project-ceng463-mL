"""Validation-tuned L2 Linear Probe on cached post-projection features.

A multinomial logistic regression (``sklearn`` L-BFGS, L2 penalty) is trained on
L2-normalized ``post`` features. The inverse regularization strength ``C`` is chosen from
a log-scale grid **only** by accuracy on the provided validation split (ties broken by
lower validation log-loss, then by the smaller / more regularized ``C``). The test split
is never seen by :meth:`LinearProbeClassifier.fit`. Without a validation split a fixed
``C`` (``default_c``) is used.

The final model is the one trained on the training split with the selected ``C`` (no
refit on train+val, so the validation split stays a pure selection set).
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, Optional, Sequence, Union

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ArrayLike = Union[torch.Tensor, np.ndarray]

DEFAULT_C_GRID: tuple = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _to_numpy(x: ArrayLike, dtype=np.float64) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


class LinearProbeClassifier:
    """L2-regularized logistic-regression probe with validation-only ``C`` selection."""

    name = "linear_probe"

    def __init__(self, default_c: float = 1.0, max_iter: int = 5000, tol: float = 1e-4) -> None:
        self.default_c = float(default_c)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self.model: Optional[LogisticRegression] = None
        self.classes_: Optional[np.ndarray] = None
        self.num_classes: Optional[int] = None
        self.best_c: Optional[float] = None
        self.val_scores: Dict[float, float] = {}
        self.val_losses: Dict[float, float] = {}
        self.train_time_sec: float = 0.0
        self.trainable_params: int = 0
        self.n_convergence_warnings: int = 0

    # ------------------------------------------------------------------ training
    def _fit_one(self, x: np.ndarray, y: np.ndarray, c: float, seed: int) -> LogisticRegression:
        clf = LogisticRegression(
            C=float(c),
            l1_ratio=0.0,  # pure L2 (``penalty`` is deprecated in sklearn>=1.8)
            solver="lbfgs",
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            # Few-shot (e.g. 1-shot with >=20 classes) trips sklearn's heuristic that
            # "#classes > 50% of #samples" might be a regression target; it is spurious here.
            warnings.filterwarnings(
                "ignore", message="The number of unique classes is greater than 50%", category=UserWarning
            )
            clf.fit(x, y)
        n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        self.n_convergence_warnings += n_conv
        for w in caught:  # re-emit anything that is not a convergence warning
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        if n_conv:
            warnings.warn(
                f"LinearProbe: L-BFGS did not converge for C={c} (max_iter={self.max_iter})",
                ConvergenceWarning,
                stacklevel=3,
            )
        return clf

    def fit(
        self,
        post_train: ArrayLike,
        y_train: ArrayLike,
        post_val: Optional[ArrayLike] = None,
        y_val: Optional[ArrayLike] = None,
        c_grid: Optional[Sequence[float]] = None,
        seed: int = 42,
        num_classes: Optional[int] = None,
    ) -> "LinearProbeClassifier":
        """Fit the probe; select ``C`` on (``post_val``, ``y_val``) if given.

        ``num_classes`` (optional) fixes the width of :meth:`predict_logits`; classes absent
        from the training split then get ``-inf`` logits.
        """
        x_tr = _l2_normalize(_to_numpy(post_train))
        y_tr = _to_numpy(y_train, dtype=np.int64).reshape(-1)
        if x_tr.ndim != 2 or len(x_tr) != len(y_tr):
            raise ValueError(f"bad training shapes: X {x_tr.shape}, y {y_tr.shape}")
        classes = np.unique(y_tr)
        if len(classes) < 2:
            raise ValueError("LinearProbe needs at least 2 classes in the training split")

        has_val = post_val is not None and y_val is not None
        if has_val:
            x_va = _l2_normalize(_to_numpy(post_val))
            y_va = _to_numpy(y_val, dtype=np.int64).reshape(-1)
            if len(x_va) != len(y_va) or len(x_va) == 0:
                raise ValueError(f"bad validation shapes: X {x_va.shape}, y {y_va.shape}")
            grid = [float(c) for c in (c_grid if c_grid is not None else DEFAULT_C_GRID)]
            if not grid:
                raise ValueError("c_grid must not be empty")
        else:
            grid = [self.default_c]

        self.val_scores, self.val_losses = {}, {}
        self.n_convergence_warnings = 0
        t0 = time.perf_counter()
        best_key, best_model, best_c = None, None, None
        for c in grid:
            clf = self._fit_one(x_tr, y_tr, c, seed)
            if not has_val:
                best_model, best_c = clf, c
                break
            acc = float((clf.predict(x_va) == y_va).mean())
            loss = self._log_loss(clf, x_va, y_va)
            self.val_scores[c] = acc
            self.val_losses[c] = loss
            key = (acc, -loss, -c)  # max acc, then min loss, then smaller C
            if best_key is None or key > best_key:
                best_key, best_model, best_c = key, clf, c
        self.train_time_sec = time.perf_counter() - t0

        self.model = best_model
        self.best_c = float(best_c)
        self.classes_ = best_model.classes_.astype(np.int64)
        max_label = int(max(self.classes_.max(), y_va.max() if has_val else 0))
        self.num_classes = int(num_classes) if num_classes is not None else max_label + 1
        if self.num_classes <= self.classes_.max():
            raise ValueError(f"num_classes={self.num_classes} smaller than max label {self.classes_.max()}")
        self.trainable_params = int(best_model.coef_.size + best_model.intercept_.size)
        return self

    @staticmethod
    def _log_loss(clf: LogisticRegression, x: np.ndarray, y: np.ndarray) -> float:
        proba = clf.predict_proba(x)
        col = {int(c): i for i, c in enumerate(clf.classes_)}
        p = np.array([proba[i, col[int(t)]] if int(t) in col else 0.0 for i, t in enumerate(y)])
        return float(-np.log(np.clip(p, 1e-15, 1.0)).mean())

    # ------------------------------------------------------------------ inference
    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("LinearProbeClassifier is not fitted; call fit() first")

    def predict_logits(self, post_features: ArrayLike) -> torch.Tensor:
        """Return ``[N, num_classes]`` decision scores (unseen classes get ``-inf``)."""
        self._check_fitted()
        x = _l2_normalize(_to_numpy(post_features))
        scores = self.model.decision_function(x)
        if scores.ndim == 1:  # binary: sklearn returns the log-odds of classes_[1]
            scores = np.stack([np.zeros_like(scores), scores], axis=1)
        out = np.full((len(x), self.num_classes), -np.inf, dtype=np.float32)
        out[:, self.classes_] = scores
        return torch.from_numpy(out)

    def predict_proba(self, post_features: ArrayLike) -> torch.Tensor:
        """Return ``[N, num_classes]`` class probabilities."""
        self._check_fitted()
        x = _l2_normalize(_to_numpy(post_features))
        out = np.zeros((len(x), self.num_classes), dtype=np.float32)
        out[:, self.classes_] = self.model.predict_proba(x)
        return torch.from_numpy(out)

    def predict(self, post_features: ArrayLike) -> torch.Tensor:
        """Return ``[N]`` predicted class indices."""
        return self.predict_logits(post_features).argmax(dim=-1)

    def metadata(self) -> dict:
        return {
            "method": self.name,
            "best_c": self.best_c,
            "val_scores": dict(self.val_scores),
            "train_time_sec": self.train_time_sec,
            "trainable_params": self.trainable_params,
            "n_convergence_warnings": self.n_convergence_warnings,
        }
