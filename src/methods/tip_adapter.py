"""Tip-Adapter and Tip-Adapter-F (Zhang et al., ECCV 2022) on cached post-projection features.

A key-value cache is built from the few-shot training set::

    keys   F = normalize(post_train)          [N, d]
    values L = one_hot(y_train)               [N, C]

and combined with the zero-shot head (same convention as :class:`ZeroShotClassifier`)::

    logits = scale * cos(z, T) [+ bias] + alpha * exp(-beta * (1 - z F^T)) L

* **Tip-Adapter** is training-free (``trainable_params = 0``).
* **Tip-Adapter-F** turns ``F`` into an ``nn.Linear(d, N, bias=False)`` initialised from the
  cache keys and fine-tunes it with cross-entropy (``trainable_params = N * d``).

``(alpha, beta)`` are selected **only** on a validation split; no test data is ever accepted.
The scalar ``logit_bias`` (SigLIP) is added to the zero-shot term only, so it never changes
the ranking.
"""

from __future__ import annotations

import math
import time
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.methods.zero_shot import ArrayLike, ZeroShotClassifier, _to_scalar, _to_tensor
from src.utils.seed import set_seed

DEFAULT_ALPHA_GRID: Tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
DEFAULT_BETA_GRID: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.5, 7.0, 10.0)


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _to_labels(y: ArrayLike) -> torch.Tensor:
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y)
    return y.detach().long().reshape(-1)


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(dim=-1) == y.to(logits.device)).float().mean())


class _TipAdapterBase:
    """Shared cache/head state and (alpha, beta) validation search."""

    name = "tip_adapter_base"

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 5.5,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.best_alpha: float = float(alpha)
        self.best_beta: float = float(beta)
        self.trainable_params: int = 0
        self.train_time_sec: float = 0.0
        self.val_accuracy: Optional[float] = None
        self.num_classes: Optional[int] = None
        self.logit_scale: float = 100.0
        self.logit_bias: Optional[float] = None
        self._text: Optional[torch.Tensor] = None
        self._values: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ setup
    def _setup(
        self,
        post_train: ArrayLike,
        y_train: ArrayLike,
        text_prototypes: ArrayLike,
        logit_scale: float,
        logit_bias: Optional[Union[float, ArrayLike]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = _to_tensor(post_train)
        y = _to_labels(y_train)
        t = _to_tensor(text_prototypes)
        if z.ndim != 2 or t.ndim != 2:
            raise ValueError(f"expected 2-D inputs, got {tuple(z.shape)} and {tuple(t.shape)}")
        if z.shape[1] != t.shape[1]:
            raise ValueError(f"feature dim mismatch: {z.shape[1]} vs {t.shape[1]}")
        if z.shape[0] != y.shape[0]:
            raise ValueError(f"got {z.shape[0]} features but {y.shape[0]} labels")
        self.num_classes = t.shape[0]
        self.logit_scale = float(_to_scalar(logit_scale))
        self.logit_bias = _to_scalar(logit_bias)
        self._text = t.to(self.device)
        self._values = F.one_hot(y, num_classes=self.num_classes).float().to(self.device)
        keys = F.normalize(z, dim=-1).to(self.device)
        return keys, y.to(self.device)

    # ------------------------------------------------------------------ logits
    def _zs_logits(self, z: torch.Tensor) -> torch.Tensor:
        return ZeroShotClassifier().predict_logits(z, self._text, self.logit_scale, self.logit_bias).to(
            self.device
        )

    def _affinity(self, z_norm: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _combine(
        self, zs_logits: torch.Tensor, affinity: torch.Tensor, alpha: float, beta: float
    ) -> torch.Tensor:
        cache_logits = torch.exp(-beta * (1.0 - affinity)) @ self._values
        return zs_logits + alpha * cache_logits

    def _check_fitted(self) -> None:
        if self._text is None or self._values is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit() first")

    def predict_logits(
        self,
        post_features: ArrayLike,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> torch.Tensor:
        """Return ``[N, C]`` logits (CPU) using the selected ``(alpha, beta)`` unless overridden."""
        self._check_fitted()
        alpha = self.best_alpha if alpha is None else float(alpha)
        beta = self.best_beta if beta is None else float(beta)
        z = _to_tensor(post_features).to(self.device)
        with torch.no_grad():
            zs = self._zs_logits(z)
            affinity = self._affinity(F.normalize(z, dim=-1))
            return self._combine(zs, affinity, alpha, beta).cpu()

    def predict(self, post_features: ArrayLike) -> torch.Tensor:
        """Return ``[N]`` argmax class indices."""
        return self.predict_logits(post_features).argmax(dim=-1)

    # ------------------------------------------------------------------ selection
    def _search_alpha_beta(
        self,
        post_val: ArrayLike,
        y_val: ArrayLike,
        alpha_grid: Sequence[float],
        beta_grid: Sequence[float],
    ) -> None:
        """Pick ``(alpha, beta)`` maximising validation accuracy (first best wins on ties)."""
        z = _to_tensor(post_val).to(self.device)
        y = _to_labels(y_val).to(self.device)
        if z.shape[0] != y.shape[0]:
            raise ValueError(f"got {z.shape[0]} val features but {y.shape[0]} labels")
        best: Tuple[float, float, float] = (-1.0, self.best_alpha, self.best_beta)
        with torch.no_grad():
            zs = self._zs_logits(z)
            affinity = self._affinity(F.normalize(z, dim=-1))
            for beta in beta_grid:
                for alpha in alpha_grid:
                    acc = _accuracy(self._combine(zs, affinity, float(alpha), float(beta)), y)
                    if acc > best[0]:
                        best = (acc, float(alpha), float(beta))
        self.val_accuracy, self.best_alpha, self.best_beta = best

    def metadata(self) -> dict:
        return {
            "method": self.name,
            "trainable_params": self.trainable_params,
            "train_time_sec": self.train_time_sec,
            "best_alpha": self.best_alpha,
            "best_beta": self.best_beta,
            "val_accuracy": self.val_accuracy,
        }


class TipAdapterClassifier(_TipAdapterBase):
    """Training-free Tip-Adapter: fixed cache keys, ``(alpha, beta)`` tuned on validation only."""

    name = "tip_adapter"

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 5.5,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__(alpha=alpha, beta=beta, device=device)
        self._keys: Optional[torch.Tensor] = None

    def _affinity(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm @ self._keys.T

    def fit(
        self,
        post_train: ArrayLike,
        y_train: ArrayLike,
        text_prototypes: ArrayLike,
        logit_scale: float = 100.0,
        logit_bias: Optional[Union[float, ArrayLike]] = None,
        post_val: Optional[ArrayLike] = None,
        y_val: Optional[ArrayLike] = None,
        alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
        beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
    ) -> "TipAdapterClassifier":
        """Build the cache; if a validation split is given, select ``(alpha, beta)`` on it."""
        if (post_val is None) != (y_val is None):
            raise ValueError("post_val and y_val must be given together")
        start = time.perf_counter()
        self._keys, _ = self._setup(post_train, y_train, text_prototypes, logit_scale, logit_bias)
        if post_val is not None:
            self._search_alpha_beta(post_val, y_val, alpha_grid, beta_grid)
        self.trainable_params = 0
        self.train_time_sec = time.perf_counter() - start
        return self


class TipAdapterFClassifier(_TipAdapterBase):
    """Tip-Adapter-F: cache keys fine-tuned as ``nn.Linear(d, N, bias=False)`` with cross-entropy.

    Training uses the initial ``(alpha, beta)``; afterwards they may be re-selected on the
    validation split (never on test data).
    """

    name = "tip_adapter_f"

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 5.5,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_size: int = 256,
        weight_decay: float = 0.01,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__(alpha=alpha, beta=beta, device=device)
        self.init_alpha = float(alpha)
        self.init_beta = float(beta)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.adapter: Optional[nn.Linear] = None
        self.train_loss_history: list = []

    def _affinity(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.adapter(z_norm)

    def fit(
        self,
        post_train: ArrayLike,
        y_train: ArrayLike,
        text_prototypes: ArrayLike,
        logit_scale: float = 100.0,
        logit_bias: Optional[Union[float, ArrayLike]] = None,
        post_val: Optional[ArrayLike] = None,
        y_val: Optional[ArrayLike] = None,
        alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
        beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
    ) -> "TipAdapterFClassifier":
        """Fine-tune the cache keys, then (optionally) select ``(alpha, beta)`` on validation."""
        if (post_val is None) != (y_val is None):
            raise ValueError("post_val and y_val must be given together")
        start = time.perf_counter()
        set_seed(self.seed)
        keys, y = self._setup(post_train, y_train, text_prototypes, logit_scale, logit_bias)
        n, d = keys.shape
        self.best_alpha, self.best_beta = self.init_alpha, self.init_beta
        self.val_accuracy = None

        self.adapter = nn.Linear(d, n, bias=False).to(self.device)
        with torch.no_grad():
            self.adapter.weight.copy_(keys)
        self.trainable_params = sum(p.numel() for p in self.adapter.parameters() if p.requires_grad)

        z_train = F.normalize(_to_tensor(post_train).to(self.device), dim=-1)
        with torch.no_grad():
            zs_train = self._zs_logits(z_train)

        optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=self.lr, eps=1e-4, weight_decay=self.weight_decay)
        steps_per_epoch = max(1, math.ceil(n / self.batch_size))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs * steps_per_epoch))
        generator = torch.Generator().manual_seed(self.seed)

        self.train_loss_history = []
        self.adapter.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=generator).to(self.device)
            epoch_loss = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                logits = self._combine(zs_train[idx], self._affinity(z_train[idx]), self.init_alpha, self.init_beta)
                loss = F.cross_entropy(logits, y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_loss += float(loss.detach()) * idx.numel()
            self.train_loss_history.append(epoch_loss / n)
        self.adapter.eval()

        if post_val is not None:
            self._search_alpha_beta(post_val, y_val, alpha_grid, beta_grid)
        self.train_time_sec = time.perf_counter() - start
        return self

    def metadata(self) -> dict:
        meta = super().metadata()
        meta.update({"epochs": self.epochs, "lr": self.lr, "batch_size": self.batch_size, "seed": self.seed})
        return meta
