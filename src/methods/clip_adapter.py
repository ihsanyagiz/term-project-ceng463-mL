"""CLIP-Adapter (Gao et al., IJCV 2024) on cached post-projection features.

A residual bottleneck adapter is trained on top of the (frozen) visual embedding::

    A_v(z) = ReLU(z W1) W2,          W1: [d, d // reduction], W2: [d // reduction, d]
    z'     = alpha * A_v(z) + (1 - alpha) * z
    logits = scale * (normalize(z') @ normalize(T).T) [+ bias]

``z`` is L2-normalised before entering the adapter so that CLIP and SigLIP caches (different
feature norms) share the same hyperparameters. Text prototypes ``T`` stay fixed, and the
logit convention matches :class:`ZeroShotClassifier` (``scale`` is a direct multiplier,
``bias`` is SigLIP's scalar ``logit_bias``). With ``alpha = 0`` the logits are exactly the
zero-shot logits.

Hyperparameters (``residual_ratio``, ``lr``) are selected **only** on a validation split via
:func:`select_best_clip_adapter`.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.methods.tip_adapter import _accuracy, _resolve_device, _to_labels
from src.methods.zero_shot import ArrayLike, _to_scalar, _to_tensor
from src.utils.seed import set_seed


class _BottleneckAdapter(nn.Module):
    def __init__(self, dim: int, reduction: int) -> None:
        super().__init__()
        hidden = max(1, dim // reduction)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(z)))


class CLIPAdapterClassifier:
    """Residual bottleneck visual adapter with frozen text prototypes."""

    name = "clip_adapter"

    def __init__(
        self,
        reduction: int = 4,
        residual_ratio: float = 0.2,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 32,
        weight_decay: float = 0.01,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if reduction < 1:
            raise ValueError(f"reduction must be >= 1, got {reduction}")
        if not 0.0 <= residual_ratio <= 1.0:
            raise ValueError(f"residual_ratio must be in [0, 1], got {residual_ratio}")
        self.reduction = int(reduction)
        self.residual_ratio = float(residual_ratio)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.device = _resolve_device(device)
        self.adapter: Optional[_BottleneckAdapter] = None
        self.trainable_params: int = 0
        self.train_time_sec: float = 0.0
        self.train_loss_history: list = []
        self.logit_scale: float = 100.0
        self.logit_bias: Optional[float] = None
        self._text: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ forward
    def _forward(self, z: torch.Tensor) -> torch.Tensor:
        z = F.normalize(z, dim=-1)
        z_adapted = self.residual_ratio * self.adapter(z) + (1.0 - self.residual_ratio) * z
        # Same head as ZeroShotClassifier.predict_logits, written inline to keep the autograd graph.
        logits = self.logit_scale * (F.normalize(z_adapted, dim=-1) @ self._text.T)
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits

    # ------------------------------------------------------------------ training
    def fit(
        self,
        post_train: ArrayLike,
        y_train: ArrayLike,
        text_prototypes: ArrayLike,
        logit_scale: float = 100.0,
        logit_bias: Optional[Union[float, ArrayLike]] = None,
    ) -> "CLIPAdapterClassifier":
        """Train the adapter with AdamW + cosine schedule and cross-entropy."""
        start = time.perf_counter()
        set_seed(self.seed)
        z = _to_tensor(post_train)
        y = _to_labels(y_train)
        t = _to_tensor(text_prototypes)
        if z.ndim != 2 or t.ndim != 2:
            raise ValueError(f"expected 2-D inputs, got {tuple(z.shape)} and {tuple(t.shape)}")
        if z.shape[1] != t.shape[1]:
            raise ValueError(f"feature dim mismatch: {z.shape[1]} vs {t.shape[1]}")
        if z.shape[0] != y.shape[0]:
            raise ValueError(f"got {z.shape[0]} features but {y.shape[0]} labels")
        self.logit_scale = float(_to_scalar(logit_scale))
        self.logit_bias = _to_scalar(logit_bias)
        self._text = F.normalize(t, dim=-1).to(self.device)
        z, y = z.to(self.device), y.to(self.device)
        n, d = z.shape

        self.adapter = _BottleneckAdapter(d, self.reduction).to(self.device)
        self.trainable_params = sum(p.numel() for p in self.adapter.parameters() if p.requires_grad)

        optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=self.lr, weight_decay=self.weight_decay)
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
                loss = F.cross_entropy(self._forward(z[idx]), y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_loss += float(loss.detach()) * idx.numel()
            self.train_loss_history.append(epoch_loss / n)
        self.adapter.eval()
        self.train_time_sec = time.perf_counter() - start
        return self

    # ------------------------------------------------------------------ inference
    def predict_logits(self, post_features: ArrayLike) -> torch.Tensor:
        """Return ``[N, C]`` logits (CPU)."""
        if self.adapter is None or self._text is None:
            raise RuntimeError("CLIPAdapterClassifier is not fitted; call fit() first")
        z = _to_tensor(post_features).to(self.device)
        with torch.no_grad():
            return self._forward(z).cpu()

    def predict(self, post_features: ArrayLike) -> torch.Tensor:
        """Return ``[N]`` argmax class indices."""
        return self.predict_logits(post_features).argmax(dim=-1)

    def metadata(self) -> dict:
        return {
            "method": self.name,
            "trainable_params": self.trainable_params,
            "train_time_sec": self.train_time_sec,
            "reduction": self.reduction,
            "residual_ratio": self.residual_ratio,
            "lr": self.lr,
            "epochs": self.epochs,
            "seed": self.seed,
        }


def select_best_clip_adapter(
    post_train: ArrayLike,
    y_train: ArrayLike,
    text_prototypes: ArrayLike,
    post_val: ArrayLike,
    y_val: ArrayLike,
    logit_scale: float = 100.0,
    logit_bias: Optional[Union[float, ArrayLike]] = None,
    residual_ratios: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    lrs: Sequence[float] = (1e-3, 1e-4),
    **adapter_kwargs,
) -> CLIPAdapterClassifier:
    """Grid-search ``residual_ratio`` x ``lr`` on the validation split only.

    Returns the fitted best classifier (first best wins on ties) with extra attributes
    ``best_residual_ratio``, ``best_lr``, ``val_accuracy`` and ``search_time_sec``
    (total grid time; ``train_time_sec`` stays the cost of the selected single fit).
    """
    if not residual_ratios or not lrs:
        raise ValueError("residual_ratios and lrs must be non-empty")
    start = time.perf_counter()
    y_val_t = _to_labels(y_val)
    best: Optional[CLIPAdapterClassifier] = None
    best_acc = -1.0
    for ratio, lr in itertools.product(residual_ratios, lrs):
        clf = CLIPAdapterClassifier(residual_ratio=ratio, lr=lr, **adapter_kwargs)
        clf.fit(post_train, y_train, text_prototypes, logit_scale, logit_bias)
        acc = _accuracy(clf.predict_logits(post_val), y_val_t)
        if acc > best_acc:
            best, best_acc = clf, acc
    best.best_residual_ratio = best.residual_ratio
    best.best_lr = best.lr
    best.val_accuracy = best_acc
    best.search_time_sec = time.perf_counter() - start
    return best
