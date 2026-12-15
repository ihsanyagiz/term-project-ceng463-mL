"""Zero-shot classification from cached post-projection features and text prototypes.

Logits follow the native CLIP / SigLIP heads::

    logits = scale * (normalize(z) @ normalize(T).T) [+ bias]

* CLIP:   ``scale = exp(logit_scale_raw)`` (~100), ``bias = None``.
* SigLIP: ``scale = exp(logit_scale_raw)`` (~110), ``bias = logit_bias`` (~-16).

The feature cache (``scripts/extract_features.py``) stores ``logit_scale`` *raw* (before
``exp``); use :meth:`ZeroShotClassifier.head_from_projector` to obtain the actual scale/bias.
The bias is a single scalar, so it never changes the argmax (ranking), but it is kept so
that the logits match the model's own sigmoid head.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[torch.Tensor, np.ndarray]


def _to_tensor(x: ArrayLike) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    return x.detach().float()


def _to_scalar(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (torch.Tensor, np.ndarray)):
        flat = x.reshape(-1)
        if len(flat) == 0:
            return None
        return float(flat[0])
    return float(x)


class ZeroShotClassifier:
    """Training-free cosine-similarity classifier over class text prototypes."""

    name = "zero_shot"

    def __init__(self) -> None:
        self.trainable_params: int = 0
        self.train_time_sec: float = 0.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def head_from_projector(projector: Mapping[str, Any]) -> dict:
        """Convert a cached ``projector`` dict into ``{"logit_scale", "logit_bias"}`` kwargs.

        ``projector["logit_scale"]`` is stored raw (log-space) and is exponentiated here.
        """
        raw = _to_scalar(projector.get("logit_scale"))
        scale = float(np.exp(raw)) if raw is not None else 100.0
        return {"logit_scale": scale, "logit_bias": _to_scalar(projector.get("logit_bias"))}

    # ------------------------------------------------------------------ inference
    def predict_logits(
        self,
        post_features: ArrayLike,
        text_prototypes: ArrayLike,
        logit_scale: float = 100.0,
        logit_bias: Optional[Union[float, ArrayLike]] = None,
    ) -> torch.Tensor:
        """Return ``[N, C]`` logits ``scale * cos(z, T) (+ bias)``."""
        z = _to_tensor(post_features)
        t = _to_tensor(text_prototypes)
        if z.ndim != 2 or t.ndim != 2:
            raise ValueError(f"expected 2-D inputs, got {tuple(z.shape)} and {tuple(t.shape)}")
        if z.shape[1] != t.shape[1]:
            raise ValueError(f"feature dim mismatch: {z.shape[1]} vs {t.shape[1]}")
        z = F.normalize(z, dim=-1)
        t = F.normalize(t, dim=-1)
        logits = float(_to_scalar(logit_scale)) * (z @ t.T)
        if logit_bias is not None:
            bias = _to_tensor(logit_bias)
            logits = logits + (bias.reshape(()) if bias.numel() == 1 else bias)
        return logits

    def predict(
        self,
        post_features: ArrayLike,
        text_prototypes: ArrayLike,
        logit_scale: float = 100.0,
        logit_bias: Optional[Union[float, ArrayLike]] = None,
    ) -> torch.Tensor:
        """Return ``[N]`` argmax class indices."""
        return self.predict_logits(post_features, text_prototypes, logit_scale, logit_bias).argmax(dim=-1)

    def metadata(self) -> dict:
        return {
            "method": self.name,
            "trainable_params": self.trainable_params,
            "train_time_sec": self.train_time_sec,
        }
