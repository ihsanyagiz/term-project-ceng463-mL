"""ProLIP: few-shot adaptation by fine-tuning only the visual embedding projector.

Reference: *CLIP's Visual Embedding Projector is a Few-shot Cornucopia* (ProLIP,
arXiv:2410.05270). Only the last linear map of the image tower is trained, on cached
features, while the text prototypes ``T`` stay frozen:

    z      = project_pre(h, W, b, r)          # see src/models/vlm_wrapper.py
    logits = scale * normalize(z) @ T.T [+ bias]
    L      = L_cls(logits, y) + lam * ||W - W0||_F^2 [+ lam * ||b - b0||_2^2]

Two projector layouts are supported (``VLMWrapper.get_projector_state``):

* CLIP  (``linear_proj``):  ``z = h @ W``             -> pass ``b0=None, residual=None``
* SigLIP (``map_mlp_fc2``): ``z = r + h @ W + b``     -> pass ``b0`` and ``residual_*``

``logit_scale`` is the *multiplier* applied to cosine similarities, i.e.
``exp(state["logit_scale"])`` for a projector state from ``VLMWrapper``; ``logit_bias``
(SigLIP) is added as-is. ``lam=0.0`` disables the proximity penalty (ablation).
"""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.models.vlm_wrapper import VLMWrapper
from src.utils.seed import set_seed

OPTIMIZERS = ("adamw", "sgd")
LOSS_TYPES = ("ce", "sigmoid")


@dataclass
class ProLIPConfig:
    lam: float = 1.0  # proximity penalty weight; 0.0 = no penalty (ablation)
    lr: float = 1e-4
    epochs: int = 300
    weight_decay: float = 0.0  # pulls W towards 0, not W0; keep 0 unless ablating
    optimizer: str = "adamw"  # "adamw" | "sgd"
    momentum: float = 0.9  # SGD only
    loss_type: str = "ce"  # "ce" (softmax) | "sigmoid" (SigLIP-style one-vs-all BCE)
    batch_size: Optional[int] = None  # None = full batch
    cosine_schedule: bool = True
    seed: int = 42
    device: Optional[str] = None  # None = cuda if available else cpu

    def __post_init__(self):
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"loss_type must be one of {LOSS_TYPES}, got {self.loss_type!r}")
        if self.lam < 0:
            raise ValueError("lam must be >= 0")
        if self.epochs < 0:
            raise ValueError("epochs must be >= 0")


def _as_scalar_tensor(x, device) -> Optional[torch.Tensor]:
    if x is None:
        return None
    return torch.as_tensor(x, dtype=torch.float32, device=device).reshape(())


class ProLIPAdapter:
    """Trains the visual projector ``W`` (and ``b`` for SigLIP) on cached features."""

    def __init__(self, config: Optional[ProLIPConfig] = None):
        self.config = config or ProLIPConfig()
        dev = self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        self.W: Optional[torch.Tensor] = None
        self.b: Optional[torch.Tensor] = None
        self.W0: Optional[torch.Tensor] = None
        self.b0: Optional[torch.Tensor] = None
        self.T: Optional[torch.Tensor] = None
        self.logit_scale: Optional[torch.Tensor] = None
        self.logit_bias: Optional[torch.Tensor] = None
        self.train_time_sec: float = 0.0
        self.trainable_params: int = 0
        self.history: Dict[str, List[float]] = {"loss": [], "penalty": []}
        self.val_acc: Optional[float] = None

    # ----------------------------------------------------------------- helpers
    def _logits(self, pre, W, b, residual) -> torch.Tensor:
        z = VLMWrapper.project_pre(pre, W, b, residual)
        z = F.normalize(z, dim=-1)
        logits = self.logit_scale * (z @ self.T.t())
        if self.logit_bias is not None:
            logits = logits + self.logit_bias
        return logits

    def _cls_loss(self, logits, y) -> torch.Tensor:
        if self.config.loss_type == "ce":
            return F.cross_entropy(logits, y)
        targets = F.one_hot(y, num_classes=logits.shape[1]).float()
        # SigLIP loss averaged per example: sum over classes, mean over batch.
        return F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / logits.shape[0]

    def _penalty(self) -> torch.Tensor:
        pen = (self.W - self.W0).pow(2).sum()
        if self.b is not None:
            pen = pen + (self.b - self.b0).pow(2).sum()
        return pen

    def _to(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return None if x is None else x.detach().to(self.device, torch.float32)

    # --------------------------------------------------------------------- fit
    def fit(
        self,
        pre_train: torch.Tensor,
        y_train: torch.Tensor,
        text_prototypes: torch.Tensor,
        W0: torch.Tensor,
        b0: Optional[torch.Tensor] = None,
        residual_train: Optional[torch.Tensor] = None,
        logit_scale: float | torch.Tensor = 100.0,
        logit_bias: Optional[float | torch.Tensor] = None,
        pre_val: Optional[torch.Tensor] = None,
        y_val: Optional[torch.Tensor] = None,
        residual_val: Optional[torch.Tensor] = None,
    ) -> "ProLIPAdapter":
        cfg = self.config
        set_seed(cfg.seed)
        if (residual_train is None) != (b0 is None):
            raise ValueError("SigLIP mode needs both b0 and residual_train; CLIP mode needs neither.")
        if pre_train.shape[1] != W0.shape[0]:
            raise ValueError(f"pre dim {pre_train.shape[1]} != W0 rows {W0.shape[0]}")
        if text_prototypes.shape[1] != W0.shape[1]:
            raise ValueError(f"text dim {text_prototypes.shape[1]} != W0 cols {W0.shape[1]}")

        h = self._to(pre_train)
        y = y_train.detach().to(self.device, torch.long)
        r = self._to(residual_train)
        # Frozen copies: never alias the caller's tensors.
        self.W0 = W0.detach().to(self.device, torch.float32).clone()
        self.b0 = None if b0 is None else b0.detach().to(self.device, torch.float32).clone()
        self.T = text_prototypes.detach().to(self.device, torch.float32).clone()
        self.logit_scale = _as_scalar_tensor(logit_scale, self.device)
        self.logit_bias = _as_scalar_tensor(logit_bias, self.device)

        self.W = self.W0.clone().requires_grad_(True)
        self.b = None if self.b0 is None else self.b0.clone().requires_grad_(True)
        params = [self.W] + ([self.b] if self.b is not None else [])
        self.trainable_params = sum(p.numel() for p in params)

        if cfg.optimizer == "adamw":
            opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        else:
            opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)

        n = h.shape[0]
        bs = n if cfg.batch_size is None else min(cfg.batch_size, n)
        steps_per_epoch = (n + bs - 1) // bs
        total_steps = max(1, cfg.epochs * steps_per_epoch)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps) if cfg.cosine_schedule else None
        )
        gen = torch.Generator().manual_seed(cfg.seed)

        self.history = {"loss": [], "penalty": []}
        start = time.perf_counter()
        for _ in range(cfg.epochs):
            order = torch.randperm(n, generator=gen).to(self.device) if bs < n else None
            epoch_loss = 0.0
            for s in range(steps_per_epoch):
                idx = None if order is None else order[s * bs : (s + 1) * bs]
                hb = h if idx is None else h[idx]
                yb = y if idx is None else y[idx]
                rb = r if (r is None or idx is None) else r[idx]
                logits = self._logits(hb, self.W, self.b, rb)
                loss = self._cls_loss(logits, yb)
                if cfg.lam > 0:
                    loss = loss + cfg.lam * self._penalty()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
                epoch_loss += loss.item() * hb.shape[0]
            self.history["loss"].append(epoch_loss / n)
            with torch.no_grad():
                self.history["penalty"].append(self._penalty().item())
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.train_time_sec = time.perf_counter() - start

        self.W = self.W.detach()
        self.b = None if self.b is None else self.b.detach()
        self.val_acc = None
        if pre_val is not None and y_val is not None:
            self.val_acc = self.score(pre_val, y_val, residual_val)
        return self

    # ----------------------------------------------------------------- predict
    def _check_fitted(self):
        if self.W is None:
            raise RuntimeError("ProLIPAdapter must be fit before predicting.")

    @torch.no_grad()
    def predict_logits(self, pre: torch.Tensor, residual: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._check_fitted()
        if (residual is None) != (self.b is None):
            raise ValueError("residual must be given iff the adapter was fit in SigLIP mode.")
        return self._logits(self._to(pre), self.W, self.b, self._to(residual)).cpu()

    def predict(self, pre: torch.Tensor, residual: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.predict_logits(pre, residual).argmax(dim=1)

    def score(self, pre: torch.Tensor, y: torch.Tensor, residual: Optional[torch.Tensor] = None) -> float:
        """Top-1 accuracy in [0, 1]."""
        return (self.predict(pre, residual) == y.cpu()).float().mean().item()

    def weight_shift(self) -> float:
        """``||W - W0||_F`` of the fitted projector."""
        self._check_fitted()
        return (self.W - self.W0).norm().item()


def select_best_prolip(
    pre_train: torch.Tensor,
    y_train: torch.Tensor,
    pre_val: torch.Tensor,
    y_val: torch.Tensor,
    text_prototypes: torch.Tensor,
    W0: torch.Tensor,
    b0: Optional[torch.Tensor] = None,
    residual_train: Optional[torch.Tensor] = None,
    residual_val: Optional[torch.Tensor] = None,
    logit_scale: float | torch.Tensor = 100.0,
    logit_bias: Optional[float | torch.Tensor] = None,
    lam_grid: Sequence[float] = (0.0, 0.1, 1.0, 10.0),
    lr_grid: Sequence[float] = (1e-5, 1e-4, 1e-3),
    base_config: Optional[ProLIPConfig] = None,
) -> Tuple[ProLIPAdapter, ProLIPConfig, List[Dict[str, float]]]:
    """Grid search over ``lam_grid x lr_grid`` using validation accuracy only.

    The test split is never an argument here, so it cannot leak into selection. Ties
    are broken by grid order (first best wins). Returns the best fitted adapter, its
    config and one record per grid point.
    """
    if pre_val is None or y_val is None or len(y_val) == 0:
        raise ValueError("A non-empty validation split is required for model selection.")
    base = base_config or ProLIPConfig()
    best: Optional[ProLIPAdapter] = None
    best_cfg: Optional[ProLIPConfig] = None
    records: List[Dict[str, float]] = []
    for lam, lr in itertools.product(lam_grid, lr_grid):
        cfg = replace(copy.deepcopy(base), lam=float(lam), lr=float(lr))
        adapter = ProLIPAdapter(cfg).fit(
            pre_train,
            y_train,
            text_prototypes,
            W0,
            b0=b0,
            residual_train=residual_train,
            logit_scale=logit_scale,
            logit_bias=logit_bias,
            pre_val=pre_val,
            y_val=y_val,
            residual_val=residual_val,
        )
        records.append(
            {
                "lam": cfg.lam,
                "lr": cfg.lr,
                "val_acc": adapter.val_acc,
                "train_time_sec": adapter.train_time_sec,
                "weight_shift": adapter.weight_shift(),
            }
        )
        if best is None or adapter.val_acc > best.val_acc:
            best, best_cfg = adapter, cfg
    return best, best_cfg, records
