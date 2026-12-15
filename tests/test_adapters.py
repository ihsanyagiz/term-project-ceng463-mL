"""Unit tests for Tip-Adapter, Tip-Adapter-F and CLIP-Adapter on synthetic cached features."""

import inspect
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.methods.clip_adapter import CLIPAdapterClassifier, select_best_clip_adapter
from src.methods.tip_adapter import TipAdapterClassifier, TipAdapterFClassifier
from src.methods.zero_shot import ZeroShotClassifier

NUM_CLASSES = 5
DIM = 16
SHOTS = 8
VAL_PER_CLASS = 20
SIGLIP_SCALE = 110.0
SIGLIP_BIAS = -16.0


def _accuracy(logits, y):
    return float((logits.argmax(dim=-1) == y).float().mean())


@pytest.fixture(scope="module")
def data():
    """Separable class clusters whose text prototypes for classes 0 and 1 are swapped.

    Zero-shot is therefore wrong on two classes, leaving clear room for few-shot adaptation.
    """
    g = torch.Generator().manual_seed(0)
    centers = F.normalize(torch.randn(NUM_CLASSES, DIM, generator=g), dim=-1)

    def sample(per_class):
        y = torch.arange(NUM_CLASSES).repeat_interleave(per_class)
        z = 3.0 * (centers[y] + 0.15 * torch.randn(len(y), DIM, generator=g))
        return z, y

    post_train, y_train = sample(SHOTS)
    post_val, y_val = sample(VAL_PER_CLASS)
    text = centers.clone()
    text[[0, 1]] = text[[1, 0]]
    return {
        "post_train": post_train,
        "y_train": y_train,
        "post_val": post_val,
        "y_val": y_val,
        "text": text,
    }


def _zs_logits(post, text, scale=100.0, bias=None):
    return ZeroShotClassifier().predict_logits(post, text, scale, bias)


def _assert_no_test_args(fn):
    params = inspect.signature(fn).parameters
    assert not any("test" in name for name in params), f"{fn.__qualname__} accepts test data"


def test_synthetic_zero_shot_is_imperfect(data):
    acc = _accuracy(_zs_logits(data["post_val"], data["text"]), data["y_val"])
    assert acc < 0.7


# ====================================================================== Tip-Adapter
def test_tip_adapter_trainable_params_zero(data):
    clf = TipAdapterClassifier(device="cpu").fit(data["post_train"], data["y_train"], data["text"])
    assert clf.trainable_params == 0
    assert clf.train_time_sec >= 0.0
    assert clf.metadata()["trainable_params"] == 0


def test_tip_adapter_alpha_zero_matches_zero_shot(data):
    clf = TipAdapterClassifier(alpha=0.0, device="cpu").fit(data["post_train"], data["y_train"], data["text"])
    expected = _zs_logits(data["post_val"], data["text"])
    torch.testing.assert_close(clf.predict_logits(data["post_val"]), expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(
        clf.predict_logits(data["post_val"], alpha=0.0, beta=3.0), expected, rtol=0, atol=1e-6
    )


def test_tip_adapter_cache_formula(data):
    clf = TipAdapterClassifier(device="cpu").fit(data["post_train"], data["y_train"], data["text"])
    alpha, beta = 2.0, 3.0
    keys = F.normalize(data["post_train"], dim=-1)
    values = F.one_hot(data["y_train"], NUM_CLASSES).float()
    z = F.normalize(data["post_val"], dim=-1)
    expected = _zs_logits(data["post_val"], data["text"]) + alpha * torch.exp(-beta * (1 - z @ keys.T)) @ values
    torch.testing.assert_close(clf.predict_logits(data["post_val"], alpha=alpha, beta=beta), expected)


def test_tip_adapter_validation_selection(data):
    # Swapped prototypes give zero-shot margins of ~80 logits, so large alphas are needed here.
    alpha_grid = (0.0, 1.0, 5.0, 20.0, 50.0)
    beta_grid = (1.0, 3.0, 5.5)
    clf = TipAdapterClassifier(device="cpu").fit(
        data["post_train"], data["y_train"], data["text"],
        post_val=data["post_val"], y_val=data["y_val"],
        alpha_grid=alpha_grid, beta_grid=beta_grid,
    )
    assert clf.best_alpha in alpha_grid
    assert clf.best_beta in beta_grid
    grid_accs = [
        _accuracy(clf.predict_logits(data["post_val"], alpha=a, beta=b), data["y_val"])
        for b in beta_grid
        for a in alpha_grid
    ]
    assert clf.val_accuracy == pytest.approx(max(grid_accs))
    assert _accuracy(clf.predict_logits(data["post_val"]), data["y_val"]) == pytest.approx(max(grid_accs))
    zs_acc = _accuracy(_zs_logits(data["post_val"], data["text"]), data["y_val"])
    assert clf.val_accuracy > zs_acc


def test_tip_adapter_requires_val_pair(data):
    with pytest.raises(ValueError):
        TipAdapterClassifier(device="cpu").fit(
            data["post_train"], data["y_train"], data["text"], post_val=data["post_val"]
        )


def test_tip_adapter_siglip_bias(data):
    clip = TipAdapterClassifier(device="cpu").fit(
        data["post_train"], data["y_train"], data["text"], logit_scale=SIGLIP_SCALE
    )
    siglip = TipAdapterClassifier(device="cpu").fit(
        data["post_train"], data["y_train"], data["text"], logit_scale=SIGLIP_SCALE, logit_bias=SIGLIP_BIAS
    )
    torch.testing.assert_close(
        siglip.predict_logits(data["post_val"]), clip.predict_logits(data["post_val"]) + SIGLIP_BIAS
    )
    assert torch.equal(siglip.predict(data["post_val"]), clip.predict(data["post_val"]))
    torch.testing.assert_close(
        siglip.predict_logits(data["post_val"], alpha=0.0),
        _zs_logits(data["post_val"], data["text"], SIGLIP_SCALE, SIGLIP_BIAS),
        rtol=0, atol=1e-5,
    )


def test_tip_adapter_head_from_projector(data):
    head = ZeroShotClassifier.head_from_projector(
        {"logit_scale": torch.tensor(math.log(SIGLIP_SCALE)), "logit_bias": torch.tensor([SIGLIP_BIAS])}
    )
    clf = TipAdapterClassifier(alpha=0.0, device="cpu").fit(
        data["post_train"].numpy(), data["y_train"].numpy(), data["text"].numpy(), **head
    )
    torch.testing.assert_close(
        clf.predict_logits(data["post_val"]),
        _zs_logits(data["post_val"], data["text"], SIGLIP_SCALE, SIGLIP_BIAS),
        rtol=0, atol=1e-4,
    )


def test_tip_adapter_signatures_take_no_test_data():
    _assert_no_test_args(TipAdapterClassifier.fit)
    _assert_no_test_args(TipAdapterFClassifier.fit)


# ====================================================================== Tip-Adapter-F
def _fit_tip_f(data, epochs=30, alpha=1.0, beta=5.5, **fit_kwargs):
    clf = TipAdapterFClassifier(alpha=alpha, beta=beta, epochs=epochs, lr=1e-2, batch_size=16, seed=42, device="cpu")
    return clf.fit(data["post_train"], data["y_train"], data["text"], **fit_kwargs)


def test_tip_adapter_f_trainable_params(data):
    clf = _fit_tip_f(data, epochs=1)
    n = NUM_CLASSES * SHOTS
    assert clf.trainable_params == n * DIM
    assert tuple(clf.adapter.weight.shape) == (n, DIM)
    assert clf.adapter.bias is None


def test_tip_adapter_f_zero_epochs_equals_tip_adapter(data):
    tip = TipAdapterClassifier(alpha=1.0, beta=5.5, device="cpu").fit(data["post_train"], data["y_train"], data["text"])
    tip_f = _fit_tip_f(data, epochs=0, alpha=1.0, beta=5.5)
    torch.testing.assert_close(tip_f.predict_logits(data["post_val"]), tip.predict_logits(data["post_val"]))


def test_tip_adapter_f_training_improves_accuracy(data):
    clf = _fit_tip_f(data)
    assert clf.train_loss_history[-1] < clf.train_loss_history[0]
    zs_train = _accuracy(_zs_logits(data["post_train"], data["text"]), data["y_train"])
    zs_val = _accuracy(_zs_logits(data["post_val"], data["text"]), data["y_val"])
    assert _accuracy(clf.predict_logits(data["post_train"]), data["y_train"]) > zs_train
    assert _accuracy(clf.predict_logits(data["post_val"]), data["y_val"]) > zs_val
    assert clf.train_time_sec > 0.0


def test_tip_adapter_f_validation_selection(data):
    alpha_grid = (0.5, 1.0, 2.0)
    beta_grid = (1.0, 5.5)
    clf = _fit_tip_f(data, post_val=data["post_val"], y_val=data["y_val"], alpha_grid=alpha_grid, beta_grid=beta_grid)
    assert clf.best_alpha in alpha_grid and clf.best_beta in beta_grid
    grid_accs = [
        _accuracy(clf.predict_logits(data["post_val"], alpha=a, beta=b), data["y_val"])
        for b in beta_grid
        for a in alpha_grid
    ]
    assert clf.val_accuracy == pytest.approx(max(grid_accs))


def test_tip_adapter_f_deterministic(data):
    a = _fit_tip_f(data, epochs=5)
    b = _fit_tip_f(data, epochs=5)
    assert torch.equal(a.predict_logits(data["post_val"]), b.predict_logits(data["post_val"]))
    assert a.train_loss_history == b.train_loss_history


def test_tip_adapter_f_siglip_bias(data):
    clip = _fit_tip_f(data, epochs=5, logit_scale=SIGLIP_SCALE)
    siglip = _fit_tip_f(data, epochs=5, logit_scale=SIGLIP_SCALE, logit_bias=SIGLIP_BIAS)
    torch.testing.assert_close(
        siglip.predict_logits(data["post_val"]),
        clip.predict_logits(data["post_val"]) + SIGLIP_BIAS,
        rtol=1e-4, atol=1e-3,
    )
    assert torch.equal(siglip.predict(data["post_val"]), clip.predict(data["post_val"]))
    torch.testing.assert_close(
        siglip.predict_logits(data["post_val"], alpha=0.0),
        _zs_logits(data["post_val"], data["text"], SIGLIP_SCALE, SIGLIP_BIAS),
        rtol=0, atol=1e-5,
    )


# ====================================================================== CLIP-Adapter
def _fit_clip_adapter(data, logit_scale=100.0, logit_bias=None, **kwargs):
    params = dict(epochs=40, lr=1e-2, batch_size=8, seed=42, device="cpu")
    params.update(kwargs)
    return CLIPAdapterClassifier(**params).fit(
        data["post_train"], data["y_train"], data["text"], logit_scale, logit_bias
    )


@pytest.mark.parametrize("reduction", [1, 4, 32])
def test_clip_adapter_trainable_params(data, reduction):
    clf = _fit_clip_adapter(data, epochs=1, reduction=reduction)
    hidden = max(1, DIM // reduction)
    assert clf.trainable_params == 2 * DIM * hidden
    assert clf.metadata()["trainable_params"] == clf.trainable_params


def test_clip_adapter_residual_zero_matches_zero_shot(data):
    clf = _fit_clip_adapter(data, epochs=3, residual_ratio=0.0)
    # Only float32 rounding (~1e-7 relative) separates the two code paths.
    torch.testing.assert_close(
        clf.predict_logits(data["post_val"]), _zs_logits(data["post_val"], data["text"]), rtol=1e-6, atol=1e-4
    )


def test_clip_adapter_invalid_args():
    with pytest.raises(ValueError):
        CLIPAdapterClassifier(residual_ratio=1.5)
    with pytest.raises(ValueError):
        CLIPAdapterClassifier(reduction=0)
    with pytest.raises(RuntimeError):
        CLIPAdapterClassifier(device="cpu").predict_logits(torch.zeros(2, DIM))


def test_clip_adapter_training_improves_accuracy(data):
    clf = _fit_clip_adapter(data, residual_ratio=0.6)
    assert clf.train_loss_history[-1] < clf.train_loss_history[0]
    zs_train = _accuracy(_zs_logits(data["post_train"], data["text"]), data["y_train"])
    zs_val = _accuracy(_zs_logits(data["post_val"], data["text"]), data["y_val"])
    assert _accuracy(clf.predict_logits(data["post_train"]), data["y_train"]) > zs_train
    assert _accuracy(clf.predict_logits(data["post_val"]), data["y_val"]) > zs_val
    assert clf.train_time_sec > 0.0


def test_clip_adapter_deterministic(data):
    a = _fit_clip_adapter(data, epochs=5, seed=7)
    b = _fit_clip_adapter(data, epochs=5, seed=7)
    assert torch.equal(a.predict_logits(data["post_val"]), b.predict_logits(data["post_val"]))
    c = _fit_clip_adapter(data, epochs=5, seed=8)
    assert not torch.equal(a.predict_logits(data["post_val"]), c.predict_logits(data["post_val"]))


def test_clip_adapter_siglip_bias(data):
    clip = _fit_clip_adapter(data, epochs=5, logit_scale=SIGLIP_SCALE)
    siglip = _fit_clip_adapter(data, epochs=5, logit_scale=SIGLIP_SCALE, logit_bias=SIGLIP_BIAS)
    torch.testing.assert_close(
        siglip.predict_logits(data["post_val"]),
        clip.predict_logits(data["post_val"]) + SIGLIP_BIAS,
        rtol=1e-4, atol=1e-3,
    )
    assert torch.equal(siglip.predict(data["post_val"]), clip.predict(data["post_val"]))
    zero = _fit_clip_adapter(data, epochs=2, residual_ratio=0.0, logit_scale=SIGLIP_SCALE, logit_bias=SIGLIP_BIAS)
    torch.testing.assert_close(
        zero.predict_logits(data["post_val"]),
        _zs_logits(data["post_val"], data["text"], SIGLIP_SCALE, SIGLIP_BIAS),
        rtol=1e-6, atol=1e-4,
    )


def test_select_best_clip_adapter_uses_validation(data):
    ratios, lrs = (0.0, 0.6), (1e-2, 1e-4)
    best = select_best_clip_adapter(
        data["post_train"], data["y_train"], data["text"], data["post_val"], data["y_val"],
        residual_ratios=ratios, lrs=lrs, epochs=20, batch_size=8, seed=42, device="cpu",
    )
    assert best.best_residual_ratio in ratios and best.best_lr in lrs
    accs = []
    for r in ratios:
        for lr in lrs:
            clf = _fit_clip_adapter(data, epochs=20, residual_ratio=r, lr=lr)
            accs.append(_accuracy(clf.predict_logits(data["post_val"]), data["y_val"]))
    assert best.val_accuracy == pytest.approx(max(accs))
    assert best.val_accuracy == pytest.approx(_accuracy(best.predict_logits(data["post_val"]), data["y_val"]))
    zs_val = _accuracy(_zs_logits(data["post_val"], data["text"]), data["y_val"])
    assert best.val_accuracy > zs_val
    assert best.search_time_sec >= best.train_time_sec
    _assert_no_test_args(select_best_clip_adapter)
    _assert_no_test_args(CLIPAdapterClassifier.fit)


def test_numpy_inputs_supported(data):
    clf = _fit_clip_adapter(data, epochs=1)
    out = clf.predict_logits(np.asarray(data["post_val"]))
    assert out.shape == (NUM_CLASSES * VAL_PER_CLASS, NUM_CLASSES)
    assert out.dtype == torch.float32
