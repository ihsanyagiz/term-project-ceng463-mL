"""Offline unit tests for the Zero-Shot and Linear Probe baselines (synthetic features)."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.methods.linear_probe import DEFAULT_C_GRID, LinearProbeClassifier
from src.methods.zero_shot import ZeroShotClassifier

D = 512
N_CLASSES = 10


def make_gaussian_data(n_classes=N_CLASSES, per_class=16, d=D, noise=0.3, seed=0, means=None):
    """Class-conditional Gaussians around random unit means (linearly separable for low noise)."""
    g = torch.Generator().manual_seed(seed)
    if means is None:
        means = F.normalize(torch.randn(n_classes, d, generator=torch.Generator().manual_seed(1234)), dim=-1)
    y = torch.arange(n_classes).repeat_interleave(per_class)
    x = means[y] + noise * torch.randn(len(y), d, generator=g) / math.sqrt(d)
    return x, y, means


# ===================================================================== Zero-Shot
def test_zero_shot_perfect_separation_unit_vectors():
    t = torch.eye(N_CLASSES, D)  # orthonormal prototypes
    y = torch.arange(N_CLASSES).repeat(3)
    z = 5.0 * t[y] + 0.01 * torch.randn(len(y), D, generator=torch.Generator().manual_seed(0))
    zs = ZeroShotClassifier()
    logits = zs.predict_logits(z, t)
    assert logits.shape == (len(y), N_CLASSES)
    assert torch.equal(zs.predict(z, t), y)
    # cosine of a matching unit vector is ~1 -> logit ~ scale
    assert torch.allclose(logits[torch.arange(len(y)), y], torch.full((len(y),), 100.0), atol=0.5)


def test_zero_shot_is_scale_invariant_to_feature_norm():
    x, y, means = make_gaussian_data(noise=0.1)
    zs = ZeroShotClassifier()
    a = zs.predict_logits(x, means)
    b = zs.predict_logits(7.0 * x, 0.5 * means)
    assert torch.allclose(a, b, atol=1e-4)
    assert (zs.predict(x, means) == y).float().mean() == 1.0


def test_zero_shot_clip_formula_matches_manual():
    x, _, means = make_gaussian_data(noise=1.0)
    logits = ZeroShotClassifier().predict_logits(x, means, logit_scale=50.0)
    manual = 50.0 * F.normalize(x, dim=-1) @ F.normalize(means, dim=-1).T
    assert torch.allclose(logits, manual, atol=1e-5)


def test_zero_shot_siglip_logit_bias():
    x, y, means = make_gaussian_data(noise=0.5)
    zs = ZeroShotClassifier()
    scale, bias = 110.0, -16.5
    no_bias = zs.predict_logits(x, means, logit_scale=scale)
    with_bias = zs.predict_logits(x, means, logit_scale=scale, logit_bias=bias)
    assert torch.allclose(with_bias, no_bias + bias, atol=1e-4)
    # tensor bias of shape [1] (as stored by open_clip) behaves the same
    with_tensor_bias = zs.predict_logits(x, means, logit_scale=scale, logit_bias=torch.tensor([bias]))
    assert torch.allclose(with_tensor_bias, with_bias)
    # a scalar bias never changes the ranking
    assert torch.equal(zs.predict(x, means, logit_scale=scale, logit_bias=bias), no_bias.argmax(-1))
    assert torch.equal(no_bias.argmax(-1), y)


def test_zero_shot_head_from_projector():
    clip = ZeroShotClassifier.head_from_projector({"logit_scale": torch.tensor(math.log(100.0)), "logit_bias": None})
    assert clip["logit_bias"] is None and clip["logit_scale"] == pytest.approx(100.0)
    siglip = ZeroShotClassifier.head_from_projector(
        {"logit_scale": torch.tensor([math.log(117.0)]), "logit_bias": torch.tensor([-12.0])}
    )
    assert siglip["logit_scale"] == pytest.approx(117.0, rel=1e-5)
    assert siglip["logit_bias"] == pytest.approx(-12.0)


def test_zero_shot_metadata_and_numpy_input():
    zs = ZeroShotClassifier()
    assert zs.trainable_params == 0 and zs.train_time_sec == 0.0
    assert zs.metadata()["trainable_params"] == 0
    x, y, means = make_gaussian_data(noise=0.1)
    assert torch.equal(zs.predict(x.numpy(), means.numpy()), y)


def test_zero_shot_dim_mismatch_raises():
    with pytest.raises(ValueError):
        ZeroShotClassifier().predict_logits(torch.randn(4, 8), torch.randn(3, 9))


# ================================================================== Linear Probe
pytestmark_lp = pytest.mark.filterwarnings("error")  # any warning (incl. ConvergenceWarning) fails


@pytestmark_lp
@pytest.mark.parametrize("shots", [1, 4, 16])
@pytest.mark.parametrize("n_classes", [10, 47])
def test_linear_probe_trains_without_warnings_all_shots(shots, n_classes):
    x_tr, y_tr, means = make_gaussian_data(n_classes=n_classes, per_class=shots, noise=1.0, seed=1)
    x_va, y_va, _ = make_gaussian_data(n_classes=n_classes, per_class=min(shots, 4), noise=1.0, seed=2, means=means)
    lp = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va, seed=42)
    assert lp.best_c in DEFAULT_C_GRID
    assert set(lp.val_scores) == set(DEFAULT_C_GRID)
    assert lp.n_convergence_warnings == 0
    assert lp.train_time_sec > 0.0
    logits = lp.predict_logits(x_va)
    assert logits.shape == (len(x_va), n_classes)
    assert torch.isfinite(logits).all()
    assert lp.predict(x_va).shape == (len(x_va),)


@pytestmark_lp
def test_linear_probe_without_val_uses_fixed_c():
    x_tr, y_tr, _ = make_gaussian_data(per_class=1, noise=1.0)
    lp = LinearProbeClassifier(default_c=3.0).fit(x_tr, y_tr, c_grid=[0.1, 10.0])
    assert lp.best_c == 3.0
    assert lp.val_scores == {}


@pytestmark_lp
def test_linear_probe_c_selection_uses_only_validation():
    """The chosen C must be the argmax of validation accuracy, and fit() never sees test data."""
    x_tr, y_tr, means = make_gaussian_data(per_class=4, noise=3.0, seed=10)
    x_va, y_va, _ = make_gaussian_data(per_class=8, noise=3.0, seed=11, means=means)
    x_te, y_te, _ = make_gaussian_data(per_class=20, noise=3.0, seed=12, means=means)
    grid = [1e-3, 1e-1, 10.0, 1000.0]
    lp = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va, c_grid=grid, seed=42)

    # recompute validation accuracies independently and check the selection rule
    best_acc = max(lp.val_scores.values())
    assert lp.val_scores[lp.best_c] == best_acc
    tied = [c for c, a in lp.val_scores.items() if a == best_acc]
    assert lp.best_c == min(tied, key=lambda c: (lp.val_losses[c], c))
    ref = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va, c_grid=[lp.best_c], seed=42)
    assert lp.val_scores[lp.best_c] == pytest.approx(float((ref.predict(x_va) == y_va).float().mean()))

    # changing the test set cannot affect the fitted model (it is not an input of fit)
    lp2 = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va, c_grid=grid, seed=42)
    assert lp2.best_c == lp.best_c
    assert torch.equal(lp.predict(x_te), lp2.predict(x_te))

    # changing only the validation labels can change the selection -> selection is val-driven
    rigged_val = torch.tensor([0] * len(y_va))
    lp3 = LinearProbeClassifier().fit(x_tr, y_tr, x_va, rigged_val, c_grid=grid, seed=42)
    assert lp3.val_scores != lp.val_scores


@pytestmark_lp
def test_linear_probe_deterministic():
    x_tr, y_tr, means = make_gaussian_data(per_class=4, noise=1.5, seed=3)
    x_va, y_va, _ = make_gaussian_data(per_class=4, noise=1.5, seed=4, means=means)
    a = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va, seed=123)
    b = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va, seed=123)
    assert a.best_c == b.best_c and a.val_scores == b.val_scores
    assert torch.equal(a.predict_logits(x_va), b.predict_logits(x_va))
    assert np.array_equal(a.model.coef_, b.model.coef_)


@pytestmark_lp
@pytest.mark.parametrize("n_classes", [10, 47, 102])
def test_linear_probe_trainable_params(n_classes):
    x_tr, y_tr, _ = make_gaussian_data(n_classes=n_classes, per_class=2, d=128, noise=1.0)
    lp = LinearProbeClassifier().fit(x_tr, y_tr)
    assert lp.trainable_params == n_classes * 128 + n_classes
    assert lp.metadata()["trainable_params"] == lp.trainable_params


@pytestmark_lp
def test_linear_probe_high_accuracy_on_separable_data():
    x_tr, y_tr, means = make_gaussian_data(per_class=16, noise=0.5, seed=5)
    x_va, y_va, _ = make_gaussian_data(per_class=4, noise=0.5, seed=6, means=means)
    x_te, y_te, _ = make_gaussian_data(per_class=50, noise=0.5, seed=7, means=means)
    lp = LinearProbeClassifier().fit(x_tr, y_tr, x_va, y_va)
    assert (lp.predict(x_tr) == y_tr).float().mean() == 1.0
    assert (lp.predict(x_te) == y_te).float().mean() >= 0.99
    proba = lp.predict_proba(x_te)
    assert torch.allclose(proba.sum(-1), torch.ones(len(x_te)), atol=1e-5)
    assert torch.equal(proba.argmax(-1), lp.predict(x_te))


@pytestmark_lp
def test_linear_probe_binary_and_missing_class_columns():
    x_tr, y_tr, _ = make_gaussian_data(n_classes=2, per_class=4, noise=0.5)
    lp = LinearProbeClassifier().fit(x_tr, y_tr)
    assert lp.predict_logits(x_tr).shape == (len(x_tr), 2)
    assert torch.equal(lp.predict(x_tr), y_tr)

    # train labels {0, 2} with num_classes=3 -> class 1 column is -inf and never predicted
    y_gap = torch.where(y_tr == 1, torch.tensor(2), y_tr)
    lp_gap = LinearProbeClassifier().fit(x_tr, y_gap, num_classes=3)
    logits = lp_gap.predict_logits(x_tr)
    assert logits.shape == (len(x_tr), 3)
    assert torch.isinf(logits[:, 1]).all()
    assert torch.equal(lp_gap.predict(x_tr), y_gap)


def test_linear_probe_errors():
    with pytest.raises(RuntimeError):
        LinearProbeClassifier().predict(torch.randn(2, 4))
    with pytest.raises(ValueError):
        LinearProbeClassifier().fit(torch.randn(3, 4), torch.zeros(3, dtype=torch.long))
