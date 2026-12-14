import pytest
import torch
import torch.nn.functional as F

from src.methods.prolip import ProLIPAdapter, ProLIPConfig, select_best_prolip
from src.models.vlm_wrapper import VLMWrapper

C, D_IN, D_OUT = 5, 32, 16
N_PER_CLASS = 8


def _synthetic(siglip: bool, seed: int = 0):
    """Separable cached features with a known good projector and a corrupted W0."""
    g = torch.Generator().manual_seed(seed)
    T = F.normalize(torch.randn(C, D_OUT, generator=g), dim=-1)
    means = torch.randn(C, D_IN, generator=g)
    W_star = torch.linalg.pinv(means) @ T  # means @ W_star == T

    def sample(n_per_class):
        y = torch.arange(C).repeat_interleave(n_per_class)
        h = means[y] + 0.1 * torch.randn(len(y), D_IN, generator=g)
        r = 0.01 * torch.randn(len(y), D_OUT, generator=g) if siglip else None
        return h, y, r

    h_tr, y_tr, r_tr = sample(N_PER_CLASS)
    h_va, y_va, r_va = sample(4)
    W0 = 0.1 * torch.randn(D_IN, D_OUT, generator=g)  # random / corrupted projector
    b0 = 0.01 * torch.randn(D_OUT, generator=g) if siglip else None
    return dict(T=T, W0=W0, b0=b0, W_star=W_star, train=(h_tr, y_tr, r_tr), val=(h_va, y_va, r_va))


def _fit(data, siglip, **cfg_kwargs):
    kw = dict(lam=0.0, lr=1e-2, epochs=100, device="cpu", seed=42)
    kw.update(cfg_kwargs)
    h, y, r = data["train"]
    extra = dict(logit_bias=-1.0) if siglip else {}
    return ProLIPAdapter(ProLIPConfig(**kw)).fit(
        h, y, data["T"], data["W0"], b0=data["b0"], residual_train=r, logit_scale=10.0, **extra
    )


@pytest.mark.parametrize("siglip", [False, True], ids=["clip_linear_proj", "siglip_map_mlp_fc2"])
def test_fit_predict_both_modes(siglip):
    data = _synthetic(siglip)
    model = _fit(data, siglip)
    h, y, r = data["val"]
    logits = model.predict_logits(h, r)
    assert logits.shape == (len(y), C)
    assert logits.dtype == torch.float32
    pred = model.predict(h, r)
    assert pred.shape == (len(y),)
    assert model.train_time_sec > 0
    assert (model.b is not None) == siglip
    # Logits match the documented forward pass.
    z = F.normalize(VLMWrapper.project_pre(h, model.W, model.b, r), dim=-1)
    expected = 10.0 * z @ data["T"].t() + (-1.0 if siglip else 0.0)
    assert torch.allclose(logits, expected, atol=1e-5)


@pytest.mark.parametrize("siglip", [False, True])
def test_sigmoid_loss_runs(siglip):
    data = _synthetic(siglip)
    model = _fit(data, siglip, loss_type="sigmoid", epochs=20)
    h, y, r = data["train"]
    assert torch.isfinite(model.predict_logits(h, r)).all()


def test_mode_mismatch_raises():
    data = _synthetic(siglip=True)
    h, y, r = data["train"]
    with pytest.raises(ValueError):
        ProLIPAdapter(ProLIPConfig(device="cpu")).fit(h, y, data["T"], data["W0"], b0=data["b0"])
    model = _fit(_synthetic(siglip=False), siglip=False, epochs=1)
    with pytest.raises(ValueError):
        model.predict(h, r)


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        ProLIPConfig(optimizer="rmsprop")
    with pytest.raises(ValueError):
        ProLIPConfig(loss_type="hinge")
    with pytest.raises(ValueError):
        ProLIPConfig(lam=-1.0)


@pytest.mark.parametrize("siglip", [False, True])
def test_high_lambda_keeps_weights_close(siglip):
    data = _synthetic(siglip)
    free = _fit(data, siglip, lam=0.0)
    tied = _fit(data, siglip, lam=100.0)
    assert free.weight_shift() > 0
    assert tied.weight_shift() < 0.25 * free.weight_shift()
    if siglip:
        assert (tied.b - tied.b0).norm() < (free.b - free.b0).norm()
    assert tied.history["penalty"][-1] < free.history["penalty"][-1]


@pytest.mark.parametrize("siglip", [False, True])
def test_inputs_not_modified(siglip):
    data = _synthetic(siglip)
    W0_copy = data["W0"].clone()
    b0_copy = data["b0"].clone() if siglip else None
    T_copy = data["T"].clone()
    model = _fit(data, siglip)
    assert torch.equal(data["W0"], W0_copy)
    assert torch.equal(data["T"], T_copy)
    if siglip:
        assert torch.equal(data["b0"], b0_copy)
    assert not torch.equal(model.W, data["W0"])  # it did train
    assert model.W.data_ptr() != data["W0"].data_ptr()


@pytest.mark.parametrize("optimizer", ["adamw", "sgd"])
@pytest.mark.parametrize("batch_size", [None, 8])
def test_determinism(optimizer, batch_size):
    data = _synthetic(siglip=True)
    a = _fit(data, True, lam=1.0, optimizer=optimizer, batch_size=batch_size, epochs=30)
    b = _fit(data, True, lam=1.0, optimizer=optimizer, batch_size=batch_size, epochs=30)
    h, _, r = data["val"]
    assert torch.equal(a.W, b.W)
    assert torch.equal(a.b, b.b)
    assert torch.equal(a.predict_logits(h, r), b.predict_logits(h, r))
    assert a.history["loss"] == b.history["loss"]


@pytest.mark.parametrize("siglip", [False, True])
def test_trainable_params(siglip):
    data = _synthetic(siglip)
    model = _fit(data, siglip, epochs=1)
    expected = D_IN * D_OUT + (D_OUT if siglip else 0)
    assert model.trainable_params == expected


@pytest.mark.parametrize("siglip", [False, True])
def test_training_improves_accuracy(siglip):
    data = _synthetic(siglip)
    h, y, r = data["train"]
    init = _fit(data, siglip, epochs=0)  # W == W0, the corrupted projector
    trained = _fit(data, siglip, lam=0.0, epochs=200)
    acc0, acc1 = init.score(h, y, r), trained.score(h, y, r)
    assert acc1 > acc0
    assert acc1 >= 0.9
    assert trained.history["loss"][-1] < trained.history["loss"][0]


def test_lambda_zero_skips_penalty_but_tracks_it():
    data = _synthetic(siglip=False)
    model = _fit(data, False, lam=0.0, epochs=5)
    assert len(model.history["penalty"]) == 5
    assert model.history["penalty"][-1] > 0


@pytest.mark.parametrize("siglip", [False, True])
def test_select_best_uses_validation(siglip):
    data = _synthetic(siglip)
    h, y, r = data["train"]
    hv, yv, rv = data["val"]
    best, cfg, records = select_best_prolip(
        h,
        y,
        hv,
        yv,
        data["T"],
        data["W0"],
        b0=data["b0"],
        residual_train=r,
        residual_val=rv,
        logit_scale=10.0,
        lam_grid=(0.0, 100.0),
        lr_grid=(1e-4, 1e-2),
        base_config=ProLIPConfig(epochs=50, device="cpu"),
    )
    assert len(records) == 4
    best_acc = max(rec["val_acc"] for rec in records)
    assert best.val_acc == best_acc
    assert best.score(hv, yv, rv) == pytest.approx(best_acc)
    first_best = next(rec for rec in records if rec["val_acc"] == best_acc)
    assert (cfg.lam, cfg.lr) == (first_best["lam"], first_best["lr"])


def test_select_best_requires_val():
    data = _synthetic(siglip=False)
    h, y, _ = data["train"]
    with pytest.raises(ValueError):
        select_best_prolip(h, y, None, None, data["T"], data["W0"])
