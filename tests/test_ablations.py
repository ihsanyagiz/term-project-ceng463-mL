"""Offline tests for scripts/run_ablations.py on tiny synthetic CLIP / SigLIP caches."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

C, D_IN, D_OUT = 4, 16, 8
MODELS = ("clip_vit_b16", "siglip_vit_b16")
DATASET = "eurosat"
SHOTS = (1, 4)
SEEDS = (42, 123)
LAMBDAS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
RATIOS = (0.0, 0.5, 1.0)
ALPHAS = (0.1, 1.0, 10.0)
BETAS = (1.0, 5.5)

PROLIP_COLS = ["model", "dataset", "shot", "seed", "lam", "train_acc", "val_acc", "test_acc",
               "test_macro_f1", "weight_shift_fro", "train_time_sec", "final_train_loss", "git_commit"]
CLIP_ADAPTER_COLS = ["model", "dataset", "shot", "seed", "residual_ratio", "val_acc", "test_acc", "test_macro_f1",
                     "git_commit"]
TIP_COLS = ["model", "dataset", "shot", "seed", "alpha", "beta", "val_acc", "test_acc", "git_commit"]


def _load_module():
    spec = importlib.util.spec_from_file_location("run_ablations", ROOT / "scripts" / "run_ablations.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


ablations = _load_module()


def _make_cache(siglip: bool, seed: int) -> dict:
    """Class-clustered pre-projection features with noisy (imperfect) text prototypes."""
    g = torch.Generator().manual_seed(seed)
    W0 = torch.randn(D_IN, D_OUT, generator=g) / math.sqrt(D_IN)
    b0 = 0.1 * torch.randn(D_OUT, generator=g) if siglip else None
    centers = 2.0 * torch.randn(C, D_IN, generator=g)

    def split(n_per_class):
        y = torch.arange(C).repeat_interleave(n_per_class)
        pre = centers[y] + 1.5 * torch.randn(len(y), D_IN, generator=g)
        res = 0.1 * torch.randn(len(y), D_OUT, generator=g) if siglip else None
        post = pre @ W0 + (b0 if siglip else 0.0) + (res if siglip else 0.0)
        out = {"pre": pre, "post": post, "labels": y}
        if siglip:
            out["residual"] = res
        return out

    splits = {"train": split(10), "val": split(6), "test": split(12)}
    text = F.normalize(centers @ W0 + 0.8 * torch.randn(C, D_OUT, generator=g), dim=-1)
    projector = {
        "kind": "map_mlp_fc2" if siglip else "linear_proj",
        "layer": "synthetic",
        "W0": W0,
        "b0": b0,
        "logit_scale": torch.tensor(math.log(10.0 if siglip else 100.0)),
        "logit_bias": torch.tensor(-10.0) if siglip else None,
    }
    return {"class_names": [f"class_{i}" for i in range(C)], "templates": ["a photo of a {}."],
            "text": text, "projector": projector, "splits": splits, "meta": {}}


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    cache_dir = tmp_path_factory.mktemp("cache")
    out_dir = tmp_path_factory.mktemp("ablations")
    for i, model in enumerate(MODELS):
        torch.save(_make_cache(siglip=model.startswith("siglip"), seed=i), cache_dir / f"{model}_{DATASET}.pt")
    argv = [
        "--cache-dir", str(cache_dir), "--output-dir", str(out_dir),
        "--models", *MODELS, "--datasets", DATASET,
        "--shots", *map(str, SHOTS), "--seeds", *map(str, SEEDS),
        "--device", "cpu", "--only", "all",
        "--lambdas", *map(str, LAMBDAS), "--prolip-lrs", "1e-2", "--prolip-epochs", "30",
        "--residual-ratios", *map(str, RATIOS), "--clip-adapter-epochs", "5",
        "--tip-alphas", *map(str, ALPHAS), "--tip-betas", *map(str, BETAS),
    ]
    written = ablations.main(argv)
    return out_dir, written


def _read_csv(path, cols):
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f"{path.name} missing columns {missing}"
    assert not df[cols].isna().any().any(), f"{path.name} contains NaN"
    return df


def test_all_outputs_written(outputs):
    out_dir, written = outputs
    assert set(written) == {"prolip_lambda", "clip_adapter", "tip_adapter", "error_analysis"}
    for name in ["prolip_lambda_ablation.csv", "clip_adapter_sensitivity.csv",
                 "tip_adapter_sensitivity.csv", "error_analysis.json", "ablation_config.json"]:
        assert (out_dir / name).exists(), name


def test_prolip_lambda_csv(outputs):
    out_dir, _ = outputs
    df = _read_csv(out_dir / "prolip_lambda_ablation.csv", PROLIP_COLS)
    assert len(df) == len(MODELS) * len(SHOTS) * len(SEEDS) * len(LAMBDAS)
    assert (df["lam"] == 0.0).any(), "lam=0.0 (no-penalty ablation) row missing"
    assert set(df["lam"]) == set(LAMBDAS)
    for col in ["train_acc", "val_acc", "test_acc", "test_macro_f1"]:
        assert df[col].between(0.0, 1.0).all(), col
    assert (df["weight_shift_fro"] >= 0).all() and (df["train_time_sec"] >= 0).all()


def test_weight_shift_decreases_with_lambda(outputs):
    out_dir, _ = outputs
    df = pd.read_csv(out_dir / "prolip_lambda_ablation.csv")
    for model, g in df.groupby("model"):
        mean_shift = g.groupby("lam")["weight_shift_fro"].mean().sort_index()
        # Overall trend: strongly negative rank correlation and lam=max well below lam=0.
        rho = pd.Series(mean_shift.index).corr(pd.Series(mean_shift.values), method="spearman")
        assert rho < -0.8, (model, mean_shift.to_dict())
        assert mean_shift.iloc[-1] < 0.5 * mean_shift.iloc[0], (model, mean_shift.to_dict())


def test_clip_adapter_csv(outputs):
    out_dir, _ = outputs
    df = _read_csv(out_dir / "clip_adapter_sensitivity.csv", CLIP_ADAPTER_COLS)
    # Default sensitivity shots: 4 (the only representative shot in SHOTS).
    assert set(df["shot"]) == {4}
    assert set(df["residual_ratio"]) == set(RATIOS)
    assert len(df) == len(MODELS) * len(SEEDS) * len(RATIOS)


def test_clip_adapter_ratio_zero_equals_zero_shot(outputs):
    """residual_ratio=0 bypasses the adapter, so test accuracy must equal zero-shot."""
    out_dir, _ = outputs
    df = pd.read_csv(out_dir / "clip_adapter_sensitivity.csv")
    cfg = json.loads((out_dir / "ablation_config.json").read_text(encoding="utf-8"))
    data = ablations.load_cache(Path(cfg["cache_dir"]), "clip_vit_b16", DATASET)
    zs_pred = ablations.ZeroShotClassifier().predict(data.test.post, data.text, **data.head)
    zs_acc = float((zs_pred == data.test.labels).float().mean())
    rows = df[(df["model"] == "clip_vit_b16") & (df["residual_ratio"] == 0.0)]
    assert np.allclose(rows["test_acc"], zs_acc)


def test_tip_adapter_csv(outputs):
    out_dir, _ = outputs
    df = _read_csv(out_dir / "tip_adapter_sensitivity.csv", TIP_COLS)
    assert len(df) == len(MODELS) * len(SEEDS) * len(ALPHAS) * len(BETAS)
    grid = df.groupby(["model", "shot", "seed"]).apply(lambda g: set(zip(g["alpha"], g["beta"])))
    assert all(s == {(a, b) for a in ALPHAS for b in BETAS} for s in grid)


def test_error_analysis_outputs(outputs):
    out_dir, _ = outputs
    report = json.loads((out_dir / "error_analysis.json").read_text(encoding="utf-8"))
    assert report["shot"] == max(SHOTS)
    assert len(report["entries"]) == len(MODELS)
    n_test = 12 * C
    for e in report["entries"]:
        for key in ["zero_shot", "prolip", "zero_shot_top_pairs", "prolip_top_pairs",
                    "zero_shot_pair_changes", "new_prolip_pairs", "summary"]:
            assert key in e, key
        assert e["prolip"]["selection"].startswith("best validation")
        assert [r["seed"] for r in e["prolip"]["per_seed"]] == list(SEEDS)
        assert all(r["best_lam"] in LAMBDAS for r in e["prolip"]["per_seed"])
        assert len(e["zero_shot_pair_changes"]) == len(e["zero_shot_top_pairs"]) <= 10
        assert sum(e["summary"].values()) == len(e["zero_shot_pair_changes"])
        for ch in e["zero_shot_pair_changes"]:
            assert ch["status"] in {"improved", "unchanged", "worsened"}
            assert ch["true_idx"] != ch["pred_idx"]
            assert not any(isinstance(v, float) and math.isnan(v) for v in ch.values())

        cm_zs = np.load(out_dir / e["zero_shot"]["confusion_file"])
        cm_pl = np.load(out_dir / e["prolip"]["confusion_file"])
        assert e["prolip"]["confusion_file"] == f"confusion_{e['model']}_{DATASET}_shot{max(SHOTS)}.npy"
        assert cm_zs.shape == cm_pl.shape == (C, C)
        assert cm_zs.sum() == n_test and cm_pl.sum() == n_test * len(SEEDS)
        assert np.isclose(np.trace(cm_zs) / n_test, e["zero_shot"]["test_acc"])


def test_only_flag_runs_single_analysis(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    torch.save(_make_cache(siglip=False, seed=0), cache_dir / f"clip_vit_b16_{DATASET}.pt")
    out_dir = tmp_path / "out"
    written = ablations.main([
        "--cache-dir", str(cache_dir), "--output-dir", str(out_dir), "--models", "clip_vit_b16",
        "--datasets", DATASET, "dtd", "--shots", "1", "--seeds", "42", "--device", "cpu",
        "--only", "tip_adapter", "--tip-alphas", "1.0", "--tip-betas", "5.5",
    ])
    assert set(written) == {"tip_adapter"}  # missing dtd cache is skipped, not an error
    assert not (out_dir / "prolip_lambda_ablation.csv").exists()
    df = pd.read_csv(out_dir / "tip_adapter_sensitivity.csv")
    assert len(df) == 1 and set(df["shot"]) == {1}


def test_few_shot_split_is_leakage_free(tmp_path):
    torch.save(_make_cache(siglip=True, seed=3), tmp_path / f"siglip_vit_b16_{DATASET}.pt")
    data = ablations.load_cache(tmp_path, "siglip_vit_b16", DATASET)
    fs = ablations.few_shot_data(data, shots=4, seed=42, val_per_class=None)
    assert len(fs.train.labels) == 4 * C and len(fs.val.labels) == 4 * C
    assert torch.bincount(fs.train.labels, minlength=C).tolist() == [4] * C
    # Same seed -> identical split; train and val rows never coincide.
    fs2 = ablations.few_shot_data(data, shots=4, seed=42, val_per_class=None)
    assert torch.equal(fs.train.pre, fs2.train.pre)
    tr = {tuple(r.tolist()) for r in fs.train.pre}
    assert not tr & {tuple(r.tolist()) for r in fs.val.pre}
    assert fs.train.residual is not None and data.b0 is not None


# ---------------------------------------------------------------- G08: convergence + provenance
def test_final_train_loss_recorded(outputs):
    out_dir, _ = outputs
    df = pd.read_csv(out_dir / "prolip_lambda_ablation.csv")
    assert np.isfinite(df["final_train_loss"]).all() and (df["final_train_loss"] >= 0).all()
    # final_train_loss is the last entry of the adapter's loss history.
    data = ablations.load_cache(Path(json.loads((out_dir / "ablation_config.json").read_text())["cache_dir"]),
                                "clip_vit_b16", DATASET)
    fs = ablations.few_shot_data(data, shots=SHOTS[0], seed=SEEDS[0], val_per_class=None)
    args = ablations.parse_args(["--prolip-epochs", "30"])
    ad = ablations._fit_prolip(data, fs, LAMBDAS[2], 1e-2, SEEDS[0], ablations.RunContext(args=args, device="cpu"))
    row = df[(df["model"] == "clip_vit_b16") & (df["shot"] == SHOTS[0]) & (df["seed"] == SEEDS[0])
             & (df["lam"] == LAMBDAS[2])]
    assert row["final_train_loss"].item() == pytest.approx(ad.history["loss"][-1], rel=1e-5)


def test_git_commit_in_all_outputs(outputs):
    out_dir, _ = outputs
    commit = ablations.get_git_commit()
    assert isinstance(commit, str) and commit
    for name in ["prolip_lambda_ablation.csv", "clip_adapter_sensitivity.csv", "tip_adapter_sensitivity.csv"]:
        df = pd.read_csv(out_dir / name, dtype={"git_commit": str})
        assert (df["git_commit"] == commit).all(), name
    assert json.loads((out_dir / "error_analysis.json").read_text(encoding="utf-8"))["git_commit"] == commit
    for name in ["ablation_config.json"] + [f"ablation_config_{a}.json" for a in ablations.ANALYSES]:
        assert json.loads((out_dir / name).read_text(encoding="utf-8"))["git_commit"] == commit, name


def test_git_commit_unknown_without_repo(tmp_path):
    assert ablations.get_git_commit(tmp_path) == "unknown"


def test_protocol_defaults():
    args = ablations.parse_args([])
    assert args.seeds == [42, 123, 456, 789, 1024]
    assert args.prolip_lrs == [1e-4]  # lambda ablation: fixed lr (PROTOCOL.md)
