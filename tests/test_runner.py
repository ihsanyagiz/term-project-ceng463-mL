"""Offline end-to-end smoke tests for scripts/run_experiments.py on synthetic feature caches."""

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

from src.models.vlm_wrapper import KIND_LINEAR, KIND_MAP_MLP, VLMWrapper

ROOT = Path(__file__).resolve().parents[1]
N_CLASSES = 4
POOL_PER_CLASS = 12  # non-test samples per class (K=4 needs 4 train + 4 val)
TEST_PER_CLASS = 6
SHOTS = [1, 4]
SEEDS = [42, 123]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


runner = _load("run_experiments")


def _synthetic_cache(kind: str, seed: int = 0) -> dict:
    """Class-separable pool features in the exact layout written by extract_features.py."""
    g = torch.Generator().manual_seed(seed)
    d_in, d_out = (32, 16) if kind == KIND_LINEAR else (48, 16)
    per_class = POOL_PER_CLASS + TEST_PER_CLASS
    labels = torch.arange(N_CLASSES).repeat_interleave(per_class)
    # Interleave classes so the test indices are not one contiguous block.
    labels = labels[torch.randperm(len(labels), generator=g)]
    means = 0.6 * torch.randn(N_CLASSES, d_in, generator=g)
    pre = means[labels] + torch.randn(len(labels), d_in, generator=g)
    W0 = torch.randn(d_in, d_out, generator=g) / math.sqrt(d_in)
    if kind == KIND_LINEAR:
        b0, residual, logit_bias, scale = None, None, None, 100.0
    else:
        b0 = 0.1 * torch.randn(d_out, generator=g)
        residual = 0.5 * torch.randn(len(labels), d_out, generator=g)
        logit_bias, scale = torch.tensor([-10.0]), 110.0
    post = VLMWrapper.project_pre(pre, W0, b0, residual)
    text = F.normalize(means @ W0 + 0.3 * torch.randn(N_CLASSES, d_out, generator=g), dim=-1)
    test_indices = []
    for c in range(N_CLASSES):
        test_indices.extend(torch.nonzero(labels == c).flatten()[:TEST_PER_CLASS].tolist())
    pool = {"pre": pre, "post": post, "labels": labels}
    if residual is not None:
        pool["residual"] = residual
    return {
        "model": kind, "dataset": "synthetic",
        "class_names": [f"class_{c}" for c in range(N_CLASSES)], "templates": ["a photo of a {}."],
        "test_indices": torch.tensor(sorted(test_indices)),
        "text": text,
        "projector": {"kind": kind, "layer": "x", "W0": W0, "b0": b0,
                      "logit_scale": torch.tensor(math.log(scale)), "logit_bias": logit_bias},
        "splits": {"pool": pool},
        "meta": {},
    }


def _fast_config():
    return runner.RunConfig(
        lp_c_grid=(0.1, 10.0),
        tip_alpha_grid=(0.5, 3.0), tip_beta_grid=(1.0, 5.5),
        tipf_epochs=2,
        ca_residual_ratios=(0.2, 0.6), ca_lrs=(1e-3,), ca_epochs=2,
        prolip_lam_grid=(0.1, 10.0), prolip_lr_grid=(1e-3,), prolip_epochs=5,
        latency_warmup=0, latency_repeats=1,
    )


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("runner")
    cache_dir = tmp / "cache"
    cache_dir.mkdir()
    torch.save(_synthetic_cache(KIND_LINEAR, seed=0), cache_dir / "clip_synthetic.pt")
    torch.save(_synthetic_cache(KIND_MAP_MLP, seed=1), cache_dir / "siglip_synthetic.pt")
    out = tmp / "results"
    paths = runner.run_experiments(cache_dir, out, models=["clip", "siglip"], datasets=["synthetic"],
                                   shots=SHOTS, seeds=SEEDS, methods=runner.METHODS, device="cpu",
                                   run_config=_fast_config())
    return {"cache_dir": cache_dir, "out": out, "paths": paths}


def test_main_results_complete(run_dir):
    df = pd.read_csv(run_dir["out"] / "main_results.csv")
    assert list(df.columns) == runner.RESULT_COLUMNS
    assert len(df) == 2 * len(runner.METHODS) * len(SHOTS) * len(SEEDS)
    assert not df.isna().any().any()
    assert set(df["method"]) == set(runner.METHODS)
    assert df["top1_acc"].between(0, 1).all() and df["macro_f1"].between(0, 1).all()
    assert (df["infer_ms_per_sample"] > 0).all()
    zs = df[df["method"] == "zero_shot"]
    assert (zs["trainable_params"] == 0).all() and (zs["train_time_sec"] == 0).all()
    assert (df[df["method"] == "tip_adapter"]["trainable_params"] == 0).all()
    for m in ("linear_probe", "tip_adapter_f", "clip_adapter", "prolip"):
        assert (df[df["method"] == m]["trainable_params"] > 0).all()
    # ProLIP trains W (d_in x d_out), plus b for SigLIP.
    pro = df[df["method"] == "prolip"].set_index("model")["trainable_params"]
    assert (pro.loc["clip"] == 32 * 16).all() and (pro.loc["siglip"] == 48 * 16 + 16).all()
    hp = df[df["method"] == "prolip"]["best_hparams_json"].map(json.loads)
    assert all(h["lam"] in (0.1, 10.0) and h["lr"] == 1e-3 for h in hp)
    # Separable synthetic features: zero-shot must be far above chance.
    assert zs["top1_acc"].mean() > 0.5


def test_summary_and_significance(run_dir):
    summary = pd.read_csv(run_dir["out"] / "main_summary.csv")
    assert len(summary) == 2 * len(runner.METHODS) * len(SHOTS)
    assert (summary["n_runs"] == len(SEEDS)).all()
    for m in runner.SUMMARY_METRICS:
        assert {f"{m}_mean", f"{m}_std", f"{m}_ci95"} <= set(summary.columns)
    assert not summary.isna().any().any()

    sig = pd.read_csv(run_dir["out"] / "significance.csv")
    assert list(sig.columns) == runner.SIGNIFICANCE_COLUMNS
    assert len(sig) == 2 * len(SHOTS) * len(SEEDS) * (len(runner.METHODS) - 1)
    assert not sig.isna().any().any()
    assert (sig["method_a"] == "prolip").all() and "prolip" not in set(sig["method_b"])
    assert sig["p_value"].between(0, 1).all()
    # acc columns agree with main_results.
    res = pd.read_csv(run_dir["out"] / "main_results.csv")
    row = sig.iloc[0]
    sel = res[(res["model"] == row["model"]) & (res["shot"] == row["shot"]) & (res["seed"] == row["seed"])]
    acc = sel.set_index("method")["top1_acc"]
    assert acc["prolip"] == pytest.approx(row["acc_prolip"])
    assert acc[row["method_b"]] == pytest.approx(row["acc_other"])


def test_prediction_npz(run_dir):
    files = sorted((run_dir["out"] / "predictions").glob("*.npz"))
    assert len(files) == 2 * len(SHOTS) * len(SEEDS)
    res = pd.read_csv(run_dir["out"] / "main_results.csv")
    for path in files:
        with np.load(path) as f:
            y = f["y_true"]
            assert len(y) == N_CLASSES * TEST_PER_CLASS and len(f["test_indices"]) == len(y)
            for m in runner.METHODS:
                pred = f[f"pred_{m}"]
                assert pred.shape == y.shape and pred.min() >= 0 and pred.max() < N_CLASSES
            model, _, shot, seed = path.stem.split("_")
            row = res[(res["model"] == model) & (res["method"] == "prolip")
                      & (res["shot"] == int(shot[4:])) & (res["seed"] == int(seed[4:]))]
            assert float((f["pred_prolip"] == y).mean()) == pytest.approx(row["top1_acc"].item())


def test_test_split_is_fixed_and_disjoint(run_dir):
    cache = runner.load_feature_cache(run_dir["cache_dir"] / "clip_synthetic.pt")
    test_set = set(cache["test_indices"])
    for path in (run_dir["out"] / "predictions").glob("clip_*.npz"):
        with np.load(path) as f:
            assert set(f["test_indices"].tolist()) == test_set
    split = runner.make_few_shot_splits(cache["labels"].tolist(), shots=4, seed=42,
                                        test_indices=cache["test_indices"])
    assert not (set(split.train) | set(split.val)) & test_set


def test_skip_existing_and_merge(run_dir, capsys):
    out = run_dir["out"]
    before = pd.read_csv(out / "main_results.csv")
    runner.run_experiments(run_dir["cache_dir"], out, models=["clip"], datasets=["synthetic"], shots=[1],
                           seeds=[42], methods=runner.METHODS, device="cpu", skip_existing=True,
                           run_config=_fast_config())
    assert "skip existing" in capsys.readouterr().out
    after = pd.read_csv(out / "main_results.csv")
    pd.testing.assert_frame_equal(before, after)

    # Re-running a subset of methods replaces only those rows and keeps everything else.
    runner.run_experiments(run_dir["cache_dir"], out, models=["clip"], datasets=["synthetic"], shots=[1],
                           seeds=[42], methods=["zero_shot", "prolip"], device="cpu",
                           run_config=_fast_config())
    merged = pd.read_csv(out / "main_results.csv")
    assert len(merged) == len(before) and not merged.isna().any().any()
    sig = pd.read_csv(out / "significance.csv")
    assert len(sig) == 2 * len(SHOTS) * len(SEEDS) * (len(runner.METHODS) - 1)


def test_cli_main_runs_subset(run_dir, tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("datasets: [synthetic]\nshots: [1]\nseeds: [42]\nmodels:\n  clip: {}\n"
                   f"paths:\n  cache_dir: '{run_dir['cache_dir'].as_posix()}'\n"
                   f"  results_dir: '{(tmp_path / 'res').as_posix()}'\n  data_dir: data\n", encoding="utf-8")
    paths = runner.main(["--config", str(cfg), "--methods", "zero_shot", "tip_adapter", "--device", "cpu"])
    df = pd.read_csv(paths["main_results"])
    assert sorted(df["method"]) == ["tip_adapter", "zero_shot"]
    assert not df.isna().any().any()


def test_unknown_method_rejected(run_dir, tmp_path):
    with pytest.raises(KeyError):
        runner.run_experiments(run_dir["cache_dir"], tmp_path, models=["clip"], datasets=["synthetic"],
                               shots=[1], seeds=[42], methods=["nope"], device="cpu")


def test_extract_pool_cache_feeds_runner(tmp_path):
    """Tiny random CLIP -> build_pool_cache -> run_experiments (true offline end-to-end)."""
    pytest.importorskip("open_clip")
    from torch.utils.data import TensorDataset

    from src.data.datasets import DatasetPool
    from tests.test_models import _fake_tokenizer, _images, _tiny_clip

    extract = _load("extract_features")
    n_per_class, n_test_per_class = 4, 2
    labels = [c for c in range(2) for _ in range(n_per_class + n_test_per_class)]
    images = _images(len(labels), seed=3)
    pool = DatasetPool("toy", TensorDataset(images, torch.tensor(labels)), labels, ["a", "b"],
                       test_indices=[0, 1, 6, 7])
    wrapper = VLMWrapper(_tiny_clip(), tokenizer=_fake_tokenizer, device="cpu")
    cache = extract.build_pool_cache(wrapper, pool, ["a photo of a {}."], batch_size=4)
    assert cache["test_indices"].tolist() == [0, 1, 6, 7]
    assert cache["splits"]["pool"]["labels"].tolist() == labels
    cache.update(model="tiny", dataset="toy")
    torch.save(cache, tmp_path / "tiny_toy.pt")

    paths = runner.run_experiments(tmp_path, tmp_path / "res", models=["tiny"], datasets=["toy"], shots=[1],
                                   seeds=[42], methods=["zero_shot", "tip_adapter", "prolip"], device="cpu",
                                   run_config=_fast_config())
    df = pd.read_csv(paths["main_results"])
    assert len(df) == 3 and not df.isna().any().any()
    assert len(pd.read_csv(paths["significance"])) == 2


# ---------------------------------------------------------------- G08: Holm, summaries, provenance
def test_default_protocol_uses_five_seeds():
    import inspect

    import yaml

    assert tuple(runner.DEFAULT_SEEDS) == (42, 123, 456, 789, 1024)
    assert inspect.signature(runner.run_experiments).parameters["seeds"].default == runner.DEFAULT_SEEDS
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    assert cfg["seeds"] == [42, 123, 456, 789, 1024]


def test_git_commit_provenance(run_dir):
    commit = runner.get_git_commit()
    assert isinstance(commit, str) and commit
    out = run_dir["out"]
    for name in ("main_results.csv", "main_summary.csv", "significance.csv",
                 "significance_summary.csv", "global_wilcoxon.csv"):
        df = pd.read_csv(out / name, dtype={"git_commit": str})
        assert "git_commit" in df.columns, name
        assert (df["git_commit"] == commit).all(), name
    meta = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["git_commit"] == commit
    assert meta["invocations"] and meta["invocations"][0]["seeds"] == SEEDS


def test_git_commit_unknown_without_repo(tmp_path):
    assert runner.get_git_commit(tmp_path) == "unknown"


def test_p_holm_per_family(run_dir):
    sig = pd.read_csv(run_dir["out"] / "significance.csv")
    assert sig["p_holm"].between(0, 1).all()
    assert (sig["p_holm"] >= sig["p_value"] - 1e-12).all()
    for _, g in sig.groupby(runner.RUN_KEY):
        assert len(g) == len(runner.METHODS) - 1  # family = ProLIP vs all 5 baselines
        expected = runner.holm_bonferroni(g["p_value"].to_numpy())
        np.testing.assert_allclose(g["p_holm"].to_numpy(), expected)


def test_significance_summary(run_dir):
    summ = pd.read_csv(run_dir["out"] / "significance_summary.csv")
    assert list(summ.columns) == runner.SIG_SUMMARY_COLUMNS
    assert len(summ) == 2 * len(SHOTS) * (len(runner.METHODS) - 1)
    assert (summ["n_seeds"] == len(SEEDS)).all()
    assert (summ["n_seeds_sig"] <= summ["n_seeds"]).all()
    assert (summ["all_seeds_sig"] == (summ["n_seeds_sig"] == summ["n_seeds"])).all()
    assert (summ["n_seeds_sig_prolip_better"] <= summ["n_seeds_sig"]).all()
    sig = pd.read_csv(run_dir["out"] / "significance.csv")
    row = summ.iloc[0]
    g = sig[(sig["model"] == row["model"]) & (sig["shot"] == row["shot"]) & (sig["method_b"] == row["method_b"])]
    assert row["n_seeds_sig"] == int((g["p_holm"] < 0.05).sum())


def test_significance_summary_all_seeds_rule():
    rows = []
    for seed, p in zip([42, 123, 456, 789, 1024], [0.001, 0.002, 0.003, 0.004, 0.2]):
        for other, acc in (("zero_shot", 0.5), ("linear_probe", 0.6)):
            rows.append({"model": "m", "dataset": "d", "shot": 4, "seed": seed, "method_a": "prolip",
                         "method_b": other, "p_value": p if other == "zero_shot" else 1e-6,
                         "acc_prolip": 0.7, "acc_other": acc})
    sig = runner.add_holm_column(pd.DataFrame(rows))
    summ = runner.significance_summary(sig).set_index("method_b")
    assert summ.loc["zero_shot", "n_seeds_sig"] == 4 and not summ.loc["zero_shot", "all_seeds_sig"]
    assert summ.loc["linear_probe", "n_seeds_sig"] == 5 and summ.loc["linear_probe", "all_seeds_sig"]
    assert summ.loc["linear_probe", "all_seeds_sig_prolip_better"]


def test_global_wilcoxon_csv(run_dir):
    gw = pd.read_csv(run_dir["out"] / "global_wilcoxon.csv")
    assert set(gw["method_b"]) == set(runner.METHODS) - {"prolip"}
    assert (gw["method_a"] == "prolip").all()
    # 2 models x 1 dataset x 2 shots = 4 configurations (18 on the real grid).
    assert (gw["n_configs"] == 2 * len(SHOTS)).all()
    for col in ("mean_diff", "wilcoxon_pvalue", "t_pvalue"):
        assert col in gw.columns
    res = pd.read_csv(run_dir["out"] / "main_results.csv")
    means = res.groupby(["model", "dataset", "shot", "method"])["top1_acc"].mean().unstack("method")
    row = gw.set_index("method_b").loc["zero_shot"]
    assert row["mean_diff"] == pytest.approx((means["prolip"] - means["zero_shot"]).mean())


def test_old_csv_without_new_columns_is_kept(run_dir, tmp_path):
    """Pre-G08 CSVs (no git_commit / p_holm) must be upgraded, not silently discarded."""
    out = tmp_path / "old"
    out.mkdir()
    res = pd.read_csv(run_dir["out"] / "main_results.csv").drop(columns=["git_commit"])
    sig = pd.read_csv(run_dir["out"] / "significance.csv").drop(columns=["git_commit", "p_holm"])
    res.to_csv(out / "main_results.csv", index=False)
    sig.to_csv(out / "significance.csv", index=False)
    upgraded = runner._read_csv(out / "main_results.csv", runner.RESULT_COLUMNS)
    assert len(upgraded) == len(res) and (upgraded["git_commit"] == "unknown").all()
    up_sig = runner._read_csv(out / "significance.csv", runner.SIGNIFICANCE_COLUMNS)
    assert len(up_sig) == len(sig)
    paths = runner.write_outputs(upgraded, up_sig, out, "abc1234")
    sig2 = pd.read_csv(paths["significance"])
    assert not sig2["p_holm"].isna().any()
