"""Main experiment runner on cached features (no images, no backbone forward passes).

Usage (from the repo root)::

    python scripts/run_experiments.py                       # everything in configs/default.yaml
    python scripts/run_experiments.py --models clip_vit_b16 --datasets eurosat --shots 1 4 \
        --seeds 42 --methods zero_shot prolip --skip-existing

For every ``(model, dataset, shot, seed)`` the few-shot split is drawn with
``make_few_shot_splits(labels, shots=K, seed=seed, test_indices=cache["test_indices"])``.
All hyperparameters (Linear Probe ``C``, Tip-Adapter(-F) ``alpha/beta``, CLIP-Adapter
``residual_ratio/lr``, ProLIP ``lam/lr``) are selected on the **validation split only**;
test features are used exclusively for the final evaluation. Every method receives the
same head, ``ZeroShotClassifier.head_from_projector(cache["projector"])`` (real CLIP scale
~100; SigLIP scale ~110 plus its scalar bias).

Outputs (``--output-dir``, default ``results/``):

* ``main_results.csv`` -- one row per (model, dataset, method, shot, seed).
* ``main_summary.csv`` -- mean / std / 95 % CI over seeds per (model, dataset, method, shot).
* ``significance.csv`` -- McNemar test ProLIP vs every other method per (model, dataset, shot, seed),
  with ``p_holm``: Holm-Bonferroni adjusted p-value within that (model, dataset, shot, seed) family
  (ProLIP vs all baselines).
* ``significance_summary.csv`` -- per (model, dataset, shot, baseline): ``n_seeds``, ``n_seeds_sig``
  (seeds with ``p_holm < 0.05``), ``all_seeds_sig`` (significant on every seed; the primary
  significance claim) and the same counts restricted to seeds where ProLIP is the better method.
* ``global_wilcoxon.csv`` -- secondary cross-configuration test: seed-mean top-1 accuracy of ProLIP vs
  each baseline paired over the (model x dataset x shot) configurations (18 in the full grid);
  Wilcoxon signed-rank + paired t-test, Holm-adjusted over baselines.
* ``run_metadata.json`` -- provenance: ``git_commit`` and the settings of every invocation.
* ``predictions/{model}_{dataset}_shot{K}_seed{S}.npz`` -- ``y_true``, ``test_indices`` and
  ``pred_{method}`` for every method.

Every CSV carries a ``git_commit`` column (short hash of the code that produced the row, or
``"unknown"`` outside a git checkout). All CSVs are rewritten after every (model, dataset, shot, seed) so an interrupted
(e.g. Colab) session loses at most one run. Rows already in ``main_results.csv`` for
configurations that are not re-run are kept; with ``--skip-existing`` a configuration whose
rows and ``.npz`` already cover the requested methods is not recomputed.

Timing columns: ``train_time_sec`` is the fit time reported by the method (for Linear
Probe and Tip-Adapter(-F) this includes their internal validation sweep; for CLIP-Adapter
and ProLIP it is the selected configuration's single fit), ``search_time_sec`` is the
wall-clock time of the whole fit including every hyperparameter candidate.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from src.data.splits import make_few_shot_splits  # noqa: E402
from src.evaluation.metrics import compute_classification_metrics, measure_inference_latency  # noqa: E402
from src.evaluation.stats import (  # noqa: E402
    aggregate_experiment_table,
    global_wilcoxon,
    holm_bonferroni,
    mcnemar_test,
)
from src.methods.clip_adapter import select_best_clip_adapter  # noqa: E402
from src.methods.linear_probe import DEFAULT_C_GRID, LinearProbeClassifier  # noqa: E402
from src.methods.prolip import ProLIPConfig, select_best_prolip  # noqa: E402
from src.methods.tip_adapter import DEFAULT_BETA_GRID, TipAdapterClassifier, TipAdapterFClassifier  # noqa: E402
from src.methods.zero_shot import ZeroShotClassifier  # noqa: E402
from src.utils.io import ensure_dir, load_yaml  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

METHODS: Tuple[str, ...] = ("zero_shot", "linear_probe", "tip_adapter", "tip_adapter_f", "clip_adapter", "prolip")
REFERENCE_METHOD = "prolip"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 123, 456, 789, 1024)
DEFAULT_SHOTS: Tuple[int, ...] = (1, 4, 16)
ALPHA = 0.05  # family-wise significance level (Holm-Bonferroni)
RUN_KEY = ["model", "dataset", "shot", "seed"]
RESULT_COLUMNS = [
    "model", "dataset", "method", "shot", "seed",
    "top1_acc", "macro_f1", "macro_precision", "macro_recall",
    "train_time_sec", "search_time_sec", "infer_ms_per_sample", "trainable_params",
    "best_hparams_json", "git_commit",
]
SUMMARY_METRICS = [
    "top1_acc", "macro_f1", "macro_precision", "macro_recall",
    "train_time_sec", "search_time_sec", "infer_ms_per_sample", "trainable_params",
]
SIGNIFICANCE_COLUMNS = [
    "model", "dataset", "shot", "seed", "method_a", "method_b",
    "n01", "n10", "n_discordant", "statistic", "p_value", "test", "acc_prolip", "acc_other",
    "p_holm", "git_commit",
]
SIG_SUMMARY_KEY = ["model", "dataset", "shot", "method_a", "method_b"]
SIG_SUMMARY_COLUMNS = SIG_SUMMARY_KEY + [
    "n_seeds", "n_seeds_sig", "all_seeds_sig", "n_seeds_sig_prolip_better", "all_seeds_sig_prolip_better",
    "mean_acc_diff", "max_p_holm", "git_commit",
]
# Columns added after the first Colab runs: tolerated as missing when reading older CSVs.
OPTIONAL_COLUMNS = {"git_commit": "unknown", "p_holm": float("nan")}


def get_git_commit(repo: Path = ROOT) -> str:
    """Short hash of ``HEAD`` (``git rev-parse --short HEAD``) or ``"unknown"`` without git."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo), capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class RunConfig:
    """Validation grids and fixed training settings of every method."""

    lp_c_grid: Sequence[float] = DEFAULT_C_GRID
    tip_alpha_grid: Sequence[float] = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0)
    tip_beta_grid: Sequence[float] = DEFAULT_BETA_GRID
    tipf_epochs: int = 20
    tipf_lr: float = 1e-3
    tipf_batch_size: int = 256
    ca_residual_ratios: Sequence[float] = (0.2, 0.4, 0.6, 0.8)
    ca_lrs: Sequence[float] = (1e-3, 1e-4)
    ca_epochs: int = 50
    ca_batch_size: int = 32
    ca_reduction: int = 4
    prolip_lam_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 50.0)
    prolip_lr_grid: Sequence[float] = (1e-4, 5e-4, 1e-3)
    prolip_epochs: int = 300
    latency_warmup: int = 1
    latency_repeats: int = 3


# ---------------------------------------------------------------- cache
def resolve_device(device: str = "auto") -> str:
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def cache_path(cache_dir: Path, model: str, dataset: str) -> Path:
    return Path(cache_dir) / f"{model}_{dataset}.pt"


def load_feature_cache(path: Path) -> dict:
    """Load a ``scripts/extract_features.py`` cache and flatten the pool features."""
    cache = torch.load(path, map_location="cpu", weights_only=False)
    if "test_indices" not in cache or "pool" not in cache.get("splits", {}):
        raise ValueError(f"{path}: not a pool cache (re-run scripts/extract_features.py).")
    pool = cache["splits"]["pool"]
    return {
        "pre": pool["pre"].float(),
        "post": pool["post"].float(),
        "residual": pool["residual"].float() if pool.get("residual") is not None else None,
        "labels": pool["labels"].long(),
        "test_indices": [int(i) for i in torch.as_tensor(cache["test_indices"]).tolist()],
        "text": cache["text"].float(),
        "projector": cache["projector"],
        "class_names": list(cache["class_names"]),
    }


# ---------------------------------------------------------------- methods
@dataclass
class MethodResult:
    y_pred: np.ndarray
    train_time_sec: float
    search_time_sec: float
    infer_ms_per_sample: float
    trainable_params: int
    hparams: Dict[str, Any]


def _subset(x: Optional[torch.Tensor], idx: torch.Tensor) -> Optional[torch.Tensor]:
    return None if x is None else x[idx]


def _latency(fn, n: int, rc: RunConfig) -> float:
    return measure_inference_latency(fn, n, warmup=rc.latency_warmup, repeats=rc.latency_repeats)["ms_per_sample"]


def run_method(method: str, data: dict, split, head: dict, rc: RunConfig, device: str, seed: int) -> MethodResult:
    """Fit ``method`` on train (selecting hparams on val) and predict the test split."""
    tr, va, te = (torch.as_tensor(s, dtype=torch.long) for s in (split.train, split.val, split.test))
    y_tr, y_va = data["labels"][tr], data["labels"][va]
    post_tr, post_va, post_te = data["post"][tr], data["post"][va], data["post"][te]
    text = data["text"]
    scale, bias = head["logit_scale"], head["logit_bias"]
    n_test = len(te)
    set_seed(seed)
    t0 = time.perf_counter()

    if method == "zero_shot":
        clf = ZeroShotClassifier()
        predict = lambda: clf.predict_logits(post_te, text, scale, bias)  # noqa: E731
        train_time, params, hp = 0.0, 0, {}
    elif method == "linear_probe":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LinearProbeClassifier().fit(post_tr, y_tr, post_va, y_va, c_grid=rc.lp_c_grid, seed=seed,
                                              num_classes=text.shape[0])
        predict = lambda: clf.predict_logits(post_te)  # noqa: E731
        train_time, params = clf.train_time_sec, clf.trainable_params
        hp = {"C": clf.best_c, "n_convergence_warnings": clf.n_convergence_warnings}
    elif method in ("tip_adapter", "tip_adapter_f"):
        if method == "tip_adapter":
            clf = TipAdapterClassifier(device=device)
        else:
            clf = TipAdapterFClassifier(epochs=rc.tipf_epochs, lr=rc.tipf_lr, batch_size=rc.tipf_batch_size,
                                        seed=seed, device=device)
        clf.fit(post_tr, y_tr, text, scale, bias, post_val=post_va, y_val=y_va,
                alpha_grid=rc.tip_alpha_grid, beta_grid=rc.tip_beta_grid)
        predict = lambda: clf.predict_logits(post_te)  # noqa: E731
        train_time, params = clf.train_time_sec, clf.trainable_params
        hp = {"alpha": clf.best_alpha, "beta": clf.best_beta, "val_acc": clf.val_accuracy}
        if method == "tip_adapter_f":
            hp.update(epochs=rc.tipf_epochs, lr=rc.tipf_lr)
    elif method == "clip_adapter":
        clf = select_best_clip_adapter(post_tr, y_tr, text, post_va, y_va, scale, bias,
                                       residual_ratios=rc.ca_residual_ratios, lrs=rc.ca_lrs,
                                       reduction=rc.ca_reduction, epochs=rc.ca_epochs,
                                       batch_size=rc.ca_batch_size, seed=seed, device=device)
        predict = lambda: clf.predict_logits(post_te)  # noqa: E731
        train_time, params = clf.train_time_sec, clf.trainable_params
        hp = {"residual_ratio": clf.best_residual_ratio, "lr": clf.best_lr, "val_acc": clf.val_accuracy,
              "epochs": rc.ca_epochs}
    elif method == "prolip":
        proj = data["projector"]
        res = data["residual"]
        base = ProLIPConfig(epochs=rc.prolip_epochs, seed=seed, device=device)
        clf, cfg, _ = select_best_prolip(
            data["pre"][tr], y_tr, data["pre"][va], y_va, text, proj["W0"],
            b0=proj["b0"] if res is not None else None,
            residual_train=_subset(res, tr), residual_val=_subset(res, va),
            logit_scale=scale, logit_bias=bias,
            lam_grid=rc.prolip_lam_grid, lr_grid=rc.prolip_lr_grid, base_config=base,
        )
        pre_te, res_te = data["pre"][te], _subset(res, te)
        predict = lambda: clf.predict_logits(pre_te, res_te)  # noqa: E731
        train_time, params = clf.train_time_sec, clf.trainable_params
        hp = {"lam": cfg.lam, "lr": cfg.lr, "val_acc": clf.val_acc, "epochs": cfg.epochs,
              "weight_shift": clf.weight_shift()}
    else:
        raise KeyError(f"Unknown method {method!r}; choose from {METHODS}.")

    search_time = time.perf_counter() - t0 if method != "zero_shot" else 0.0
    y_pred = predict().argmax(dim=-1).cpu().numpy().astype(np.int64)
    return MethodResult(
        y_pred=y_pred,
        train_time_sec=float(train_time),
        search_time_sec=float(search_time),
        infer_ms_per_sample=float(_latency(predict, n_test, rc)),
        trainable_params=int(params),
        hparams=hp,
    )


# ---------------------------------------------------------------- one run
def significance_rows(key: Dict[str, Any], y_true: np.ndarray, preds: Dict[str, np.ndarray],
                      git_commit: str = "unknown") -> List[dict]:
    """McNemar test of ProLIP against every other method on the same test set.

    ``p_holm`` is filled in by :func:`add_holm_column` (it depends on the whole family).
    """
    if REFERENCE_METHOD not in preds:
        return []
    rows = []
    for other, pred in preds.items():
        if other == REFERENCE_METHOD:
            continue
        r = mcnemar_test(y_true, preds[REFERENCE_METHOD], pred)
        rows.append({**key, "method_a": REFERENCE_METHOD, "method_b": other,
                     "n01": r["n01"], "n10": r["n10"], "n_discordant": r["n_discordant"],
                     "statistic": r["statistic"], "p_value": r["p_value"], "test": r["method"],
                     "acc_prolip": r["acc_a"], "acc_other": r["acc_b"], "p_holm": float("nan"),
                     "git_commit": git_commit})
    return rows


def run_single(data: dict, model: str, dataset: str, shot: int, seed: int, methods: Sequence[str],
               rc: RunConfig, device: str, git_commit: str = "unknown") -> Tuple[List[dict], Dict[str, np.ndarray], np.ndarray, List[int]]:
    """Run all ``methods`` for one (model, dataset, shot, seed)."""
    split = make_few_shot_splits(data["labels"].tolist(), shots=shot, seed=seed, test_indices=data["test_indices"])
    head = ZeroShotClassifier.head_from_projector(data["projector"])
    num_classes = data["text"].shape[0]
    y_true = data["labels"][torch.as_tensor(split.test, dtype=torch.long)].numpy().astype(np.int64)

    rows, preds = [], {}
    for method in methods:
        res = run_method(method, data, split, head, rc, device, seed)
        m = compute_classification_metrics(y_true, res.y_pred, num_classes=num_classes)
        preds[method] = res.y_pred
        rows.append({
            "model": model, "dataset": dataset, "method": method, "shot": int(shot), "seed": int(seed),
            "top1_acc": m["top1_acc"], "macro_f1": m["macro_f1"],
            "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
            "train_time_sec": res.train_time_sec, "search_time_sec": res.search_time_sec,
            "infer_ms_per_sample": res.infer_ms_per_sample, "trainable_params": res.trainable_params,
            "best_hparams_json": json.dumps(res.hparams, sort_keys=True),
            "git_commit": git_commit,
        })
        print(f"  {model}/{dataset} K={shot} seed={seed} {method:<13} acc={m['top1_acc']:.4f} "
              f"f1={m['macro_f1']:.4f} ({res.search_time_sec:.1f}s) {res.hparams}", flush=True)
    return rows, preds, y_true, list(split.test)


# ---------------------------------------------------------------- outputs
def prediction_path(output_dir: Path, model: str, dataset: str, shot: int, seed: int) -> Path:
    return Path(output_dir) / "predictions" / f"{model}_{dataset}_shot{shot}_seed{seed}.npz"


def _read_csv(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Read an existing output CSV; older files lacking only ``OPTIONAL_COLUMNS`` are upgraded."""
    if path.exists():
        df = pd.read_csv(path)
        missing = [c for c in columns if c not in df.columns]
        if all(c in OPTIONAL_COLUMNS for c in missing):
            for c in missing:
                df[c] = OPTIONAL_COLUMNS[c]
            return df[list(columns)]
    return pd.DataFrame(columns=list(columns))


def _replace_run(df: pd.DataFrame, new_rows: List[dict], key: Dict[str, Any], columns: Sequence[str]) -> pd.DataFrame:
    """Drop the rows of ``key`` from ``df`` (only methods present in ``new_rows``) and append ``new_rows``."""
    if len(df):
        mask = np.ones(len(df), dtype=bool)
        for k, v in key.items():
            mask &= (df[k].astype(str) == str(v)).to_numpy()
        if "method" in df.columns and new_rows and "method" in new_rows[0]:
            mask &= df["method"].isin({r["method"] for r in new_rows}).to_numpy()
        df = df[~mask]
    new = pd.DataFrame(new_rows, columns=list(columns))
    return new if not len(df) else pd.concat([df, new], ignore_index=True)


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def add_holm_column(significance: pd.DataFrame, family_key: Sequence[str] = RUN_KEY) -> pd.DataFrame:
    """Holm-Bonferroni ``p_holm`` within every (model, dataset, shot, seed) family (ProLIP vs all baselines)."""
    sig = significance.copy()
    if not len(sig):
        return sig
    sig["p_holm"] = np.nan
    for _, idx in sig.groupby(list(family_key), sort=False).groups.items():
        sig.loc[idx, "p_holm"] = holm_bonferroni(pd.to_numeric(sig.loc[idx, "p_value"]).to_numpy())
    return sig


def significance_summary(significance: pd.DataFrame, alpha: float = ALPHA,
                         git_commit: str = "unknown") -> pd.DataFrame:
    """Per (model, dataset, shot, baseline): on how many seeds ProLIP differs significantly (``p_holm < alpha``).

    ``all_seeds_sig`` is the primary significance criterion: the difference must survive the Holm
    correction on every seed. The ``*_prolip_better`` columns additionally require ProLIP to have the
    higher test accuracy on that seed.
    """
    if not len(significance):
        return pd.DataFrame(columns=SIG_SUMMARY_COLUMNS)
    rows = []
    for key, g in significance.groupby(SIG_SUMMARY_KEY, sort=True):
        p = pd.to_numeric(g["p_holm"], errors="coerce")
        sig = (p < alpha).to_numpy()
        better = (pd.to_numeric(g["acc_prolip"]) > pd.to_numeric(g["acc_other"])).to_numpy()
        n = int(len(g))
        rows.append({
            **dict(zip(SIG_SUMMARY_KEY, key)),
            "n_seeds": n,
            "n_seeds_sig": int(sig.sum()),
            "all_seeds_sig": bool(n > 0 and sig.all()),
            "n_seeds_sig_prolip_better": int((sig & better).sum()),
            "all_seeds_sig_prolip_better": bool(n > 0 and (sig & better).all()),
            "mean_acc_diff": float((pd.to_numeric(g["acc_prolip"]) - pd.to_numeric(g["acc_other"])).mean()),
            "max_p_holm": float(p.max()),
            "git_commit": git_commit,
        })
    return pd.DataFrame(rows, columns=SIG_SUMMARY_COLUMNS)


def write_outputs(results: pd.DataFrame, significance: pd.DataFrame, output_dir: Path,
                  git_commit: Optional[str] = None) -> Dict[str, Path]:
    output_dir = ensure_dir(output_dir)
    git_commit = git_commit or get_git_commit()
    results = results.sort_values(["model", "dataset", "method", "shot", "seed"]).reset_index(drop=True)
    paths = {
        "main_results": output_dir / "main_results.csv",
        "main_summary": output_dir / "main_summary.csv",
        "significance": output_dir / "significance.csv",
        "significance_summary": output_dir / "significance_summary.csv",
        "global_wilcoxon": output_dir / "global_wilcoxon.csv",
    }
    _atomic_to_csv(results, paths["main_results"])
    summary = aggregate_experiment_table(results, ["model", "dataset", "method", "shot"], SUMMARY_METRICS) \
        if len(results) else pd.DataFrame()
    if len(summary):
        summary["git_commit"] = git_commit
    _atomic_to_csv(summary, paths["main_summary"])
    if len(significance):
        significance = add_holm_column(significance)
        significance = significance.sort_values(RUN_KEY + ["method_b"]).reset_index(drop=True)
    _atomic_to_csv(significance, paths["significance"])
    _atomic_to_csv(significance_summary(significance, git_commit=git_commit), paths["significance_summary"])
    gw = global_wilcoxon(results, REFERENCE_METHOD, config_cols=["model", "dataset", "shot"],
                         metric="top1_acc") if len(results) else pd.DataFrame()
    if len(gw):
        gw["git_commit"] = git_commit
    _atomic_to_csv(gw, paths["global_wilcoxon"])
    return paths


def write_run_metadata(output_dir: Path, info: Dict[str, Any]) -> Path:
    """Append this invocation's provenance to ``run_metadata.json`` (``git_commit`` = latest)."""
    path = Path(output_dir) / "run_metadata.json"
    meta: Dict[str, Any] = {}
    if path.exists():
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    invocations = list(meta.get("invocations", []))
    invocations.append(info)
    meta = {"git_commit": info["git_commit"], "invocations": invocations}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def _already_done(results: pd.DataFrame, output_dir: Path, key: Dict[str, Any], methods: Sequence[str]) -> bool:
    npz = prediction_path(output_dir, key["model"], key["dataset"], key["shot"], key["seed"])
    if not npz.exists() or not len(results):
        return False
    mask = np.ones(len(results), dtype=bool)
    for k, v in key.items():
        mask &= (results[k].astype(str) == str(v)).to_numpy()
    if not set(methods) <= set(results.loc[mask, "method"]):
        return False
    with np.load(npz) as f:
        return all(f"pred_{m}" in f.files for m in methods)


# ---------------------------------------------------------------- driver
def run_experiments(
    cache_dir: Path,
    output_dir: Path,
    models: Sequence[str],
    datasets: Sequence[str],
    shots: Sequence[int] = DEFAULT_SHOTS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    methods: Sequence[str] = METHODS,
    device: str = "auto",
    skip_existing: bool = False,
    run_config: Optional[RunConfig] = None,
) -> Dict[str, Path]:
    """Run the full grid and write all outputs; returns the paths of the output CSVs."""
    rc = run_config or RunConfig()
    device = resolve_device(device)
    methods = list(methods)
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise KeyError(f"Unknown methods {unknown}; choose from {METHODS}.")
    output_dir = ensure_dir(output_dir)
    ensure_dir(output_dir / "predictions")

    git_commit = get_git_commit()
    write_run_metadata(output_dir, {
        "git_commit": git_commit,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "models": list(models), "datasets": list(datasets), "shots": [int(s) for s in shots],
        "seeds": [int(s) for s in seeds], "methods": methods, "device": device,
        "skip_existing": bool(skip_existing), "alpha": ALPHA, "run_config": asdict(rc),
    })
    results = _read_csv(output_dir / "main_results.csv", RESULT_COLUMNS)
    significance = _read_csv(output_dir / "significance.csv", SIGNIFICANCE_COLUMNS)
    paths = write_outputs(results, significance, output_dir, git_commit)
    print(f"[run] git_commit={git_commit} device={device} methods={methods} shots={list(shots)} seeds={list(seeds)}")

    for model in models:
        for dataset in datasets:
            path = cache_path(cache_dir, model, dataset)
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; run scripts/extract_features.py first.")
            data = load_feature_cache(path)
            t_md = time.perf_counter()
            for shot in shots:
                for seed in seeds:
                    key = {"model": model, "dataset": dataset, "shot": int(shot), "seed": int(seed)}
                    if skip_existing and _already_done(results, output_dir, key, methods):
                        print(f"  skip existing {key}")
                        continue
                    rows, preds, y_true, test_idx = run_single(data, model, dataset, int(shot), int(seed),
                                                               methods, rc, device, git_commit)
                    npz_path = prediction_path(output_dir, model, dataset, int(shot), int(seed))
                    all_preds = {}  # keep predictions of methods not re-run in this call
                    if npz_path.exists():
                        with np.load(npz_path) as f:
                            all_preds = {k[len("pred_"):]: f[k] for k in f.files if k.startswith("pred_")}
                    all_preds.update(preds)
                    np.savez_compressed(npz_path, y_true=y_true, test_indices=np.asarray(test_idx, dtype=np.int64),
                                        **{f"pred_{m}": p for m, p in all_preds.items()})
                    results = _replace_run(results, rows, key, RESULT_COLUMNS)
                    significance = _replace_run(significance,
                                                significance_rows(key, y_true, all_preds, git_commit),
                                                key, SIGNIFICANCE_COLUMNS)
                    paths = write_outputs(results, significance, output_dir, git_commit)  # flush every run
            print(f"[run] {model}/{dataset} done in {time.perf_counter() - t_md:.1f}s -> {paths['main_results']}")
            del data
    return paths


# ---------------------------------------------------------------- CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--cache-dir", default=None, help="defaults to paths.cache_dir in the config")
    p.add_argument("--output-dir", default=None, help="defaults to paths.results_dir in the config")
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--datasets", nargs="+", default=["all"])
    p.add_argument("--shots", nargs="+", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--methods", nargs="+", default=["all"], help=f"'all' or any of {METHODS}")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args(argv)


def _resolve(path: str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main(argv=None) -> Dict[str, Path]:
    args = parse_args(argv)
    cfg = load_yaml(args.config)
    models = list(cfg["models"]) if args.models == ["all"] else args.models
    datasets = list(cfg["datasets"]) if args.datasets == ["all"] else args.datasets
    methods = list(METHODS) if args.methods == ["all"] else args.methods
    return run_experiments(
        cache_dir=_resolve(args.cache_dir or cfg["paths"]["cache_dir"]),
        output_dir=_resolve(args.output_dir or cfg["paths"]["results_dir"]),
        models=models,
        datasets=datasets,
        shots=args.shots or cfg.get("shots", list(DEFAULT_SHOTS)),
        seeds=args.seeds or cfg.get("seeds", list(DEFAULT_SEEDS)),
        methods=methods,
        device=args.device,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
