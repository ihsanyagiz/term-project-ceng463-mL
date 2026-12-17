"""Paper figures (vector PDF + 300 DPI PNG) and LaTeX ``booktabs`` tables from ``results/``.

Usage (from the repo root)::

    python scripts/generate_plots.py
    python scripts/generate_plots.py --results-dir results --output-dir paper/figures \
        --tables-dir paper/tables --dpi 300 --formats pdf png

Inputs (every one is optional; a missing/invalid input prints a warning and only the
figures/tables that need it are skipped):

* ``{results}/main_results.csv``   -- ``scripts/run_experiments.py`` (one row per seed)
* ``{results}/main_summary.csv``   -- ``scripts/run_experiments.py`` (``*_mean/_std/_ci95``);
  re-aggregated from ``main_results.csv`` if absent
* ``{results}/significance.csv``   -- McNemar ProLIP vs. other (per seed); optional ``p_holm``
* ``{results}/global_wilcoxon.csv`` -- optional, rendered verbatim as a second table
* ``{ablations}/prolip_lambda_ablation.csv``, ``clip_adapter_sensitivity.csv``,
  ``tip_adapter_sensitivity.csv``, ``confusion_*.npy``, ``error_analysis.json``
  -- ``scripts/run_ablations.py``

Figures (``--output-dir``): ``fig_shot_scaling`` (+ ``_clip`` / ``_siglip``),
``fig_prolip_lambda``, ``fig_adapter_sensitivity``, ``fig_backbone_comparison``,
``fig_efficiency_tradeoff``, ``fig_confusion_eurosat`` (+ one per model).

Tables (``--tables-dir``): ``tab_main_results.tex`` (mean +- std), ``tab_ci95_appendix.tex``
(mean +- 95 % t-CI half-width), ``tab_efficiency.tex``, ``tab_significance.tex``.

Accuracies are stored as fractions by the runners and shown in percent. Nothing is
invented: every number in a figure or table comes from the input files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # headless: never open a GUI window

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.stats import aggregate_experiment_table, aggregate_seed_runs  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# --------------------------------------------------------------------------- constants
MODELS: Tuple[str, ...] = ("clip_vit_b16", "siglip_vit_b16")
DATASETS: Tuple[str, ...] = ("eurosat", "dtd", "flowers102")
METHODS: Tuple[str, ...] = ("zero_shot", "linear_probe", "tip_adapter", "tip_adapter_f", "clip_adapter", "prolip")
FEW_SHOT_METHODS: Tuple[str, ...] = METHODS[1:]
SHOTS: Tuple[int, ...] = (1, 4, 16)

MODEL_LABELS = {"clip_vit_b16": "CLIP ViT-B/16", "siglip_vit_b16": "SigLIP ViT-B/16"}
MODEL_SHORT = {"clip_vit_b16": "clip", "siglip_vit_b16": "siglip"}
DATASET_LABELS = {"eurosat": "EuroSAT", "dtd": "DTD", "flowers102": "Flowers102"}
METHOD_LABELS = {
    "zero_shot": "Zero-Shot",
    "linear_probe": "Linear Probe",
    "tip_adapter": "Tip-Adapter",
    "tip_adapter_f": "Tip-Adapter-F",
    "clip_adapter": "CLIP-Adapter",
    "prolip": "ProLIP",
}

# Okabe-Ito (colour-blind safe). Black is reserved for the Zero-Shot reference line;
# light hues (sky blue, orange) always come with a distinct marker + legend entry.
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
METHOD_COLORS = {
    "zero_shot": OKABE_ITO["black"],
    "linear_probe": OKABE_ITO["sky"],
    "tip_adapter": OKABE_ITO["green"],
    "tip_adapter_f": OKABE_ITO["blue"],
    "clip_adapter": OKABE_ITO["orange"],
    "prolip": OKABE_ITO["vermillion"],
}
METHOD_MARKERS = {"zero_shot": "P", "linear_probe": "s", "tip_adapter": "^", "tip_adapter_f": "v",
                  "clip_adapter": "D", "prolip": "o"}
MODEL_COLORS = {"clip_vit_b16": OKABE_ITO["blue"], "siglip_vit_b16": OKABE_ITO["orange"]}
MODEL_MARKERS = {"clip_vit_b16": "o", "siglip_vit_b16": "s"}
DATASET_COLORS = {"eurosat": OKABE_ITO["blue"], "dtd": OKABE_ITO["green"], "flowers102": OKABE_ITO["purple"]}
DATASET_MARKERS = {"eurosat": "o", "dtd": "s", "flowers102": "^"}
GRID_COLOR = "#D9D9D9"

# LNCS: text width ~12.2 cm (4.8 in); body text 10 pt -> figure text 7-8 pt.
LNCS_TEXT_WIDTH_IN = 12.2 / 2.54

FIGURE_NAMES: Tuple[str, ...] = (
    "fig_shot_scaling", "fig_prolip_lambda", "fig_adapter_sensitivity",
    "fig_backbone_comparison", "fig_efficiency_tradeoff", "fig_confusion_eurosat",
)
TABLE_NAMES: Tuple[str, ...] = ("tab_main_results", "tab_ci95_appendix", "tab_efficiency", "tab_significance")


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#444444",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2,
        "pdf.fonttype": 42,  # embed TrueType -> editable/searchable text in the PDF
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def warn(msg: str) -> None:
    print(f"[generate_plots] WARNING: {msg}", flush=True)


# --------------------------------------------------------------------------- loading
def _read_csv(path: Path, required: Sequence[str] = ()) -> Optional[pd.DataFrame]:
    if not path.exists():
        warn(f"missing input {path}")
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # empty / malformed file
        warn(f"could not read {path}: {exc}")
        return None
    missing = [c for c in required if c not in df.columns]
    if missing:
        warn(f"{path} lacks columns {missing}")
        return None
    if not len(df):
        warn(f"{path} is empty")
        return None
    return df


def acc_scale(values) -> float:
    """100 if accuracies are fractions in [0, 1], else 1 (already percent)."""
    v = pd.to_numeric(pd.Series(np.asarray(values, dtype=float).ravel()), errors="coerce").dropna()
    return 100.0 if len(v) == 0 or float(v.abs().max()) <= 1.0 + 1e-9 else 1.0


def load_summary(results: Optional[pd.DataFrame], summary_path: Path) -> Optional[pd.DataFrame]:
    """``main_summary.csv`` or, if absent, the same aggregation of ``main_results.csv``."""
    req = ["model", "dataset", "method", "shot", "top1_acc_mean", "top1_acc_std", "top1_acc_ci95"]
    summary = _read_csv(summary_path, req)
    if summary is None and results is not None:
        metrics = [c for c in ("top1_acc", "macro_f1", "train_time_sec", "search_time_sec",
                               "infer_ms_per_sample", "trainable_params") if c in results.columns]
        summary = aggregate_experiment_table(results, ["model", "dataset", "method", "shot"], metrics)
        print("[generate_plots] main_summary.csv re-aggregated from main_results.csv")
    if summary is not None:
        summary = summary.copy()
        summary["shot"] = summary["shot"].astype(int)
    return summary


def ordered(values: Sequence[str], canonical: Sequence[str]) -> List[str]:
    """Canonical order first, then any unknown values (sorted)."""
    vals = set(map(str, values))
    return [v for v in canonical if v in vals] + sorted(vals - set(canonical))


# --------------------------------------------------------------------------- figure helpers
def save_figure(fig, out_dir: Path, name: str, formats: Sequence[str], dpi: int) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, format=fmt, dpi=dpi)
        paths.append(p)
    plt.close(fig)
    return paths


def _legend_below(fig, handles, labels, ncol: int) -> None:
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.8, columnspacing=1.2)


def _dedupe_legend(axes) -> Tuple[list, list]:
    seen: Dict[str, object] = {}
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    return list(seen.values()), list(seen.keys())


# --------------------------------------------------------------------------- 1. shot scaling
def _shot_scaling_axes(axes_row, summary: pd.DataFrame, model: str, datasets: Sequence[str], scale: float,
                       show_ylabel: bool = True) -> None:
    sub_m = summary[summary["model"] == model]
    for ax, ds in zip(axes_row, datasets):
        sub = sub_m[sub_m["dataset"] == ds]
        shots = sorted(int(s) for s in sub["shot"].unique())
        for method in ordered(sub["method"].unique(), METHODS):
            g = sub[sub["method"] == method].sort_values("shot")
            if method == "zero_shot":
                y = float(g["top1_acc_mean"].mean()) * scale
                ax.axhline(y, color=METHOD_COLORS["zero_shot"], ls="--", lw=1.0, label=METHOD_LABELS["zero_shot"])
                continue
            ax.errorbar(g["shot"], g["top1_acc_mean"] * scale, yerr=g["top1_acc_std"].fillna(0) * scale,
                        color=METHOD_COLORS.get(method, "#666666"), marker=METHOD_MARKERS.get(method, "o"),
                        markeredgecolor="white", markeredgewidth=0.4, elinewidth=0.8,
                        label=METHOD_LABELS.get(method, method))
        ax.set_xscale("log", base=2)
        if shots:
            ax.set_xticks(shots)
            ax.set_xticklabels([str(s) for s in shots])
        ax.minorticks_off()
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} ({MODEL_LABELS.get(model, model)})", pad=3)
        ax.set_xlabel("Shots per class $K$")
        if show_ylabel and ax is axes_row[0]:
            ax.set_ylabel("Top-1 accuracy (%)")


def plot_shot_scaling(summary: pd.DataFrame, out_dir: Path, formats, dpi) -> List[Path]:
    scale = acc_scale(summary["top1_acc_mean"])
    models = ordered(summary["model"].unique(), MODELS)
    datasets = ordered(summary["dataset"].unique(), DATASETS)
    paths: List[Path] = []
    # combined: one row per backbone
    fig, axes = plt.subplots(len(models), len(datasets), squeeze=False,
                             figsize=(LNCS_TEXT_WIDTH_IN, 1.85 * len(models) + 0.45))
    for i, model in enumerate(models):
        _shot_scaling_axes(axes[i], summary, model, datasets, scale)
    h, lab = _dedupe_legend(axes)
    fig.tight_layout(rect=(0, 0.07 if len(models) > 1 else 0.13, 1, 1), h_pad=0.8, w_pad=0.6)
    _legend_below(fig, h, lab, ncol=min(len(lab), 6))
    paths += save_figure(fig, out_dir, "fig_shot_scaling", formats, dpi)
    # one file per backbone
    for model in models:
        fig, axes = plt.subplots(1, len(datasets), squeeze=False, figsize=(LNCS_TEXT_WIDTH_IN, 2.3))
        _shot_scaling_axes(axes[0], summary, model, datasets, scale)
        h, lab = _dedupe_legend(axes)
        fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
        _legend_below(fig, h, lab, ncol=min(len(lab), 6))
        paths += save_figure(fig, out_dir, f"fig_shot_scaling_{MODEL_SHORT.get(model, model)}", formats, dpi)
    return paths


# --------------------------------------------------------------------------- 2. ProLIP lambda
def _pick_shot(df: pd.DataFrame, preferred: Optional[int]) -> int:
    shots = sorted(int(s) for s in df["shot"].unique())
    return preferred if preferred in shots else max(shots)


def _lambda_positions(lams: np.ndarray) -> Tuple[np.ndarray, float]:
    """Map lam=0 to a slot one decade left of the smallest positive lam (log x-axis)."""
    pos = lams[lams > 0]
    zero_x = (pos.min() / 10.0) if len(pos) else 1e-3
    return np.where(lams > 0, lams, zero_x), zero_x


def plot_prolip_lambda(df: pd.DataFrame, out_dir: Path, formats, dpi, shot: Optional[int]) -> List[Path]:
    shot = _pick_shot(df, shot)
    df = df[df["shot"].astype(int) == shot]
    scale = acc_scale(df["test_acc"])
    datasets = ordered(df["dataset"].unique(), DATASETS)
    models = ordered(df["model"].unique(), MODELS)
    _, zero_x = _lambda_positions(np.asarray(df["lam"], dtype=float))
    has_zero = bool((df["lam"].astype(float) == 0).any())

    # Two stacked rows (never a dual y-axis): accuracy and weight drift share the lambda axis.
    fig, axes = plt.subplots(2, len(datasets), squeeze=False, sharex=True,
                             figsize=(LNCS_TEXT_WIDTH_IN, 3.5))
    for j, ds in enumerate(datasets):
        for model in models:
            g = df[(df["dataset"] == ds) & (df["model"] == model)]
            if not len(g):
                continue
            agg = g.groupby("lam").agg(acc_m=("test_acc", "mean"), acc_s=("test_acc", "std"),
                                       ws_m=("weight_shift_fro", "mean"), ws_s=("weight_shift_fro", "std"))
            agg = agg.reset_index().sort_values("lam").fillna({"acc_s": 0.0, "ws_s": 0.0})
            lams = agg["lam"].to_numpy(dtype=float)
            x = np.where(lams > 0, lams, zero_x)
            style = dict(color=MODEL_COLORS.get(model, "#666666"), marker=MODEL_MARKERS.get(model, "o"),
                         markeredgecolor="white", markeredgewidth=0.4, elinewidth=0.8,
                         label=MODEL_LABELS.get(model, model))
            pos = lams > 0
            for row, (m, s, k) in enumerate(((agg["acc_m"] * scale, agg["acc_s"] * scale, "acc"),
                                             (agg["ws_m"], agg["ws_s"], "ws"))):
                ax = axes[row, j]
                ax.errorbar(x[pos], m[pos], yerr=s[pos], **style)
                if (~pos).any():  # lam = 0 drawn as an isolated (unconnected) point
                    st = {**style, "label": None}
                    ax.errorbar(x[~pos], m[~pos], yerr=s[~pos], linestyle="none", **st)
        axes[0, j].set_title(DATASET_LABELS.get(ds, ds), pad=3)
        for row in range(2):
            ax = axes[row, j]
            ax.set_xscale("log")
            if has_zero:
                ax.axvline(zero_x * 3.2, color="#999999", lw=0.6, ls=(0, (2, 2)))  # visual axis break
        axes[1, j].set_xlabel(r"Proximity weight $\lambda$")
    axes[0, 0].set_ylabel("Test accuracy (%)")
    axes[1, 0].set_ylabel(r"$\|W - W_0\|_F$")
    if has_zero:
        ticks = [zero_x] + [t for t in (1e-2, 1e-1, 1, 10, 100) if t > zero_x * 3.2]
        labels = ["0"] + [f"$10^{{{int(np.log10(t))}}}$" for t in ticks[1:]]
        for ax in axes[1]:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.minorticks_off()
    h, lab = _dedupe_legend(axes)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97), h_pad=0.6, w_pad=0.6)
    fig.suptitle(f"ProLIP $\\lambda$ ablation, $K={shot}$ (mean $\\pm$ std over seeds)", y=0.995, fontsize=8)
    _legend_below(fig, h, lab, ncol=len(lab))
    return save_figure(fig, out_dir, "fig_prolip_lambda", formats, dpi)


# --------------------------------------------------------------------------- 3. adapter sensitivity
def plot_adapter_sensitivity(ca: Optional[pd.DataFrame], tip: Optional[pd.DataFrame], out_dir: Path, formats, dpi,
                             model: str, shot: Optional[int]) -> List[Path]:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(LNCS_TEXT_WIDTH_IN, 2.5),
                                     gridspec_kw={"width_ratios": [1.0, 1.1]})
    # left: CLIP-Adapter residual ratio
    if ca is not None:
        m = model if model in set(ca["model"]) else ordered(ca["model"].unique(), MODELS)[0]
        sub = ca[ca["model"] == m]
        k = _pick_shot(sub, shot)
        sub = sub[sub["shot"].astype(int) == k]
        scale = acc_scale(sub["test_acc"])
        for ds in ordered(sub["dataset"].unique(), DATASETS):
            g = sub[sub["dataset"] == ds].groupby("residual_ratio")["test_acc"].agg(["mean", "std"]).reset_index()
            ax_l.errorbar(g["residual_ratio"], g["mean"] * scale, yerr=g["std"].fillna(0) * scale,
                          color=DATASET_COLORS.get(ds, "#666666"), marker=DATASET_MARKERS.get(ds, "o"),
                          markeredgecolor="white", markeredgewidth=0.4, elinewidth=0.8,
                          label=DATASET_LABELS.get(ds, ds))
        ax_l.set_xlabel(r"Residual ratio $r$")
        ax_l.set_ylabel("Test accuracy (%)")
        ax_l.set_title(f"CLIP-Adapter\n{MODEL_LABELS.get(m, m)}, $K={k}$", pad=3)
        ax_l.legend(loc="lower center")
    else:
        ax_l.axis("off")
        ax_l.text(0.5, 0.5, "CLIP-Adapter sweep\nnot available", ha="center", va="center", transform=ax_l.transAxes)
    # right: Tip-Adapter alpha x beta heatmap (mean test accuracy over datasets and seeds)
    if tip is not None:
        m = model if model in set(tip["model"]) else ordered(tip["model"].unique(), MODELS)[0]
        sub = tip[tip["model"] == m]
        k = _pick_shot(sub, shot)
        sub = sub[sub["shot"].astype(int) == k]
        scale = acc_scale(sub["test_acc"])
        # average per dataset first so every dataset has equal weight
        per_ds = sub.groupby(["dataset", "alpha", "beta"])["test_acc"].mean().reset_index()
        grid = per_ds.pivot_table(index="alpha", columns="beta", values="test_acc", aggfunc="mean") * scale
        grid = grid.sort_index().sort_index(axis=1)
        im = ax_r.imshow(grid.to_numpy(), cmap="Blues", aspect="auto", origin="lower")
        ax_r.grid(False)
        ax_r.set_xticks(range(grid.shape[1]))
        ax_r.set_xticklabels([f"{b:g}" for b in grid.columns])
        ax_r.set_yticks(range(grid.shape[0]))
        ax_r.set_yticklabels([f"{a:g}" for a in grid.index])
        ax_r.set_xlabel(r"Sharpness $\beta$")
        ax_r.set_ylabel(r"Residual weight $\alpha$")
        n_ds = per_ds["dataset"].nunique()
        ax_r.set_title(f"Tip-Adapter (mean of {n_ds} datasets)\n{MODEL_LABELS.get(m, m)}, $K={k}$", pad=3)
        vals = grid.to_numpy()
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        for (i, j), v in np.ndenumerate(vals):
            if np.isfinite(v):
                dark = hi > lo and (v - lo) / (hi - lo) > 0.6
                ax_r.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5,
                          color="white" if dark else "#222222")
        for s in ax_r.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax_r, fraction=0.046, pad=0.03)
        cb.set_label("Test accuracy (%)")
        cb.outline.set_linewidth(0.4)
    else:
        ax_r.axis("off")
        ax_r.text(0.5, 0.5, "Tip-Adapter grid\nnot available", ha="center", va="center", transform=ax_r.transAxes)
    fig.tight_layout(w_pad=1.0)
    return save_figure(fig, out_dir, "fig_adapter_sensitivity", formats, dpi)


# --------------------------------------------------------------------------- 4. backbone comparison
def _per_seed_dataset_mean(results: pd.DataFrame, shot: int) -> pd.DataFrame:
    """Mean over datasets per (model, method, seed) at ``shot`` (zero-shot: any shot)."""
    r = results.copy()
    r["shot"] = r["shot"].astype(int)
    zs = r[r["method"] == "zero_shot"].groupby(["model", "dataset", "method", "seed"], as_index=False)["top1_acc"].mean()
    fs = r[(r["method"] != "zero_shot") & (r["shot"] == shot)][["model", "dataset", "method", "seed", "top1_acc"]]
    both = pd.concat([zs, fs], ignore_index=True)
    return both.groupby(["model", "method", "seed"], as_index=False)["top1_acc"].mean()


def backbone_stats(results: Optional[pd.DataFrame], summary: pd.DataFrame, shot: int) -> pd.DataFrame:
    """Mean and std (over seeds) of the dataset-averaged accuracy per (model, method)."""
    rows = []
    if results is not None and {"seed", "top1_acc"} <= set(results.columns):
        per_seed = _per_seed_dataset_mean(results, shot)
        for (model, method), g in per_seed.groupby(["model", "method"]):
            s = aggregate_seed_runs(g["top1_acc"].to_numpy(dtype=float))
            rows.append({"model": model, "method": method, "mean": s["mean"], "std": s["std"]})
    else:  # summary only: mean of dataset means, no seed-level std available
        sm = summary[(summary["method"] == "zero_shot") | (summary["shot"] == shot)]
        sm = sm.groupby(["model", "dataset", "method"], as_index=False)["top1_acc_mean"].mean()
        for (model, method), g in sm.groupby(["model", "method"]):
            rows.append({"model": model, "method": method, "mean": g["top1_acc_mean"].mean(), "std": np.nan})
    return pd.DataFrame(rows, columns=["model", "method", "mean", "std"])


def plot_backbone_comparison(results: Optional[pd.DataFrame], summary: pd.DataFrame, out_dir: Path, formats, dpi,
                             shot: int) -> List[Path]:
    stats = backbone_stats(results, summary, shot)
    scale = acc_scale(stats["mean"])
    models = ordered(stats["model"].unique(), MODELS)
    methods = ordered(stats["method"].unique(), METHODS)
    fig, ax = plt.subplots(figsize=(LNCS_TEXT_WIDTH_IN, 2.3))
    x = np.arange(len(methods))
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        g = stats[stats["model"] == model].set_index("method").reindex(methods)
        offs = x - 0.4 + width * (i + 0.5)
        ax.bar(offs, g["mean"] * scale, width=width * 0.92, yerr=g["std"].fillna(0) * scale,
               color=MODEL_COLORS.get(model, "#666666"), edgecolor="white", linewidth=0.5,
               error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": "#333333"},
               label=MODEL_LABELS.get(model, model))
        for xo, v, e in zip(offs, g["mean"] * scale, g["std"].fillna(0) * scale):
            if np.isfinite(v):
                ax.text(xo, v + e + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5, color="#222222",
                        rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods])
    ax.set_ylabel(f"Mean top-1 accuracy (%)")
    ax.set_title(f"Backbone comparison, $K={shot}$ (mean over datasets; error bars: std over seeds)", pad=3)
    ax.grid(axis="x", visible=False)
    top = float(np.nanmax(stats["mean"] * scale)) if len(stats) else 100.0
    ax.set_ylim(0, min(100.0, top + 12.0) if scale == 100 else top * 1.15)
    ax.legend(loc="upper left", ncol=len(models))
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_backbone_comparison", formats, dpi)


# --------------------------------------------------------------------------- 5. efficiency trade-off
def efficiency_stats(summary: pd.DataFrame, shot: int) -> pd.DataFrame:
    """Per (model, method) at ``shot``: means over datasets of the per-config seed means."""
    sm = summary[(summary["method"] == "zero_shot") | (summary["shot"] == shot)]
    cols = {c: f"{c}_mean" for c in ("top1_acc", "trainable_params", "train_time_sec", "search_time_sec",
                                      "infer_ms_per_sample") if f"{c}_mean" in sm.columns}
    per_ds = sm.groupby(["model", "dataset", "method"], as_index=False)[list(cols.values())].mean()
    out = per_ds.groupby(["model", "method"], as_index=False)[list(cols.values())].mean()
    return out.rename(columns={v: k for k, v in cols.items()})


def pareto_front(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Indices of points not dominated (lower-or-equal cost and higher-or-equal accuracy)."""
    idx = []
    for i in range(len(x)):
        dominated = any((x[j] <= x[i] and y[j] >= y[i]) and (x[j] < x[i] or y[j] > y[i]) for j in range(len(x)))
        if not dominated:
            idx.append(i)
    return np.array(sorted(idx, key=lambda i: x[i]), dtype=int)


def plot_efficiency_tradeoff(summary: pd.DataFrame, out_dir: Path, formats, dpi, shot: int) -> List[Path]:
    eff = efficiency_stats(summary, shot)
    scale = acc_scale(eff["top1_acc"])
    panels = [(c, lab) for c, lab in (("train_time_sec", "Training time (s)"),
                                      ("trainable_params", "Trainable parameters")) if c in eff.columns]
    if not panels:
        raise KeyError("summary has neither train_time_sec_mean nor trainable_params_mean")
    fig, axes = plt.subplots(1, len(panels), squeeze=False, sharey=True,
                             figsize=(LNCS_TEXT_WIDTH_IN, 2.5))
    for ax, (col, label) in zip(axes[0], panels):
        x = eff[col].to_numpy(dtype=float)
        y = eff["top1_acc"].to_numpy(dtype=float) * scale
        pos = x[x > 0]
        linthresh = float(pos.min()) if len(pos) else 1.0
        for k, row in eff.reset_index(drop=True).iterrows():
            # backbone: filled marker = first model (CLIP), hollow marker = second (SigLIP)
            c = METHOD_COLORS.get(row["method"], "#666666")
            filled = row["model"] == MODELS[0]
            ax.scatter(x[k], y[k], s=28, marker=METHOD_MARKERS.get(row["method"], "o"),
                       facecolors=c if filled else "white", edgecolors=c, linewidths=1.0, zorder=3)
        for model in ordered(eff["model"].unique(), MODELS):
            m = (eff["model"] == model).to_numpy()
            front = pareto_front(x[m], y[m])
            ax.plot(x[m][front], y[m][front], color="#777777", lw=0.8,
                    ls="-" if model == MODELS[0] else (0, (3, 2)), zorder=2)
        ax.set_xscale("symlog", linthresh=linthresh, linscale=0.5)
        # ticks: 0 plus the decades above the linear region (avoids 0 / 10^k label collisions)
        hi = float(np.nanmax(x)) if len(pos) else 1.0
        decades = [10.0 ** e for e in range(int(np.ceil(np.log10(linthresh))), int(np.ceil(np.log10(hi))) + 1)]
        ax.set_xticks([0.0] + decades)
        ax.set_xticklabels(["0"] + [f"$10^{{{int(np.log10(d))}}}$" for d in decades])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(f"{label} (symlog)")
        ax.set_title(f"{label.split(' (')[0]} vs. accuracy, $K={shot}$", pad=3)
    axes[0, 0].set_ylabel("Mean top-1 accuracy (%)")
    # legend: colour+marker = method; edge/line style = backbone
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=METHOD_COLORS.get(m, "#666666"), marker=METHOD_MARKERS.get(m, "o"), ls="none",
                      markersize=5, label=METHOD_LABELS.get(m, m)) for m in ordered(eff["method"].unique(), METHODS)]
    for model in ordered(eff["model"].unique(), MODELS):
        filled = model == MODELS[0]
        handles.append(Line2D([], [], color="#777777", ls="-" if filled else (0, (3, 2)), marker="o",
                              markerfacecolor="#777777" if filled else "white", markeredgecolor="#777777",
                              label=f"{MODEL_LABELS.get(model, model)} ({'filled' if filled else 'hollow'}; "
                                    f"Pareto front)"))
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.8)
    _legend_below(fig, handles, [h.get_label() for h in handles], ncol=4)
    return save_figure(fig, out_dir, "fig_efficiency_tradeoff", formats, dpi)


# --------------------------------------------------------------------------- 6. confusion matrices
def _row_normalise(cm: np.ndarray) -> np.ndarray:
    cm = np.asarray(cm, dtype=float)
    tot = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, tot, out=np.zeros_like(cm), where=tot > 0)


def find_confusion_pairs(abl_dir: Path, dataset: str = "eurosat") -> Dict[str, Tuple[Path, Path, int]]:
    """``{model: (zero_shot.npy, shotK.npy, K)}`` with the largest available K per model."""
    out: Dict[str, Tuple[Path, Path, int]] = {}
    if not abl_dir.exists():
        return out
    for zs in sorted(abl_dir.glob(f"confusion_*_{dataset}_zero_shot.npy")):
        model = zs.name[len("confusion_"):-len(f"_{dataset}_zero_shot.npy")]
        cands = []
        for p in abl_dir.glob(f"confusion_{model}_{dataset}_shot*.npy"):
            try:
                cands.append((int(p.stem.rsplit("_shot", 1)[1]), p))
            except ValueError:
                continue
        if cands:
            k, p = max(cands)
            out[model] = (zs, p, k)
    return out


def _class_names(error_json: Optional[dict], model: str, dataset: str, n: int) -> List[str]:
    if error_json:
        for e in error_json.get("entries", []):
            names = e.get("class_names")
            if e.get("model") == model and e.get("dataset") == dataset and names and len(names) == n:
                return [str(x) for x in names]
    return [str(i) for i in range(n)]


def plot_confusion(abl_dir: Path, error_json: Optional[dict], out_dir: Path, formats, dpi,
                   primary_model: str, dataset: str = "eurosat") -> List[Path]:
    pairs = find_confusion_pairs(abl_dir, dataset)
    if not pairs:
        raise FileNotFoundError(f"no confusion_*_{dataset}_zero_shot.npy / _shot*.npy pair in {abl_dir}")
    primary = primary_model if primary_model in pairs else ordered(pairs.keys(), MODELS)[0]
    paths: List[Path] = []
    names_to_draw = [(primary, f"fig_confusion_{dataset}")]
    names_to_draw += [(m, f"fig_confusion_{dataset}_{MODEL_SHORT.get(m, m)}") for m in ordered(pairs.keys(), MODELS)]
    for model, fname in names_to_draw:
        zs_p, pl_p, k = pairs[model]
        cms = [_row_normalise(np.load(zs_p)), _row_normalise(np.load(pl_p))]
        n = cms[0].shape[0]
        names = _class_names(error_json, model, dataset, n)
        fig, axes = plt.subplots(1, 2, figsize=(LNCS_TEXT_WIDTH_IN, 3.1), layout="constrained")
        im = None
        for ax, cm, title in zip(axes, cms, ("Zero-Shot", f"ProLIP ($K={k}$)")):
            im = ax.imshow(cm * 100, cmap="Blues", vmin=0, vmax=100)
            ax.grid(False)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            acc = float(np.nanmean(np.diag(cm))) * 100
            ax.set_title(f"{title}\nmean per-class recall {acc:.1f}%", pad=3)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            fs = 5 if n <= 12 else 3
            ax.set_xticklabels(names, rotation=60, ha="right", fontsize=fs)
            ax.set_yticklabels(names if ax is axes[0] else [], fontsize=fs)
            ax.set_xlabel("Predicted class")
            if n <= 12:
                for (i, j), v in np.ndenumerate(cm * 100):
                    if v >= 0.5:
                        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=4.5,
                                color="white" if v > 60 else "#222222")
        axes[0].set_ylabel("True class")
        cb = fig.colorbar(im, ax=list(axes), fraction=0.035, pad=0.02, shrink=0.8)
        cb.set_label("Row-normalised rate (%)")
        cb.outline.set_linewidth(0.4)
        fig.suptitle(f"{DATASET_LABELS.get(dataset, dataset)} confusion matrices, {MODEL_LABELS.get(model, model)}",
                     fontsize=8)
        paths += save_figure(fig, out_dir, fname, formats, dpi)
    return paths


# --------------------------------------------------------------------------- LaTeX helpers
def latex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in str(s))


def rank_marks(values: Sequence[float], decimals: int = 1) -> List[str]:
    """``'best'`` / ``'second'`` / ``''`` per value (higher is better; ties share a rank)."""
    vals = [round(float(v), decimals) if v is not None and np.isfinite(v) else None for v in values]
    uniq = sorted({v for v in vals if v is not None}, reverse=True)
    best = uniq[0] if uniq else None
    second = uniq[1] if len(uniq) > 1 else None
    return ["best" if v is not None and v == best else "second" if v is not None and v == second else ""
            for v in vals]


def emphasise(text: str, mark: str) -> str:
    if mark == "best":
        return rf"\textbf{{{text}}}"
    if mark == "second":
        return rf"\underline{{{text}}}"
    return text


def wrap_table(tabular: str, caption: str, label: str, resize: bool = False, size: str = r"\scriptsize") -> str:
    body = rf"\resizebox{{\textwidth}}{{!}}{{%" + "\n" + tabular + "}\n" if resize else tabular
    return ("% Generated by scripts/generate_plots.py -- do not edit by hand.\n"
            "% Requires \\usepackage{booktabs} (and graphicx for \\resizebox).\n"
            "\\begin{table}[t]\n\\centering\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\n"
            "\\setlength{\\tabcolsep}{3pt}\n"
            f"{body}\\end{{table}}\n")


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- table cells
def cell_values(summary: pd.DataFrame, results: Optional[pd.DataFrame], spread: str
                ) -> Tuple[Dict[Tuple[str, str, str, int], Tuple[float, float]], Dict[Tuple[str, str], Tuple[float, float]],
                           List[str], List[int]]:
    """Per-cell (mean, spread) in percent and the per-(model, method) Average column.

    ``spread`` is ``"std"`` or ``"ci95"``. Zero-shot is shot-independent; its value is the mean
    of its rows over shots. The Average is the mean over all dataset x shot cells; its spread is
    computed from per-seed averages (needs ``main_results.csv``), otherwise left empty.
    """
    scale = acc_scale(summary["top1_acc_mean"])
    datasets = ordered(summary["dataset"].unique(), DATASETS)
    shots = sorted(int(s) for s in summary.loc[summary["method"] != "zero_shot", "shot"].unique()) or list(SHOTS)
    cells: Dict[Tuple[str, str, str, int], Tuple[float, float]] = {}
    for (model, ds, method), g in summary.groupby(["model", "dataset", "method"]):
        for k in shots:
            if method == "zero_shot":
                gg = g
            else:
                gg = g[g["shot"] == k]
            if not len(gg):
                continue
            cells[(model, ds, method, k)] = (float(gg["top1_acc_mean"].mean()) * scale,
                                             float(gg[f"top1_acc_{spread}"].mean()) * scale)
    avg: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for model in summary["model"].unique():
        for method in summary["method"].unique():
            vals = [cells[(model, d, method, k)][0] for d in datasets for k in shots if (model, d, method, k) in cells]
            if len(vals) != len(datasets) * len(shots):
                continue  # incomplete row -> no fair average
            sp = np.nan
            if results is not None and {"seed", "top1_acc"} <= set(results.columns):
                r = results[(results["model"] == model) & (results["method"] == method)].copy()
                r["shot"] = r["shot"].astype(int)
                if method == "zero_shot":
                    per_seed = r.groupby(["seed", "dataset"])["top1_acc"].mean().groupby("seed").mean()
                else:
                    r = r[r["shot"].isin(shots)]
                    counts = r.groupby("seed").size()
                    r = r[r["seed"].isin(counts[counts == len(datasets) * len(shots)].index)]
                    per_seed = r.groupby("seed")["top1_acc"].mean()
                if len(per_seed):
                    s = aggregate_seed_runs(per_seed.to_numpy(dtype=float))
                    sp = (s["std"] if spread == "std" else s["ci95_half"]) * acc_scale(results["top1_acc"])
            avg[(model, method)] = (float(np.mean(vals)), sp)
    return cells, avg, datasets, shots


def results_table(summary: pd.DataFrame, results: Optional[pd.DataFrame], spread: str) -> str:
    cells, avg, datasets, shots = cell_values(summary, results, spread)
    models = ordered(summary["model"].unique(), MODELS)
    n_cols = len(datasets) * len(shots) + 1
    lines = [rf"\begin{{tabular}}{{ll{'c' * n_cols}}}", r"\toprule"]
    head1 = ["", ""] + [rf"\multicolumn{{{len(shots)}}}{{c}}{{{DATASET_LABELS.get(d, d)}}}" for d in datasets] + [""]
    lines.append(" & ".join(head1) + r" \\")
    cm = [rf"\cmidrule(lr){{{3 + i * len(shots)}-{2 + (i + 1) * len(shots)}}}" for i in range(len(datasets))]
    lines.append(" ".join(cm))
    head2 = ["Backbone", "Method"] + [f"{k}-shot" for _ in datasets for k in shots] + ["Average"]
    lines.append(" & ".join(head2) + r" \\")
    lines.append(r"\midrule")
    for bi, model in enumerate(models):
        methods = ordered(summary.loc[summary["model"] == model, "method"].unique(), METHODS)
        cols = [(d, k) for d in datasets for k in shots]
        marks = {c: rank_marks([cells.get((model, c[0], m, c[1]), (np.nan,))[0] for m in methods]) for c in cols}
        avg_marks = rank_marks([avg.get((model, m), (np.nan,))[0] for m in methods])
        for mi, method in enumerate(methods):
            row = [MODEL_LABELS.get(model, latex_escape(model)) if mi == 0 else "",
                   METHOD_LABELS.get(method, latex_escape(method))]
            for c in cols:
                v = cells.get((model, c[0], method, c[1]))
                if v is None:
                    row.append("--")
                    continue
                txt = f"{v[0]:.1f}" + (rf"$\pm${v[1]:.1f}" if np.isfinite(v[1]) else "")
                row.append(emphasise(txt, marks[c][mi]))
            a = avg.get((model, method))
            if a is None:
                row.append("--")
            else:
                txt = f"{a[0]:.1f}" + (rf"$\pm${a[1]:.1f}" if np.isfinite(a[1]) else "")
                row.append(emphasise(txt, avg_marks[mi]))
            lines.append(" & ".join(row) + r" \\")
        if bi < len(models) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def make_main_table(summary, results) -> str:
    n = int(summary["n_runs"].max()) if "n_runs" in summary.columns else None
    seeds = f"{n} seeds" if n else "seeds"
    cap = (f"Top-1 test accuracy (\\%) as mean $\\pm$ std over {seeds}. Best per column and backbone in "
           r"\textbf{bold}, second best \underline{underlined}. Zero-Shot does not use the shots.")
    return wrap_table(results_table(summary, results, "std"), cap, "tab:main_results", resize=True)


def make_ci_table(summary, results) -> str:
    cap = (r"Top-1 test accuracy (\%) as mean $\pm$ half-width of the 95\% Student-$t$ confidence interval "
           r"over seeds (appendix companion of Table~\ref{tab:main_results}).")
    return wrap_table(results_table(summary, results, "ci95"), cap, "tab:ci95_appendix", resize=True)


def format_params(n: float) -> str:
    if not np.isfinite(n):
        return "--"
    n = float(n)
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{n / div:.2f}{suf}"
    return f"{n:.0f}"


def make_efficiency_table(summary: pd.DataFrame, shot: int) -> str:
    eff = efficiency_stats(summary, shot)
    cols = [("trainable_params", "Trainable params", format_params),
            ("train_time_sec", "Train time (s)", lambda v: f"{v:.2f}"),
            ("search_time_sec", "Search time (s)", lambda v: f"{v:.2f}"),
            ("infer_ms_per_sample", "Inference (ms/img)", lambda v: f"{v:.4f}")]
    cols = [c for c in cols if c[0] in eff.columns]
    lines = [rf"\begin{{tabular}}{{ll{'r' * len(cols)}}}", r"\toprule",
             " & ".join(["Backbone", "Method"] + [c[1] for c in cols]) + r" \\", r"\midrule"]
    models = ordered(eff["model"].unique(), MODELS)
    for bi, model in enumerate(models):
        sub = eff[eff["model"] == model].set_index("method")
        for mi, method in enumerate(ordered(sub.index, METHODS)):
            row = [MODEL_LABELS.get(model, latex_escape(model)) if mi == 0 else "",
                   METHOD_LABELS.get(method, latex_escape(method))]
            for c, _, fmt in cols:
                v = float(sub.loc[method, c])
                row.append(fmt(v) if np.isfinite(v) else "--")
            lines.append(" & ".join(row) + r" \\")
        if bi < len(models) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cap = (f"Efficiency at $K={shot}$, averaged over datasets (and seeds). Train time is the fit of the "
           "selected configuration; search time is the wall-clock time of the full validation sweep; "
           "inference is the test-time latency per image on cached features.")
    return wrap_table("\n".join(lines) + "\n", cap, "tab:efficiency")


def significance_summary(sig: pd.DataFrame, alpha: float = 0.05) -> Tuple[pd.DataFrame, str]:
    """Win/tie/loss counts of ProLIP vs every other method per (model, method_b, shot)."""
    pcol = "p_holm" if "p_holm" in sig.columns else "p_value"
    s = sig.copy()
    s["shot"] = s["shot"].astype(int)
    p = pd.to_numeric(s[pcol], errors="coerce")
    diff = pd.to_numeric(s["acc_prolip"], errors="coerce") - pd.to_numeric(s["acc_other"], errors="coerce")
    s["win"] = (p < alpha) & (diff > 0)
    s["loss"] = (p < alpha) & (diff < 0)
    s["tie"] = ~(s["win"] | s["loss"])
    s["diff"] = diff
    agg = s.groupby(["model", "method_b", "shot"]).agg(
        win=("win", "sum"), tie=("tie", "sum"), loss=("loss", "sum"), diff=("diff", "mean"), n=("win", "size"),
    ).reset_index()
    return agg, pcol


def make_significance_table(sig: pd.DataFrame, global_wx: Optional[pd.DataFrame], alpha: float = 0.05) -> str:
    agg, pcol = significance_summary(sig, alpha)
    scale = acc_scale(pd.concat([sig["acc_prolip"], sig["acc_other"]]))
    shots = sorted(agg["shot"].unique())
    lines = [rf"\begin{{tabular}}{{ll{'c' * len(shots)}r}}", r"\toprule",
             " & ".join(["Backbone", "ProLIP vs."] + [f"{k}-shot W/T/L" for k in shots]
                        + [r"Mean $\Delta$ (pp)"]) + r" \\", r"\midrule"]
    models = ordered(agg["model"].unique(), MODELS)
    for bi, model in enumerate(models):
        sub = agg[agg["model"] == model]
        for mi, other in enumerate(ordered(sub["method_b"].unique(), METHODS)):
            g = sub[sub["method_b"] == other].set_index("shot")
            row = [MODEL_LABELS.get(model, latex_escape(model)) if mi == 0 else "",
                   METHOD_LABELS.get(other, latex_escape(other))]
            for k in shots:
                row.append(f"{int(g.loc[k, 'win'])}/{int(g.loc[k, 'tie'])}/{int(g.loc[k, 'loss'])}"
                           if k in g.index else "--")
            d = float((g["diff"] * g["n"]).sum() / g["n"].sum()) * scale
            row.append(f"{d:+.1f}")
            lines.append(" & ".join(row) + r" \\")
        if bi < len(models) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    ptxt = "Holm-adjusted $p$" if pcol == "p_holm" else "$p$"
    cap = (f"McNemar tests of ProLIP against each method, counted over datasets $\\times$ seeds: "
           f"W/T/L = ProLIP significantly better / no significant difference / significantly worse "
           f"({ptxt} $< {alpha:g}$). Mean $\\Delta$ = mean accuracy difference ProLIP $-$ other.")
    out = wrap_table("\n".join(lines) + "\n", cap, "tab:significance")
    if global_wx is not None and len(global_wx):
        out += "\n" + wrap_table(generic_tabular(global_wx),
                                 "Global paired Wilcoxon signed-rank tests over all configurations.",
                                 "tab:global_wilcoxon")
    return out


def generic_tabular(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return "--"
            return f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.4g}"
        return latex_escape(METHOD_LABELS.get(str(v), MODEL_LABELS.get(str(v), DATASET_LABELS.get(str(v), str(v)))))
    lines = [rf"\begin{{tabular}}{{{'l' * len(df.columns)}}}", r"\toprule",
             " & ".join(latex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(fmt(v) for v in r.tolist()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- driver
def _attempt(name: str, fn: Callable[[], object], produced: Dict[str, List[Path]]) -> None:
    try:
        out = fn()
        paths = out if isinstance(out, list) else [out]
        produced[name] = paths
        for p in paths:
            print(f"[generate_plots] wrote {p}")
    except Exception as exc:  # keep going: one broken input must not block the rest
        warn(f"skipped {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)


def generate_all(results_dir: Path, output_dir: Path, tables_dir: Path, dpi: int = 300,
                 formats: Sequence[str] = ("pdf", "png"), ablations_dir: Optional[Path] = None,
                 shot: int = 16, primary_model: str = "clip_vit_b16") -> Dict[str, List[Path]]:
    """Produce every figure/table whose inputs exist; returns ``{name: [paths]}``."""
    set_style()
    results_dir, output_dir, tables_dir = Path(results_dir), Path(output_dir), Path(tables_dir)
    abl = Path(ablations_dir) if ablations_dir else results_dir / "ablations"
    formats = [f.lower().lstrip(".") for f in formats]

    results = _read_csv(results_dir / "main_results.csv", ["model", "dataset", "method", "shot", "seed", "top1_acc"])
    summary = load_summary(results, results_dir / "main_summary.csv")
    sig = _read_csv(results_dir / "significance.csv",
                    ["model", "dataset", "shot", "seed", "method_b", "p_value", "acc_prolip", "acc_other"])
    gwx_path = results_dir / "global_wilcoxon.csv"
    global_wx = _read_csv(gwx_path) if gwx_path.exists() else None
    lam = _read_csv(abl / "prolip_lambda_ablation.csv", ["model", "dataset", "shot", "seed", "lam", "test_acc",
                                                         "weight_shift_fro"])
    ca = _read_csv(abl / "clip_adapter_sensitivity.csv", ["model", "dataset", "shot", "seed", "residual_ratio",
                                                          "test_acc"])
    tip = _read_csv(abl / "tip_adapter_sensitivity.csv", ["model", "dataset", "shot", "seed", "alpha", "beta",
                                                          "test_acc"])
    err_path = abl / "error_analysis.json"
    error_json = None
    if err_path.exists():
        try:
            error_json = json.loads(err_path.read_text(encoding="utf-8"))
        except Exception as exc:
            warn(f"could not read {err_path}: {exc}")
    else:
        warn(f"missing input {err_path} (class names fall back to indices)")

    produced: Dict[str, List[Path]] = {}
    if summary is not None:
        k = _pick_shot(summary[summary["method"] != "zero_shot"], shot) \
            if (summary["method"] != "zero_shot").any() else shot
        _attempt("fig_shot_scaling", lambda: plot_shot_scaling(summary, output_dir, formats, dpi), produced)
        _attempt("fig_backbone_comparison",
                 lambda: plot_backbone_comparison(results, summary, output_dir, formats, dpi, k), produced)
        _attempt("fig_efficiency_tradeoff",
                 lambda: plot_efficiency_tradeoff(summary, output_dir, formats, dpi, k), produced)
        _attempt("tab_main_results",
                 lambda: write_text(tables_dir / "tab_main_results.tex", make_main_table(summary, results)), produced)
        _attempt("tab_ci95_appendix",
                 lambda: write_text(tables_dir / "tab_ci95_appendix.tex", make_ci_table(summary, results)), produced)
        _attempt("tab_efficiency",
                 lambda: write_text(tables_dir / "tab_efficiency.tex", make_efficiency_table(summary, k)), produced)
    else:
        warn("no main results -> skipping shot-scaling, backbone, efficiency figures and main/CI/efficiency tables")
    if sig is not None:
        _attempt("tab_significance",
                 lambda: write_text(tables_dir / "tab_significance.tex", make_significance_table(sig, global_wx)),
                 produced)
    if lam is not None:
        _attempt("fig_prolip_lambda", lambda: plot_prolip_lambda(lam, output_dir, formats, dpi, shot), produced)
    if ca is not None or tip is not None:
        _attempt("fig_adapter_sensitivity",
                 lambda: plot_adapter_sensitivity(ca, tip, output_dir, formats, dpi, primary_model, shot), produced)
    if find_confusion_pairs(abl, "eurosat"):
        _attempt("fig_confusion_eurosat",
                 lambda: plot_confusion(abl, error_json, output_dir, formats, dpi, primary_model), produced)
    else:
        warn(f"no EuroSAT confusion matrices in {abl} -> skipping fig_confusion_eurosat")

    missing = [n for n in FIGURE_NAMES + TABLE_NAMES if n not in produced]
    print(f"[generate_plots] produced {len(produced)} outputs; skipped: {missing or 'none'}")
    return produced


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--ablations-dir", default=None, help="default: {results-dir}/ablations")
    p.add_argument("--output-dir", default="paper/figures")
    p.add_argument("--tables-dir", default="paper/tables")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--shot", type=int, default=16, help="K for backbone/efficiency/sensitivity figures")
    p.add_argument("--primary-model", default="clip_vit_b16", help="backbone for sensitivity/confusion figures")
    return p.parse_args(argv)


def _resolve(path: Optional[str]) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main(argv=None) -> Dict[str, List[Path]]:
    a = parse_args(argv)
    return generate_all(_resolve(a.results_dir), _resolve(a.output_dir), _resolve(a.tables_dir), dpi=a.dpi,
                        formats=a.formats, ablations_dir=_resolve(a.ablations_dir), shot=a.shot,
                        primary_model=a.primary_model)


if __name__ == "__main__":
    main()
