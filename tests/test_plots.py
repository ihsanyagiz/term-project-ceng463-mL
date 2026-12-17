"""Tests for scripts/generate_plots.py on synthetic (dummy) result files in tmp_path.

The dummy files follow the exact schemas written by scripts/run_experiments.py and
scripts/run_ablations.py. Nothing is written outside tmp_path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_plots as gp  # noqa: E402
from run_experiments import RESULT_COLUMNS, SIGNIFICANCE_COLUMNS, SUMMARY_METRICS  # noqa: E402
from src.evaluation.stats import aggregate_experiment_table  # noqa: E402

MODELS = ["clip_vit_b16", "siglip_vit_b16"]
DATASETS = {"eurosat": 10, "dtd": 47, "flowers102": 102}
METHODS = ["zero_shot", "linear_probe", "tip_adapter", "tip_adapter_f", "clip_adapter", "prolip"]
SHOTS = [1, 4, 16]
SEEDS = [42, 123, 456]
EUROSAT_NAMES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture",
                 "PermanentCrop", "Residential", "River", "SeaLake"]
LAMBDAS = [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
# method offsets so ProLIP is best and CLIP-Adapter second in every cell (checks bold/underline)
OFFSET = {"zero_shot": 0.00, "linear_probe": 0.02, "tip_adapter": 0.04, "tip_adapter_f": 0.06,
          "clip_adapter": 0.08, "prolip": 0.12}
PARAMS = {"zero_shot": 0, "linear_probe": 5130, "tip_adapter": 0, "tip_adapter_f": 81920,
          "clip_adapter": 262144, "prolip": 393216}


def _acc(model, ds, method, shot, seed, rng):
    base = {"eurosat": 0.45, "dtd": 0.42, "flowers102": 0.65}[ds] + (0.03 if model == MODELS[1] else 0.0)
    gain = 0.0 if method == "zero_shot" else 0.05 * np.log2(shot + 1)
    noise = 0.0 if method == "zero_shot" else rng.normal(0, 0.003)
    return float(np.clip(base + OFFSET[method] + gain + noise, 0, 1))


def make_main(results_dir: Path, rng: np.random.Generator, p_holm: bool = False) -> pd.DataFrame:
    rows, sig = [], []
    for model in MODELS:
        for ds in DATASETS:
            for shot in SHOTS:
                for seed in SEEDS:
                    accs = {}
                    for method in METHODS:
                        a = _acc(model, ds, method, shot, seed, rng)
                        accs[method] = a
                        trained = method not in ("zero_shot",)
                        rows.append({
                            "model": model, "dataset": ds, "method": method, "shot": shot, "seed": seed,
                            "top1_acc": a, "macro_f1": a - 0.01, "macro_precision": a - 0.005,
                            "macro_recall": a - 0.008,
                            "train_time_sec": (0.5 + 0.1 * shot) * (1 + METHODS.index(method)) if trained else 0.0,
                            "search_time_sec": (2.0 + shot) * (1 + METHODS.index(method)) if trained else 0.0,
                            "infer_ms_per_sample": 0.001 * (1 + METHODS.index(method)),
                            "trainable_params": PARAMS[method],
                            "best_hparams_json": json.dumps({"lam": 1.0} if method == "prolip" else {}),
                        })
                    for other in METHODS[:-1]:
                        p = 1e-4 if other in ("zero_shot", "linear_probe") else 0.3
                        r = {"model": model, "dataset": ds, "shot": shot, "seed": seed, "method_a": "prolip",
                             "method_b": other, "n01": 40, "n10": 10, "n_discordant": 50, "statistic": 18.0,
                             "p_value": p, "test": "chi2_cc", "acc_prolip": accs["prolip"],
                             "acc_other": accs[other]}
                        if p_holm:
                            r["p_holm"] = min(1.0, p * 5)
                        sig.append(r)
    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "main_results.csv", index=False)
    aggregate_experiment_table(results, ["model", "dataset", "method", "shot"], SUMMARY_METRICS).to_csv(
        results_dir / "main_summary.csv", index=False)
    cols = SIGNIFICANCE_COLUMNS + (["p_holm"] if p_holm else [])
    pd.DataFrame(sig, columns=cols).to_csv(results_dir / "significance.csv", index=False)
    return results


def make_ablations(abl: Path, rng: np.random.Generator) -> None:
    abl.mkdir(parents=True, exist_ok=True)
    lam_rows, ca_rows, tip_rows = [], [], []
    for model in MODELS:
        for ds, c in DATASETS.items():
            for shot in SHOTS:
                for seed in SEEDS:
                    for lam in LAMBDAS:
                        acc = 0.7 - 0.02 * abs(np.log10(lam + 1e-2) - 0) + rng.normal(0, 0.005)
                        lam_rows.append({"model": model, "dataset": ds, "shot": shot, "seed": seed, "lam": lam,
                                         "lr": 1e-4, "train_acc": 0.99, "val_acc": acc + 0.01, "test_acc": acc,
                                         "test_macro_f1": acc - 0.02, "weight_shift_fro": 2.0 / (1.0 + lam),
                                         "train_time_sec": 1.5})
            for shot in (4, 16):
                for seed in SEEDS:
                    for r in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                        acc = 0.6 + 0.1 * r * (1 - r) + rng.normal(0, 0.005)
                        ca_rows.append({"model": model, "dataset": ds, "shot": shot, "seed": seed,
                                        "residual_ratio": r, "lr": 1e-3, "val_acc": acc, "test_acc": acc,
                                        "test_macro_f1": acc - 0.02, "train_time_sec": 0.8})
                    for a in (0.1, 0.5, 1.0, 3.0, 10.0, 30.0):
                        for b in (1.0, 3.0, 5.5, 10.0):
                            acc = 0.6 + 0.01 * np.log(a + 1) - 0.002 * b + rng.normal(0, 0.002)
                            tip_rows.append({"model": model, "dataset": ds, "shot": shot, "seed": seed,
                                             "alpha": a, "beta": b, "val_acc": acc, "test_acc": acc,
                                             "test_macro_f1": acc - 0.02})
    pd.DataFrame(lam_rows).to_csv(abl / "prolip_lambda_ablation.csv", index=False)
    pd.DataFrame(ca_rows).to_csv(abl / "clip_adapter_sensitivity.csv", index=False)
    pd.DataFrame(tip_rows).to_csv(abl / "tip_adapter_sensitivity.csv", index=False)

    entries = []
    for model in MODELS:
        for ds, c in DATASETS.items():
            cm_zs = rng.integers(0, 5, size=(c, c)) + np.eye(c, dtype=int) * 30
            cm_pl = rng.integers(0, 3, size=(c, c)) + np.eye(c, dtype=int) * 120
            np.save(abl / f"confusion_{model}_{ds}_zero_shot.npy", cm_zs)
            np.save(abl / f"confusion_{model}_{ds}_shot16.npy", cm_pl)
            entries.append({"model": model, "dataset": ds, "shot": 16, "num_classes": c,
                            "class_names": EUROSAT_NAMES if ds == "eurosat" else None})
    (abl / "error_analysis.json").write_text(json.dumps({"shot": 16, "entries": entries}), encoding="utf-8")


@pytest.fixture
def full_results(tmp_path):
    rng = np.random.default_rng(0)
    res = tmp_path / "results"
    make_main(res, rng)
    make_ablations(res / "ablations", rng)
    return res


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """Full synthetic results rendered once (default dpi/formats) and shared by read-only tests."""
    base = tmp_path_factory.mktemp("full")
    rng = np.random.default_rng(0)
    res = base / "results"
    make_main(res, rng)
    make_ablations(res / "ablations", rng)
    produced = gp.generate_all(res, base / "figures", base / "tables")
    return res, produced, base / "figures", base / "tables"


def _run(results_dir: Path, tmp_path: Path, **kw):
    fig_dir, tab_dir = tmp_path / "figures", tmp_path / "tables"
    produced = gp.generate_all(results_dir, fig_dir, tab_dir, **kw)
    return produced, fig_dir, tab_dir


def _assert_figure(fig_dir: Path, name: str, formats=("pdf", "png")):
    for fmt in formats:
        p = fig_dir / f"{name}.{fmt}"
        assert p.exists(), p
        assert p.stat().st_size > 0, p


def _assert_table(tab_dir: Path, name: str) -> str:
    p = tab_dir / f"{name}.tex"
    assert p.exists(), p
    text = p.read_text(encoding="utf-8")
    for token in (r"\begin{tabular}", r"\toprule", r"\midrule", r"\bottomrule", r"\end{tabular}"):
        assert token in text, (name, token)
    return text


# ------------------------------------------------------------------------- end-to-end
def test_backend_is_headless():
    assert matplotlib.get_backend().lower() == "agg"


def test_all_figures_and_tables_from_full_results(full_run):
    full_results, produced, fig_dir, tab_dir = full_run
    for name in gp.FIGURE_NAMES:
        _assert_figure(fig_dir, name)
    for extra in ("fig_shot_scaling_clip", "fig_shot_scaling_siglip",
                  "fig_confusion_eurosat_clip", "fig_confusion_eurosat_siglip"):
        _assert_figure(fig_dir, extra)
    for name in gp.TABLE_NAMES:
        _assert_table(tab_dir, name)
    assert set(gp.FIGURE_NAMES + gp.TABLE_NAMES) <= set(produced)
    # the PDF is a real (vector) PDF
    assert (fig_dir / "fig_shot_scaling.pdf").read_bytes()[:5] == b"%PDF-"


def test_png_has_requested_dpi(full_results, tmp_path):
    from PIL import Image

    _, fig_dir, _ = _run(full_results, tmp_path, dpi=300, formats=["png"])
    with Image.open(fig_dir / "fig_backbone_comparison.png") as im:
        dpi = im.info.get("dpi")
    assert dpi is not None and round(dpi[0]) == 300
    assert not (fig_dir / "fig_backbone_comparison.pdf").exists()


def test_missing_ablation_dir_still_produces_main_outputs(tmp_path):
    res = tmp_path / "results"
    make_main(res, np.random.default_rng(1))
    produced, fig_dir, tab_dir = _run(res, tmp_path)
    for name in ("fig_shot_scaling", "fig_backbone_comparison", "fig_efficiency_tradeoff"):
        _assert_figure(fig_dir, name)
    for name in gp.TABLE_NAMES:
        _assert_table(tab_dir, name)
    for name in ("fig_prolip_lambda", "fig_adapter_sensitivity", "fig_confusion_eurosat"):
        assert name not in produced
        assert not (fig_dir / f"{name}.pdf").exists()


def test_only_ablations_present(tmp_path):
    res = tmp_path / "results"
    make_ablations(res / "ablations", np.random.default_rng(2))
    produced, fig_dir, tab_dir = _run(res, tmp_path)
    for name in ("fig_prolip_lambda", "fig_adapter_sensitivity", "fig_confusion_eurosat"):
        _assert_figure(fig_dir, name)
    assert not (tab_dir / "tab_main_results.tex").exists()
    assert "fig_shot_scaling" not in produced


def test_empty_results_dir_does_not_crash(tmp_path):
    produced, fig_dir, tab_dir = _run(tmp_path / "does_not_exist", tmp_path)
    assert produced == {}


def test_partial_ablations_only_tip_adapter(tmp_path):
    res = tmp_path / "results"
    make_ablations(res / "ablations", np.random.default_rng(3))
    for f in ("clip_adapter_sensitivity.csv", "prolip_lambda_ablation.csv", "error_analysis.json"):
        (res / "ablations" / f).unlink()
    for f in (res / "ablations").glob("confusion_*"):
        f.unlink()
    produced, fig_dir, _ = _run(res, tmp_path)
    _assert_figure(fig_dir, "fig_adapter_sensitivity")
    assert "fig_prolip_lambda" not in produced and "fig_confusion_eurosat" not in produced


def test_summary_reaggregated_when_missing(full_results, tmp_path):
    (full_results / "main_summary.csv").unlink()
    produced, fig_dir, tab_dir = _run(full_results, tmp_path)
    _assert_figure(fig_dir, "fig_shot_scaling")
    _assert_table(tab_dir, "tab_main_results")


def test_cli_main(full_results, tmp_path):
    out, tabs = tmp_path / "cli_fig", tmp_path / "cli_tab"
    produced = gp.main(["--results-dir", str(full_results), "--output-dir", str(out), "--tables-dir", str(tabs),
                        "--dpi", "150", "--formats", "png"])
    assert (out / "fig_shot_scaling.png").stat().st_size > 0
    assert not (out / "fig_shot_scaling.pdf").exists()
    assert (tabs / "tab_significance.tex").exists()
    assert "fig_confusion_eurosat" in produced


# ------------------------------------------------------------------------- table content
def test_main_table_mean_std_and_emphasis(full_run):
    full_results, produced, fig_dir, tab_dir = full_run
    text = _assert_table(tab_dir, "tab_main_results")
    assert r"$\pm$" in text and "std" in text
    for label in ("CLIP ViT-B/16", "SigLIP ViT-B/16", "EuroSAT", "DTD", "Flowers102", "Average", "16-shot"):
        assert label in text
    prolip_rows = [ln for ln in text.splitlines() if ln.split("&")[1:2] and "ProLIP" in ln.split("&")[1]]
    ca_rows = [ln for ln in text.splitlines() if ln.split("&")[1:2] and "CLIP-Adapter" in ln.split("&")[1]]
    assert len(prolip_rows) == 2 and len(ca_rows) == 2
    for ln in prolip_rows:  # ProLIP best in all 9 cells + Average
        assert ln.count(r"\textbf{") == 10 and r"\underline{" not in ln
    for ln in ca_rows:  # CLIP-Adapter second everywhere
        assert ln.count(r"\underline{") == 10 and r"\textbf{" not in ln
    zs = [ln for ln in text.splitlines() if "Zero-Shot" in ln and "&" in ln][0]
    assert r"$\pm$0.0" in zs  # deterministic zero-shot -> zero std


def test_main_table_values_match_summary(full_run):
    full_results, produced, fig_dir, tab_dir = full_run
    text = (tab_dir / "tab_main_results.tex").read_text(encoding="utf-8")
    s = pd.read_csv(full_results / "main_summary.csv")
    r = s[(s.model == "clip_vit_b16") & (s.dataset == "dtd") & (s.method == "prolip") & (s.shot == 4)].iloc[0]
    expected = f"{r.top1_acc_mean * 100:.1f}" + r"$\pm$" + f"{r.top1_acc_std * 100:.1f}"
    assert expected in text


def test_ci_table_uses_ci95(full_run):
    full_results, produced, fig_dir, tab_dir = full_run
    text = _assert_table(tab_dir, "tab_ci95_appendix")
    s = pd.read_csv(full_results / "main_summary.csv")
    r = s[(s.model == "siglip_vit_b16") & (s.dataset == "flowers102") & (s.method == "linear_probe")
          & (s.shot == 16)].iloc[0]
    assert f"{r.top1_acc_mean * 100:.1f}" + r"$\pm$" + f"{r.top1_acc_ci95 * 100:.1f}" in text
    assert "95" in text and "tab:ci95_appendix" in text


def test_efficiency_table(full_run):
    full_results, produced, fig_dir, tab_dir = full_run
    text = _assert_table(tab_dir, "tab_efficiency")
    for col in ("Trainable params", "Train time (s)", "Search time (s)", "Inference (ms/img)"):
        assert col in text
    assert "393.22K" in text  # ProLIP params formatted
    assert "262.14K" in text


def test_significance_table_counts(full_run):
    full_results, produced, fig_dir, tab_dir = full_run
    text = _assert_table(tab_dir, "tab_significance")
    # 3 datasets x 3 seeds per shot; p=1e-4 & ProLIP better vs zero-shot -> 9/0/0
    zs = [ln for ln in text.splitlines() if "Zero-Shot" in ln and "&" in ln]
    assert len(zs) == 2 and all(ln.count("9/0/0") == 3 for ln in zs)
    tip = [ln for ln in text.splitlines() if "Tip-Adapter &" in ln or ln.strip().startswith("& Tip-Adapter &")]
    assert tip and all(ln.count("0/9/0") == 3 for ln in tip)
    assert "Holm" not in text


def test_significance_uses_p_holm_and_global_wilcoxon(tmp_path):
    res = tmp_path / "results"
    make_main(res, np.random.default_rng(4), p_holm=True)
    pd.DataFrame({"model": ["clip_vit_b16"], "method_b": ["linear_probe"], "statistic": [3.0],
                  "p_value": [1.2e-5]}).to_csv(res / "global_wilcoxon.csv", index=False)
    _, _, tab_dir = _run(res, tmp_path)
    text = _assert_table(tab_dir, "tab_significance")
    assert "Holm" in text
    assert "tab:global_wilcoxon" in text and "1.20e-05" in text and "Linear Probe" in text
    lp = [ln for ln in text.splitlines() if ln.split("&")[1:2] and "Linear Probe" in ln.split("&")[1]
          and "W/T/L" not in ln]
    assert any("9/0/0" in ln for ln in lp)  # p_holm = 5e-4 still significant


# ------------------------------------------------------------------------- helpers
def test_rank_marks_ties_and_nan():
    assert gp.rank_marks([1.0, 3.0, 2.0]) == ["", "best", "second"]
    assert gp.rank_marks([3.0, 3.04, 2.0]) == ["best", "best", "second"]  # equal after rounding
    assert gp.rank_marks([float("nan"), 2.0]) == ["", "best"]


def test_pareto_front():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([50.0, 60.0, 55.0, 70.0])
    assert gp.pareto_front(x, y).tolist() == [0, 1, 3]


def test_acc_scale_and_params_format():
    assert gp.acc_scale([0.2, 0.9]) == 100.0
    assert gp.acc_scale([20.0, 90.0]) == 1.0
    assert gp.format_params(0) == "0"
    assert gp.format_params(1_500_000) == "1.50M"
    assert gp.latex_escape("a_b&c%") == r"a\_b\&c\%"


def test_percent_inputs_not_rescaled(tmp_path):
    res = tmp_path / "results"
    results = make_main(res, np.random.default_rng(5))
    results["top1_acc"] = results["top1_acc"] * 100
    results.to_csv(res / "main_results.csv", index=False)
    (res / "main_summary.csv").unlink()
    _, _, tab_dir = _run(res, tmp_path)
    text = (tab_dir / "tab_main_results.tex").read_text(encoding="utf-8")
    assert "6000" not in text and "\\pm" in text
