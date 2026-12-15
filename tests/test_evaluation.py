"""Unit tests for src.evaluation.metrics and src.evaluation.stats (offline, synthetic)."""

import math
import time

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    measure_inference_latency,
    top_confused_pairs,
)
from src.evaluation.stats import (
    aggregate_experiment_table,
    aggregate_seed_runs,
    mcnemar_test,
    paired_significance_test,
)


# ---------------------------------------------------------------- metrics
class TestClassificationMetrics:
    def test_perfect_prediction(self):
        y = np.array([0, 1, 2, 2, 1, 0])
        m = compute_classification_metrics(y, y, num_classes=3)
        assert m["top1_acc"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["macro_precision"] == 1.0
        assert m["macro_recall"] == 1.0
        assert m["per_class_f1"] == [1.0, 1.0, 1.0]
        assert m["support"] == [2, 2, 2]

    def test_completely_wrong(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        p = (y + 1) % 3
        m = compute_classification_metrics(y, p, num_classes=3)
        assert m["top1_acc"] == 0.0
        assert m["macro_f1"] == 0.0
        assert m["macro_precision"] == 0.0
        assert m["macro_recall"] == 0.0

    def test_imbalanced_and_values_in_unit_interval(self):
        # 8 samples of class 0, 2 of class 1; classifier always predicts 0.
        y = np.array([0] * 8 + [1] * 2)
        p = np.zeros(10, dtype=int)
        m = compute_classification_metrics(y, p)
        assert m["top1_acc"] == pytest.approx(0.8)
        # class 0: P=0.8, R=1, F1=8/9 ; class 1: never predicted -> 0 (zero_division=0)
        assert m["per_class_f1"] == pytest.approx([8 / 9, 0.0])
        assert m["macro_f1"] == pytest.approx(4 / 9)
        assert m["macro_precision"] == pytest.approx(0.4)
        assert m["macro_recall"] == pytest.approx(0.5)
        for k in ("top1_acc", "macro_f1", "macro_precision", "macro_recall"):
            assert 0.0 <= m[k] <= 1.0
        assert m["macro_f1"] < m["top1_acc"]  # macro-F1 penalises the minority-class failure

    def test_num_classes_includes_absent_classes(self):
        y = np.array([0, 0, 1, 1])
        m = compute_classification_metrics(y, y, num_classes=4)
        assert len(m["per_class_f1"]) == 4
        assert m["per_class_f1"] == [1.0, 1.0, 0.0, 0.0]
        assert m["macro_f1"] == pytest.approx(0.5)
        assert m["top1_acc"] == 1.0

    def test_accepts_torch_tensors(self):
        torch = pytest.importorskip("torch")
        y = torch.tensor([0, 1, 1, 0])
        p = torch.tensor([0, 1, 0, 0])
        m = compute_classification_metrics(y, p)
        assert m["top1_acc"] == pytest.approx(0.75)

    def test_empty_input_does_not_crash(self):
        m = compute_classification_metrics([], [], num_classes=3)
        assert m["top1_acc"] == 0.0 and m["macro_f1"] == 0.0
        assert m["per_class_f1"] == [0.0, 0.0, 0.0]

    def test_shape_mismatch_and_out_of_range(self):
        with pytest.raises(ValueError):
            compute_classification_metrics([0, 1], [0])
        with pytest.raises(ValueError):
            compute_classification_metrics([0, 3], [0, 1], num_classes=3)


class TestConfusion:
    def test_confusion_matrix_counts(self):
        y = [0, 0, 0, 1, 1, 2]
        p = [0, 1, 1, 1, 2, 2]
        cm = compute_confusion_matrix(y, p, num_classes=3)
        expected = np.array([[1, 2, 0], [0, 1, 1], [0, 0, 1]])
        np.testing.assert_array_equal(cm, expected)
        assert np.issubdtype(cm.dtype, np.integer)
        assert cm.sum() == len(y)

    def test_confusion_matrix_infers_size_and_pads(self):
        cm = compute_confusion_matrix([0, 2], [0, 2])
        assert cm.shape == (3, 3)
        cm4 = compute_confusion_matrix([0, 1], [0, 1], num_classes=4)
        assert cm4.shape == (4, 4) and cm4.trace() == 2
        assert compute_confusion_matrix([], [], num_classes=2).shape == (2, 2)

    def test_top_confused_pairs_excludes_diagonal_and_sorted(self):
        cm = np.array(
            [
                [50, 7, 1],
                [3, 40, 9],
                [0, 5, 99],
            ]
        )
        pairs = top_confused_pairs(cm, class_names=["a", "b", "c"], top_k=10)
        assert all(d["true_idx"] != d["pred_idx"] for d in pairs)
        counts = [d["count"] for d in pairs]
        assert counts == sorted(counts, reverse=True)
        assert counts == [9, 7, 5, 3, 1]  # zero entries omitted
        top = pairs[0]
        assert (top["true_class"], top["pred_class"]) == ("b", "c")
        assert top["rate"] == pytest.approx(9 / 52)

    def test_top_confused_pairs_top_k_and_ties(self):
        cm = np.array([[10, 2, 0], [2, 0, 0], [0, 0, 5]])
        pairs = top_confused_pairs(cm, top_k=1)
        assert len(pairs) == 1
        # Equal counts -> higher rate first: row 1 (2/2=1.0) beats row 0 (2/12).
        assert (pairs[0]["true_idx"], pairs[0]["pred_idx"]) == (1, 0)
        assert pairs[0]["true_class"] == 1  # index used when no names given

    def test_top_confused_pairs_perfect_classifier(self):
        assert top_confused_pairs(np.eye(4, dtype=int) * 10) == []


class TestLatency:
    def test_measure_inference_latency(self):
        calls = {"n": 0}

        def fn():
            calls["n"] += 1
            time.sleep(0.002)
            return calls["n"]

        r = measure_inference_latency(fn, n_samples=100, warmup=2, repeats=3)
        assert calls["n"] == 5  # warmup + repeats
        assert r["total_ms"] >= 1.5
        assert r["ms_per_sample"] == pytest.approx(r["total_ms"] / 100)
        assert r["min_ms"] <= r["total_ms"]
        assert r["std_ms"] >= 0.0
        assert r["repeats"] == 3 and r["n_samples"] == 100

    def test_single_repeat_and_invalid_args(self):
        r = measure_inference_latency(lambda: None, n_samples=1, warmup=0, repeats=1)
        assert r["std_ms"] == 0.0
        with pytest.raises(ValueError):
            measure_inference_latency(lambda: None, n_samples=0)


# ---------------------------------------------------------------- stats
class TestAggregateSeedRuns:
    def test_single_value(self):
        s = aggregate_seed_runs([0.75])
        assert s["n"] == 1
        assert s["mean"] == 0.75
        assert s["std"] == 0.0 and s["sem"] == 0.0 and s["ci95_half"] == 0.0

    def test_constant_values(self):
        s = aggregate_seed_runs([0.5, 0.5, 0.5])
        assert s["std"] == 0.0 and s["ci95_half"] == 0.0
        assert s["ci95_low"] == s["ci95_high"] == 0.5

    def test_three_seeds_t_interval(self):
        vals = [0.80, 0.82, 0.84]
        s = aggregate_seed_runs(vals, scale=100.0)
        assert s["mean"] == pytest.approx(82.0)
        assert s["std"] == pytest.approx(2.0)  # ddof=1
        assert s["sem"] == pytest.approx(2.0 / math.sqrt(3))
        expected_half = sps.t.ppf(0.975, 2) * 2.0 / math.sqrt(3)
        assert s["ci95_half"] == pytest.approx(expected_half)
        assert s["ci95_half"] == pytest.approx(4.968, abs=1e-3)
        assert s["formatted"] == "82.00 ± 2.00"

    def test_empty_and_nan(self):
        assert aggregate_seed_runs([])["n"] == 0
        s = aggregate_seed_runs([0.5, float("nan"), 0.7])
        assert s["n"] == 2 and s["mean"] == pytest.approx(0.6)


class TestPairedSignificance:
    def test_identical_scores(self):
        a = [0.8, 0.7, 0.9]
        r = paired_significance_test(a, a)
        assert r["mean_diff"] == 0.0
        assert r["t_pvalue"] == 1.0 and r["wilcoxon_pvalue"] == 1.0

    def test_clear_difference(self):
        rng = np.random.default_rng(0)
        b = rng.uniform(0.5, 0.7, size=20)
        a = b + 0.10 + rng.normal(0, 0.01, size=20)
        r = paired_significance_test(a, b)
        assert r["mean_diff"] == pytest.approx(0.10, abs=0.01)
        assert r["t_pvalue"] < 0.05
        assert r["wilcoxon_pvalue"] < 0.05
        assert r["t_stat"] > 0

    def test_matches_scipy_ttest_rel(self):
        a = [0.81, 0.79, 0.85]
        b = [0.75, 0.76, 0.78]
        r = paired_significance_test(a, b)
        ref = sps.ttest_rel(a, b)
        assert r["t_stat"] == pytest.approx(ref.statistic)
        assert r["t_pvalue"] == pytest.approx(ref.pvalue)

    def test_edge_cases(self):
        r1 = paired_significance_test([0.9], [0.8])  # n = 1
        assert r1["n"] == 1 and math.isnan(r1["t_pvalue"])
        rc = paired_significance_test([0.9, 0.8, 0.7], [0.8, 0.7, 0.6])  # constant diff
        assert rc["t_stat"] == math.inf and rc["t_pvalue"] == 0.0
        with pytest.raises(ValueError):
            paired_significance_test([1, 2], [1])


class TestMcNemar:
    def test_identical_predictions(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        p = np.array([0, 1, 1, 0, 2, 2])
        r = mcnemar_test(y, p, p)
        assert r["n01"] == 0 and r["n10"] == 0
        assert r["p_value"] == 1.0

    def test_one_sided_improvement_exact(self):
        # B fixes 20 errors of A and breaks none.
        y = np.zeros(100, dtype=int)
        pa = np.zeros(100, dtype=int)
        pa[:20] = 1
        pb = np.zeros(100, dtype=int)
        r = mcnemar_test(y, pa, pb)
        assert r["n01"] == 20 and r["n10"] == 0
        assert r["method"] == "exact"
        assert r["p_value"] < 0.01
        assert r["p_value"] == pytest.approx(2 * 0.5**20)
        assert r["acc_b"] > r["acc_a"]

    def test_chi_square_branch(self):
        y = np.zeros(200, dtype=int)
        pa = np.zeros(200, dtype=int)
        pa[:40] = 1  # A wrong on 0..39
        pb = np.zeros(200, dtype=int)
        pb[40:50] = 1  # B wrong on 40..49
        r = mcnemar_test(y, pa, pb)
        assert (r["n01"], r["n10"]) == (40, 10)
        assert r["method"] == "chi2_cc"
        assert r["statistic"] == pytest.approx((30 - 1) ** 2 / 50)
        assert r["p_value"] < 0.01
        r_exact = mcnemar_test(y, pa, pb, exact=True)
        assert r_exact["method"] == "exact" and r_exact["p_value"] < 0.01

    def test_balanced_disagreement_not_significant(self):
        y = np.zeros(20, dtype=int)
        pa = np.zeros(20, dtype=int)
        pa[:5] = 1
        pb = np.zeros(20, dtype=int)
        pb[5:10] = 1
        r = mcnemar_test(y, pa, pb)
        assert r["n01"] == r["n10"] == 5
        assert r["p_value"] == pytest.approx(1.0)


class TestAggregateExperimentTable:
    def _raw(self):
        rows = []
        for method, base in (("zero_shot", 0.40), ("prolip", 0.80)):
            for shot in (1, 4):
                for i, seed in enumerate((42, 123, 456)):
                    rows.append(
                        {
                            "model": "ViT-B-16",
                            "dataset": "eurosat",
                            "method": method,
                            "shot": shot,
                            "seed": seed,
                            "acc": base + 0.01 * shot + 0.01 * i,
                            "macro_f1": base - 0.05 + 0.01 * i,
                            "train_time_sec": 1.0 + i,
                            "trainable_params": 0 if method == "zero_shot" else 262144,
                        }
                    )
        return pd.DataFrame(rows)

    def test_summary_table(self):
        df = self._raw()
        metrics = ["acc", "macro_f1", "train_time_sec", "trainable_params"]
        out = aggregate_experiment_table(df, ["model", "dataset", "method", "shot"], metrics)
        assert len(out) == 4
        assert (out["n_runs"] == 3).all()
        for m in metrics:
            for s in ("mean", "std", "ci95"):
                assert f"{m}_{s}" in out.columns
        row = out[(out.method == "prolip") & (out.shot == 4)].iloc[0]
        assert row["acc_mean"] == pytest.approx(0.85)
        assert row["acc_std"] == pytest.approx(0.01)
        assert row["train_time_sec_mean"] == pytest.approx(2.0)
        assert row["trainable_params_std"] == 0.0
        assert row["acc_ci95"] == pytest.approx(sps.t.ppf(0.975, 2) * 0.01 / math.sqrt(3))

    def test_single_run_groups_and_missing_columns(self):
        df = self._raw().iloc[[0]]
        out = aggregate_experiment_table(df, ["method"], ["acc"])
        assert len(out) == 1 and out.loc[0, "acc_std"] == 0.0 and out.loc[0, "n_runs"] == 1
        with pytest.raises(KeyError):
            aggregate_experiment_table(df, ["method"], ["nonexistent"])
