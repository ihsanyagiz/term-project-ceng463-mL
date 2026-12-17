"""Statistical aggregation and significance testing for few-shot experiments.

* :func:`aggregate_seed_runs` -- mean / std / SEM / 95 % t-confidence interval
  over repeated runs (seeds 42, 123, 456, 789, 1024 in this project).
* :func:`paired_significance_test` -- paired t-test + Wilcoxon signed-rank
  test between two methods evaluated on the same seeds / samples.
* :func:`mcnemar_test` -- McNemar test between two classifiers' predictions on
  the same test set (exact binomial or continuity-corrected chi-square).
* :func:`holm_bonferroni` -- Holm-Bonferroni step-down adjusted p-values for
  one family of tests (FWER control).
* :func:`global_wilcoxon` -- secondary cross-configuration test: seed-averaged
  scores of a reference method vs every other method, paired over
  configurations (e.g. model x dataset x shot).
* :func:`aggregate_experiment_table` -- raw run table -> per-configuration
  summary table (mean / std / CI over seeds).

All functions handle degenerate inputs (n = 1, identical scores, zero
discordant pairs) without raising; undefined quantities are reported as
documented below instead of NaN wherever a conventional value exists.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

__all__ = [
    "aggregate_seed_runs",
    "paired_significance_test",
    "mcnemar_test",
    "holm_bonferroni",
    "global_wilcoxon",
    "aggregate_experiment_table",
]


def _as_float_array(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _ci95_half(std: float, n: int) -> float:
    if n < 2:
        return 0.0
    return float(sps.t.ppf(0.975, df=n - 1) * std / math.sqrt(n))


def aggregate_seed_runs(
    values: Sequence[float], scale: float = 1.0, decimals: int = 2
) -> dict:
    """Summarise a metric over repeated runs.

    Args:
        values: One value per run (seed). NaNs are dropped.
        scale: Multiplier applied before summarising (use ``100.0`` to report
            ``[0, 1]`` accuracies as percentages).
        decimals: Decimal places used in ``formatted``.

    Returns:
        dict with
          * ``mean``;
          * ``std`` -- sample standard deviation (``ddof=1``) if ``n > 1``,
            else ``0.0``;
          * ``sem`` -- ``std / sqrt(n)`` (``0.0`` for ``n <= 1``);
          * ``ci95_half`` -- half-width of the two-sided 95 % Student-t
            interval, ``t_{0.975, n-1} * sem`` (``0.0`` for ``n <= 1``);
          * ``ci95_low`` / ``ci95_high`` -- ``mean -/+ ci95_half``;
          * ``n`` -- number of (non-NaN) values;
          * ``formatted`` -- ``"<mean> ± <std>"``, e.g. ``"84.20 ± 0.75"``.
        For an empty input ``mean`` etc. are NaN and ``formatted`` is ``"n/a"``.
    """
    arr = _as_float_array(values) * float(scale)
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    if n == 0:
        nan = float("nan")
        return {
            "mean": nan, "std": nan, "sem": nan, "ci95_half": nan,
            "ci95_low": nan, "ci95_high": nan, "n": 0, "formatted": "n/a",
        }
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    half = _ci95_half(std, n)
    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_half": half,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "n": n,
        "formatted": f"{mean:.{decimals}f} ± {std:.{decimals}f}",
    }


def paired_significance_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict:
    """Paired comparison of two methods on matched units (seeds or samples).

    ``mean_diff`` is ``mean(scores_a - scores_b)`` (positive -> A better).

    Edge cases:
      * all differences zero -> ``t_stat = 0``, ``t_pvalue = 1``,
        ``wilcoxon_stat = 0``, ``wilcoxon_pvalue = 1``;
      * constant non-zero difference (zero variance) -> ``t_stat = ±inf``,
        ``t_pvalue = 0``;
      * ``n < 2`` -> t-test statistics are NaN; ``n < 1`` non-zero
        differences -> Wilcoxon statistics are NaN.
    Note that with very few pairs the exact Wilcoxon test cannot reach small
    p-values (e.g. its minimum two-sided p with n = 3 is 0.25).

    Returns:
        dict with ``n``, ``mean_diff``, ``std_diff``, ``t_stat``,
        ``t_pvalue``, ``wilcoxon_stat``, ``wilcoxon_pvalue``.
    """
    a = _as_float_array(scores_a)
    b = _as_float_array(scores_b)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")
    mask = ~(np.isnan(a) | np.isnan(b))
    d = a[mask] - b[mask]
    n = int(d.size)
    nan = float("nan")
    out: dict[str, Any] = {
        "n": n,
        "mean_diff": float(d.mean()) if n else nan,
        "std_diff": float(d.std(ddof=1)) if n > 1 else (0.0 if n == 1 else nan),
        "t_stat": nan,
        "t_pvalue": nan,
        "wilcoxon_stat": nan,
        "wilcoxon_pvalue": nan,
    }
    if n == 0:
        return out

    if np.all(d == 0):
        out.update(t_stat=0.0, t_pvalue=1.0, wilcoxon_stat=0.0, wilcoxon_pvalue=1.0)
        return out

    # Paired t-test.
    if n >= 2:
        if np.allclose(d, d[0]):
            out["t_stat"] = math.copysign(math.inf, d[0])
            out["t_pvalue"] = 0.0
        else:
            res = sps.ttest_rel(a[mask], b[mask])
            out["t_stat"] = float(res.statistic)
            out["t_pvalue"] = float(res.pvalue)

    # Wilcoxon signed-rank test (zero differences discarded, "wilcox" method).
    nz = d[d != 0]
    if nz.size >= 1:
        try:
            res = sps.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            out["wilcoxon_stat"] = float(res.statistic)
            out["wilcoxon_pvalue"] = float(res.pvalue)
        except ValueError:
            pass
    return out


def mcnemar_test(
    y_true: Any, pred_a: Any, pred_b: Any, exact: bool | None = None
) -> dict:
    """McNemar test for two classifiers evaluated on the same test set.

    ``n01`` = #samples A got wrong but B got right; ``n10`` = #samples A got
    right but B got wrong. Under H0 (equal error rates) ``n01 ~ Bin(n01+n10, 0.5)``.

    Args:
        exact: ``True`` -> exact two-sided binomial test;
            ``False`` -> chi-square with continuity correction,
            ``(|n01 - n10| - 1)^2 / (n01 + n10)`` with 1 d.o.f.;
            ``None`` (default) -> exact if ``n01 + n10 < 25`` else chi-square.

    Returns:
        dict with ``n01``, ``n10``, ``n_discordant``, ``statistic``,
        ``p_value``, ``method`` (``"exact"`` or ``"chi2_cc"``),
        ``acc_a``, ``acc_b``. With no discordant pairs: ``statistic = 0``,
        ``p_value = 1``.
    """
    yt = np.asarray(y_true).reshape(-1)
    pa = np.asarray(pred_a).reshape(-1)
    pb = np.asarray(pred_b).reshape(-1)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValueError("y_true, pred_a and pred_b must have the same length.")
    ca = pa == yt
    cb = pb == yt
    n01 = int(np.sum(~ca & cb))
    n10 = int(np.sum(ca & ~cb))
    m = n01 + n10
    use_exact = (m < 25) if exact is None else bool(exact)
    method = "exact" if use_exact else "chi2_cc"

    if m == 0:
        stat, p = 0.0, 1.0
    elif use_exact:
        stat = float(min(n01, n10))
        p = float(sps.binomtest(n01, m, 0.5, alternative="two-sided").pvalue)
    else:
        stat = float((abs(n01 - n10) - 1) ** 2 / m)
        p = float(sps.chi2.sf(stat, df=1))
    p = min(1.0, p)

    n = int(yt.size)
    return {
        "n01": n01,
        "n10": n10,
        "n_discordant": m,
        "statistic": stat,
        "p_value": p,
        "method": method,
        "acc_a": float(ca.mean()) if n else float("nan"),
        "acc_b": float(cb.mean()) if n else float("nan"),
    }


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values for one family of tests.

    With the ``m`` non-NaN p-values sorted ascending, ``p_(1) <= ... <= p_(m)``,
    the adjusted values are

        ``p_holm_(i) = min(1, max_{j <= i} (m - j + 1) * p_(j))``

    and are returned in the **original order**. Rejecting every hypothesis with
    ``p_holm < alpha`` controls the family-wise error rate at ``alpha``.
    NaN inputs stay NaN and do not count towards ``m``. An empty input gives an
    empty array.
    """
    p = _as_float_array(p_values)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid = np.flatnonzero(~np.isnan(p))
    m = int(valid.size)
    if m == 0:
        return out
    if np.any((p[valid] < 0) | (p[valid] > 1)):
        raise ValueError("p-values must lie in [0, 1].")
    order = valid[np.argsort(p[valid], kind="mergesort")]  # stable: ties keep input order
    adj = np.minimum(1.0, (m - np.arange(m)) * p[order])
    out[order] = np.minimum(1.0, np.maximum.accumulate(adj))
    return out


def global_wilcoxon(
    df: pd.DataFrame,
    reference: str,
    config_cols: Sequence[str] = ("model", "dataset", "shot"),
    method_col: str = "method",
    metric: str = "top1_acc",
    baselines: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cross-configuration paired test of ``reference`` against every baseline.

    The per-run table ``df`` (one row per seed) is first averaged over seeds
    within every ``config_cols + [method_col]`` group; the reference and each
    baseline are then paired over the configurations both cover, and compared
    with :func:`paired_significance_test` (Wilcoxon signed-rank + paired t-test).
    ``mean_diff = mean(reference - baseline)`` (positive -> reference better).

    Returns one row per baseline with ``method_a, method_b, metric, n_configs,
    n_wins, n_losses, n_ties, mean_diff, std_diff, wilcoxon_stat,
    wilcoxon_pvalue, t_stat, t_pvalue, wilcoxon_p_holm`` (Holm over the
    baselines' Wilcoxon p-values). Empty frame (same columns) if ``reference``
    is absent.
    """
    config_cols = list(config_cols)
    columns = ["method_a", "method_b", "metric", "n_configs", "n_wins", "n_losses", "n_ties",
               "mean_diff", "std_diff", "wilcoxon_stat", "wilcoxon_pvalue", "t_stat", "t_pvalue",
               "wilcoxon_p_holm"]
    missing = [c for c in config_cols + [method_col, metric] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in DataFrame: {missing}")
    if not len(df) or reference not in set(df[method_col]):
        return pd.DataFrame(columns=columns)

    d = df[config_cols + [method_col]].copy()
    d[metric] = pd.to_numeric(df[metric], errors="coerce")
    means = d.groupby(config_cols + [method_col], sort=True)[metric].mean().unstack(method_col)
    if baselines is None:
        baselines = [m for m in means.columns if m != reference]
    rows = []
    for other in baselines:
        if other == reference or other not in means.columns:
            continue
        pair = means[[reference, other]].dropna()
        diff = (pair[reference] - pair[other]).to_numpy()
        r = paired_significance_test(pair[reference].to_numpy(), pair[other].to_numpy())
        rows.append({
            "method_a": reference, "method_b": other, "metric": metric,
            "n_configs": int(r["n"]),
            "n_wins": int(np.sum(diff > 0)), "n_losses": int(np.sum(diff < 0)), "n_ties": int(np.sum(diff == 0)),
            "mean_diff": r["mean_diff"], "std_diff": r["std_diff"],
            "wilcoxon_stat": r["wilcoxon_stat"], "wilcoxon_pvalue": r["wilcoxon_pvalue"],
            "t_stat": r["t_stat"], "t_pvalue": r["t_pvalue"],
        })
    out = pd.DataFrame(rows, columns=columns)
    if len(out):
        out["wilcoxon_p_holm"] = holm_bonferroni(out["wilcoxon_pvalue"].to_numpy())
    return out


def aggregate_experiment_table(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Collapse raw runs (one row per seed) into a per-configuration summary.

    Example input columns: ``model, dataset, method, shot, seed, acc,
    macro_f1, train_time_sec, trainable_params``; call with
    ``group_cols=["model", "dataset", "method", "shot"]``.

    For every metric ``m`` the output has ``m_mean``, ``m_std`` (``ddof=1``;
    ``0.0`` when a group has a single run) and ``m_ci95`` (t-interval
    half-width, ``0.0`` for a single run), plus ``n_runs`` (rows per group).
    NaN metric values are ignored per metric. The result is sorted by
    ``group_cols`` and has a fresh RangeIndex.
    """
    group_cols = list(group_cols)
    metric_cols = list(metric_cols)
    missing = [c for c in group_cols + metric_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in DataFrame: {missing}")

    rows = []
    for key, g in df.groupby(group_cols, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["n_runs"] = int(len(g))
        for m in metric_cols:
            s = aggregate_seed_runs(pd.to_numeric(g[m], errors="coerce").to_numpy())
            row[f"{m}_mean"] = s["mean"]
            row[f"{m}_std"] = s["std"]
            row[f"{m}_ci95"] = s["ci95_half"]
        rows.append(row)

    columns = group_cols + ["n_runs"] + [
        f"{m}_{s}" for m in metric_cols for s in ("mean", "std", "ci95")
    ]
    return pd.DataFrame(rows, columns=columns).reset_index(drop=True)
