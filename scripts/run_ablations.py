"""Ablations, hyperparameter sensitivity and error analysis on cached features.

Produces every number for the paper's Ablation Study, Hyperparameter Sensitivity and
Error Analysis sections::

    python scripts/run_ablations.py                                  # everything
    python scripts/run_ablations.py --only prolip_lambda --datasets eurosat --shots 4

Inputs are the caches written by ``scripts/extract_features.py``
(``{cache_dir}/{model}_{dataset}.pt``). Outputs in ``--output-dir``:

* ``prolip_lambda_ablation.csv`` -- ProLIP trained for every ``lam`` in ``--lambdas``
  (``lam=0.0`` = no proximity penalty; fixed ``lr=1e-4`` by default): ``model, dataset, shot,
  seed, lam, lr, train_acc, val_acc, test_acc, test_macro_f1, weight_shift_fro, train_time_sec,
  final_train_loss, git_commit``. ``final_train_loss`` is the last-epoch training loss
  (``adapter.history["loss"][-1]``) -- a convergence check for large ``lam``.
* ``clip_adapter_sensitivity.csv`` -- CLIP-Adapter ``residual_ratio`` sweep:
  ``model, dataset, shot, seed, residual_ratio, lr, val_acc, test_acc, test_macro_f1, train_time_sec,
  git_commit``.
* ``tip_adapter_sensitivity.csv`` -- training-free Tip-Adapter ``alpha x beta`` grid:
  ``model, dataset, shot, seed, alpha, beta, val_acc, test_acc, test_macro_f1, git_commit``.
* ``confusion_{model}_{dataset}_shot{K}.npy`` -- ProLIP test confusion matrix (best-val
  ``lam`` per seed), summed over seeds; ``confusion_{model}_{dataset}_zero_shot.npy`` --
  zero-shot test confusion matrix (deterministic, single evaluation).
* ``error_analysis.json`` -- top confused pairs of both methods and, for each of the
  zero-shot top pairs, how its confusion rate changed after ProLIP (with ``git_commit``).
* ``ablation_config.json`` (last invocation) and ``ablation_config_{analysis}.json`` (per analysis,
  so staged ``--only`` runs keep their own record) -- arguments + ``git_commit``.

Every CSV row carries ``git_commit`` = ``git rev-parse --short HEAD`` (``"unknown"`` without git).

Protocol: few-shot train/val indices are drawn per seed with
:func:`src.data.splits.make_few_shot_splits` from the pool of all non-test cached splits;
the cached ``test`` split is the fixed test set. Every selection (ProLIP ``lr`` per ``lam``,
best ``lam`` for the error analysis, CLIP-Adapter ``lr`` per ratio) uses validation
accuracy only; test metrics are recorded for every grid point but never used to choose.
"""

from __future__ import annotations

import argparse
import datetime
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.splits import make_few_shot_splits  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_confusion_matrix,
    top_confused_pairs,
)
from src.methods.clip_adapter import CLIPAdapterClassifier  # noqa: E402
from src.methods.prolip import ProLIPAdapter, ProLIPConfig  # noqa: E402
from src.methods.tip_adapter import TipAdapterClassifier  # noqa: E402
from src.methods.zero_shot import ZeroShotClassifier  # noqa: E402
from src.utils.io import ensure_dir, save_csv, save_json  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

ANALYSES = ("prolip_lambda", "clip_adapter", "tip_adapter", "error_analysis")
DEFAULT_LAMBDAS = (0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0)
DEFAULT_RESIDUAL_RATIOS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
DEFAULT_TIP_ALPHAS = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0)
DEFAULT_TIP_BETAS = (1.0, 3.0, 5.5, 10.0)
REPRESENTATIVE_SHOTS = (4, 16)
DEFAULT_SEEDS = (42, 123, 456, 789, 1024)


def get_git_commit(repo: Path = ROOT) -> str:
    """Short hash of ``HEAD`` (``git rev-parse --short HEAD``) or ``"unknown"`` without git."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo), capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ---------------------------------------------------------------------- data
@dataclass
class Split:
    pre: torch.Tensor
    post: torch.Tensor
    labels: torch.Tensor
    residual: Optional[torch.Tensor] = None

    def subset(self, idx: Sequence[int]) -> "Split":
        i = torch.as_tensor(list(idx), dtype=torch.long)
        return Split(self.pre[i], self.post[i], self.labels[i], None if self.residual is None else self.residual[i])


@dataclass
class CacheData:
    model: str
    dataset: str
    class_names: List[str]
    text: torch.Tensor
    W0: torch.Tensor
    b0: Optional[torch.Tensor]
    head: Dict[str, Optional[float]]
    pool: Split
    test: Split

    @property
    def num_classes(self) -> int:
        return int(self.text.shape[0])


@dataclass
class FewShot:
    train: Split
    val: Split


def _split_from_dict(d: dict) -> Split:
    res = d.get("residual")
    return Split(d["pre"].float(), d["post"].float(), d["labels"].long(), None if res is None else res.float())


def load_cache(cache_dir: Path, model: str, dataset: str) -> Optional[CacheData]:
    """Load ``{model}_{dataset}.pt``; ``None`` (with a warning) if it does not exist."""
    path = Path(cache_dir) / f"{model}_{dataset}.pt"
    if not path.exists():
        print(f"[ablations] WARNING: missing cache {path}, skipping {model}/{dataset}")
        return None
    cache = torch.load(path, map_location="cpu", weights_only=False)
    splits = cache["splits"]
    if "pool" in splits and "test_indices" in cache:
        full = _split_from_dict(splits["pool"])
        test_indices = [int(i) for i in cache["test_indices"]]
        test_set = set(test_indices)
        trainval_indices = [i for i in range(len(full.labels)) if i not in test_set]
        if not trainval_indices or not test_indices:
            raise ValueError(f"{path} has empty train/val pool or test_indices")
        pool = full.subset(trainval_indices)
        test = full.subset(test_indices)
        has_res = full.residual is not None
    else:
        if "test" not in splits:
            raise ValueError(f"{path} has no 'test' split (or 'pool' + 'test_indices')")
        pool_parts = [_split_from_dict(splits[s]) for s in splits if s != "test"]
        if not pool_parts:
            raise ValueError(f"{path} has no train/val split to draw few-shot samples from")
        has_res = pool_parts[0].residual is not None
        pool = Split(
            torch.cat([p.pre for p in pool_parts]),
            torch.cat([p.post for p in pool_parts]),
            torch.cat([p.labels for p in pool_parts]),
            torch.cat([p.residual for p in pool_parts]) if has_res else None,
        )
        test = _split_from_dict(splits["test"])
    projector = cache["projector"]
    b0 = projector.get("b0")
    if has_res and b0 is None:  # SigLIP layout without a bias: train a zero-initialised one
        b0 = torch.zeros(projector["W0"].shape[1])
    return CacheData(
        model=model,
        dataset=dataset,
        class_names=list(cache.get("class_names", [])),
        text=cache["text"].float(),
        W0=projector["W0"].float(),
        b0=(b0.float() if has_res else None),
        head=ZeroShotClassifier.head_from_projector(projector),
        pool=pool,
        test=test,
    )


def few_shot_data(data: CacheData, shots: int, seed: int, val_per_class: Optional[int]) -> FewShot:
    split = make_few_shot_splits(data.pool.labels.tolist(), shots, seed, val_per_class=val_per_class)
    return FewShot(train=data.pool.subset(split.train), val=data.pool.subset(split.val))


def _metrics(y: torch.Tensor, pred: torch.Tensor, num_classes: int) -> Dict[str, float]:
    m = compute_classification_metrics(y, pred, num_classes=num_classes)
    return {"acc": m["top1_acc"], "macro_f1": m["macro_f1"]}


def _acc(y: torch.Tensor, pred: torch.Tensor) -> float:
    return float((pred.cpu() == y.cpu()).float().mean())


# ------------------------------------------------------------------- ProLIP
@dataclass
class SweepResult:
    rows: List[dict]
    best_adapter: ProLIPAdapter
    best_lam: float
    best_lr: float
    best_val_acc: float


@dataclass
class RunContext:
    args: argparse.Namespace
    device: str
    git_commit: str = "unknown"
    prolip_memo: Dict[Tuple[str, str, int, int], SweepResult] = field(default_factory=dict)


def _fit_prolip(data: CacheData, fs: FewShot, lam: float, lr: float, seed: int, ctx: RunContext) -> ProLIPAdapter:
    a = ctx.args
    cfg = ProLIPConfig(lam=lam, lr=lr, epochs=a.prolip_epochs, loss_type=a.prolip_loss, seed=seed, device=ctx.device)
    siglip = fs.train.residual is not None
    return ProLIPAdapter(cfg).fit(
        fs.train.pre,
        fs.train.labels,
        data.text,
        data.W0,
        b0=data.b0 if siglip else None,
        residual_train=fs.train.residual,
        logit_scale=data.head["logit_scale"],
        logit_bias=data.head["logit_bias"],
        pre_val=fs.val.pre,
        y_val=fs.val.labels,
        residual_val=fs.val.residual,
    )


def prolip_lambda_sweep(data: CacheData, fs: FewShot, shot: int, seed: int, ctx: RunContext) -> SweepResult:
    """Train ProLIP for every ``lam`` (``lr`` picked per ``lam`` on val); memoised per run key."""
    key = (data.model, data.dataset, shot, seed)
    if key in ctx.prolip_memo:
        return ctx.prolip_memo[key]
    rows: List[dict] = []
    best: Optional[Tuple[ProLIPAdapter, float, float]] = None
    for lam in ctx.args.lambdas:
        chosen: Optional[Tuple[ProLIPAdapter, float]] = None
        for lr in ctx.args.prolip_lrs:  # lr selected on validation only (first best wins)
            ad = _fit_prolip(data, fs, float(lam), float(lr), seed, ctx)
            if chosen is None or ad.val_acc > chosen[0].val_acc:
                chosen = (ad, float(lr))
        ad, lr = chosen
        test_pred = ad.predict(data.test.pre, data.test.residual)
        test_m = _metrics(data.test.labels, test_pred, data.num_classes)
        rows.append(
            {
                "model": data.model,
                "dataset": data.dataset,
                "shot": shot,
                "seed": seed,
                "lam": float(lam),
                "lr": lr,
                "train_acc": ad.score(fs.train.pre, fs.train.labels, fs.train.residual),
                "val_acc": ad.val_acc,
                "test_acc": test_m["acc"],
                "test_macro_f1": test_m["macro_f1"],
                "weight_shift_fro": ad.weight_shift(),
                "train_time_sec": ad.train_time_sec,
                "final_train_loss": float(ad.history["loss"][-1]) if ad.history["loss"] else float("nan"),
                "git_commit": ctx.git_commit,
            }
        )
        if best is None or ad.val_acc > best[0].val_acc:  # ties -> smaller lam (grid order)
            best = (ad, float(lam), lr)
    res = SweepResult(rows, best[0], best[1], best[2], float(best[0].val_acc))
    ctx.prolip_memo[key] = res
    return res


# ------------------------------------------------------------------ analyses
def _iter_runs(ctx: RunContext, shots: Sequence[int]):
    a = ctx.args
    for model in a.models:
        for dataset in a.datasets:
            data = load_cache(Path(a.cache_dir), model, dataset)
            if data is None:
                continue
            for shot in shots:
                for seed in a.seeds:
                    set_seed(seed)
                    yield data, shot, seed, few_shot_data(data, shot, seed, a.val_per_class)


def _sensitivity_shots(args: argparse.Namespace) -> List[int]:
    if args.sensitivity_shots:
        return list(args.sensitivity_shots)
    rep = [s for s in args.shots if s in REPRESENTATIVE_SHOTS]
    return rep or list(args.shots)


def run_prolip_lambda(ctx: RunContext) -> List[dict]:
    rows: List[dict] = []
    for data, shot, seed, fs in _iter_runs(ctx, ctx.args.shots):
        t0 = time.perf_counter()
        res = prolip_lambda_sweep(data, fs, shot, seed, ctx)
        rows.extend(res.rows)
        print(f"[prolip_lambda] {data.model}/{data.dataset} K={shot} seed={seed}: best val lam={res.best_lam} "
              f"(val={res.best_val_acc:.4f}) [{time.perf_counter() - t0:.1f}s]")
    return rows


def run_clip_adapter(ctx: RunContext) -> List[dict]:
    a = ctx.args
    rows: List[dict] = []
    for data, shot, seed, fs in _iter_runs(ctx, _sensitivity_shots(a)):
        for ratio in a.residual_ratios:
            chosen: Optional[Tuple[CLIPAdapterClassifier, float]] = None
            for lr in a.clip_adapter_lrs:  # lr selected on validation only
                clf = CLIPAdapterClassifier(
                    residual_ratio=float(ratio), lr=float(lr), epochs=a.clip_adapter_epochs, seed=seed, device=ctx.device
                ).fit(fs.train.post, fs.train.labels, data.text, **data.head)
                val_acc = _acc(fs.val.labels, clf.predict(fs.val.post))
                if chosen is None or val_acc > chosen[1]:
                    chosen = (clf, val_acc)
            clf, val_acc = chosen
            test_m = _metrics(data.test.labels, clf.predict(data.test.post), data.num_classes)
            rows.append(
                {
                    "model": data.model,
                    "dataset": data.dataset,
                    "shot": shot,
                    "seed": seed,
                    "residual_ratio": float(ratio),
                    "lr": clf.lr,
                    "val_acc": val_acc,
                    "test_acc": test_m["acc"],
                    "test_macro_f1": test_m["macro_f1"],
                    "train_time_sec": clf.train_time_sec,
                    "git_commit": ctx.git_commit,
                }
            )
        print(f"[clip_adapter] {data.model}/{data.dataset} K={shot} seed={seed}: {len(a.residual_ratios)} ratios done")
    return rows


def run_tip_adapter(ctx: RunContext) -> List[dict]:
    a = ctx.args
    rows: List[dict] = []
    for data, shot, seed, fs in _iter_runs(ctx, _sensitivity_shots(a)):
        tip = TipAdapterClassifier(device=ctx.device).fit(fs.train.post, fs.train.labels, data.text, **data.head)
        for alpha in a.tip_alphas:
            for beta in a.tip_betas:
                val_pred = tip.predict_logits(fs.val.post, alpha=alpha, beta=beta).argmax(dim=-1)
                test_pred = tip.predict_logits(data.test.post, alpha=alpha, beta=beta).argmax(dim=-1)
                test_m = _metrics(data.test.labels, test_pred, data.num_classes)
                rows.append(
                    {
                        "model": data.model,
                        "dataset": data.dataset,
                        "shot": shot,
                        "seed": seed,
                        "alpha": float(alpha),
                        "beta": float(beta),
                        "val_acc": _acc(fs.val.labels, val_pred),
                        "test_acc": test_m["acc"],
                        "test_macro_f1": test_m["macro_f1"],
                        "git_commit": ctx.git_commit,
                    }
                )
        print(f"[tip_adapter] {data.model}/{data.dataset} K={shot} seed={seed}: "
              f"{len(a.tip_alphas) * len(a.tip_betas)} grid points done")
    return rows


def _pair_key(p: dict) -> Tuple[int, int]:
    return int(p["true_idx"]), int(p["pred_idx"])


def _rate(cm: np.ndarray, i: int, j: int) -> float:
    tot = cm[i].sum()
    return float(cm[i, j] / tot) if tot > 0 else 0.0


def compare_confusions(cm_zs: np.ndarray, cm_pl: np.ndarray, class_names, top_k: int, tol: float) -> dict:
    """Track how the zero-shot top confused pairs change after ProLIP (rates are seed-count invariant)."""
    zs_pairs = top_confused_pairs(cm_zs, class_names, top_k=top_k)
    pl_pairs = top_confused_pairs(cm_pl, class_names, top_k=top_k)
    changes = []
    for p in zs_pairs:
        i, j = _pair_key(p)
        after = _rate(cm_pl, i, j)
        delta = after - p["rate"]
        status = "improved" if delta < -tol else ("worsened" if delta > tol else "unchanged")
        changes.append(
            {
                "true_idx": i,
                "pred_idx": j,
                "true_class": p["true_class"],
                "pred_class": p["pred_class"],
                "zero_shot_count": p["count"],
                "zero_shot_rate": p["rate"],
                "prolip_count_total": int(cm_pl[i, j]),
                "prolip_rate": after,
                "delta_rate": delta,
                "status": status,
            }
        )
    zs_keys = {_pair_key(p) for p in zs_pairs}
    summary = {s: sum(c["status"] == s for c in changes) for s in ("improved", "unchanged", "worsened")}
    return {
        "zero_shot_top_pairs": zs_pairs,
        "prolip_top_pairs": pl_pairs,
        "zero_shot_pair_changes": changes,
        "new_prolip_pairs": [p for p in pl_pairs if _pair_key(p) not in zs_keys],
        "summary": summary,
    }


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def run_error_analysis(ctx: RunContext, out_dir: Path) -> dict:
    a = ctx.args
    shot = a.error_shot if a.error_shot is not None else max(a.shots)
    entries = []
    for model in a.models:
        for dataset in a.datasets:
            data = load_cache(Path(a.cache_dir), model, dataset)
            if data is None:
                continue
            c = data.num_classes
            names = data.class_names if len(data.class_names) == c else None
            y_test = data.test.labels

            zs_pred = ZeroShotClassifier().predict(data.test.post, data.text, **data.head)
            cm_zs = compute_confusion_matrix(y_test, zs_pred, num_classes=c)
            zs_m = _metrics(y_test, zs_pred, c)

            cm_pl = np.zeros((c, c), dtype=np.int64)
            per_seed = []
            for seed in a.seeds:
                set_seed(seed)
                fs = few_shot_data(data, shot, seed, a.val_per_class)
                res = prolip_lambda_sweep(data, fs, shot, seed, ctx)
                pred = res.best_adapter.predict(data.test.pre, data.test.residual)
                cm_pl += compute_confusion_matrix(y_test, pred, num_classes=c)
                m = _metrics(y_test, pred, c)
                per_seed.append(
                    {"seed": seed, "best_lam": res.best_lam, "best_lr": res.best_lr, "val_acc": res.best_val_acc,
                     "test_acc": m["acc"], "test_macro_f1": m["macro_f1"]}
                )

            zs_file = f"confusion_{model}_{dataset}_zero_shot.npy"
            pl_file = f"confusion_{model}_{dataset}_shot{shot}.npy"
            np.save(out_dir / zs_file, cm_zs)
            np.save(out_dir / pl_file, cm_pl)
            entry = {
                "model": model,
                "dataset": dataset,
                "shot": shot,
                "seeds": list(a.seeds),
                "num_classes": c,
                "class_names": names,
                "zero_shot": {"test_acc": zs_m["acc"], "test_macro_f1": zs_m["macro_f1"], "confusion_file": zs_file},
                "prolip": {
                    "selection": "best validation lam per seed (lr per lam also on validation)",
                    "per_seed": per_seed,
                    "test_acc_mean": float(np.mean([r["test_acc"] for r in per_seed])),
                    "test_macro_f1_mean": float(np.mean([r["test_macro_f1"] for r in per_seed])),
                    "confusion_file": pl_file,
                    "confusion_aggregation": f"sum over {len(a.seeds)} seeds",
                },
            }
            entry.update(compare_confusions(cm_zs, cm_pl, names, a.top_k, a.rate_tol))
            entries.append(entry)
            print(f"[error_analysis] {model}/{dataset} K={shot}: zero-shot acc={zs_m['acc']:.4f}, "
                  f"ProLIP acc={entry['prolip']['test_acc_mean']:.4f}, pairs {entry['summary']}")
    return {
        "git_commit": ctx.git_commit,
        "shot": shot,
        "top_k": a.top_k,
        "rate_tol": a.rate_tol,
        "note": "rate = count / true-class total; ProLIP counts are summed over seeds, so compare rates.",
        "entries": _jsonable(entries),
    }


# ----------------------------------------------------------------------- CLI
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cache-dir", default="cache/features")
    p.add_argument("--output-dir", default="results/ablations")
    p.add_argument("--models", nargs="+", default=["clip_vit_b16", "siglip_vit_b16"])
    p.add_argument("--datasets", nargs="+", default=["eurosat", "dtd", "flowers102"])
    p.add_argument("--shots", nargs="+", type=int, default=[1, 4, 16])
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--only", nargs="+", default=["all"], choices=("all",) + ANALYSES)
    p.add_argument("--val-per-class", type=int, default=None, help="default min(K, 4) (CoOp protocol)")
    # ProLIP (analysis 1 + error analysis)
    p.add_argument("--lambdas", nargs="+", type=float, default=list(DEFAULT_LAMBDAS))
    p.add_argument("--prolip-lrs", nargs="+", type=float, default=[1e-4],
                   help="protocol: fixed 1e-4; with several values lr is picked per lam on val")
    p.add_argument("--prolip-epochs", type=int, default=300)
    p.add_argument("--prolip-loss", default="ce", choices=("ce", "sigmoid"))
    # CLIP-Adapter (analysis 2)
    p.add_argument("--residual-ratios", nargs="+", type=float, default=list(DEFAULT_RESIDUAL_RATIOS))
    p.add_argument("--clip-adapter-lrs", nargs="+", type=float, default=[1e-3], help="lr picked per ratio on val")
    p.add_argument("--clip-adapter-epochs", type=int, default=50)
    # Tip-Adapter (analysis 3)
    p.add_argument("--tip-alphas", nargs="+", type=float, default=list(DEFAULT_TIP_ALPHAS))
    p.add_argument("--tip-betas", nargs="+", type=float, default=list(DEFAULT_TIP_BETAS))
    p.add_argument("--sensitivity-shots", nargs="+", type=int, default=None,
                   help="shots for analyses 2-3; default: 4 and 16 if in --shots, else --shots")
    # Error analysis (analysis 4)
    p.add_argument("--error-shot", type=int, default=None, help="default max(--shots)")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--rate-tol", type=float, default=1e-9, help="|delta rate| <= tol counts as unchanged")
    return p.parse_args(argv)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def main(argv=None) -> Dict[str, Path]:
    args = parse_args(argv)
    only = set(ANALYSES) if "all" in args.only else set(args.only)
    ctx = RunContext(args=args, device=resolve_device(args.device), git_commit=get_git_commit())
    out_dir = ensure_dir(args.output_dir)
    print(f"[ablations] git_commit={ctx.git_commit} analyses={sorted(only)} device={ctx.device} "
          f"models={args.models} datasets={args.datasets} shots={args.shots} seeds={args.seeds}")
    config = {**vars(args), "git_commit": ctx.git_commit, "device_resolved": ctx.device,
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    save_json(config, out_dir / "ablation_config.json")
    for name in sorted(only):
        save_json(config, out_dir / f"ablation_config_{name}.json")

    written: Dict[str, Path] = {}
    if "prolip_lambda" in only:
        written["prolip_lambda"] = save_csv(run_prolip_lambda(ctx), out_dir / "prolip_lambda_ablation.csv")
    if "clip_adapter" in only:
        written["clip_adapter"] = save_csv(run_clip_adapter(ctx), out_dir / "clip_adapter_sensitivity.csv")
    if "tip_adapter" in only:
        written["tip_adapter"] = save_csv(run_tip_adapter(ctx), out_dir / "tip_adapter_sensitivity.csv")
    if "error_analysis" in only:
        written["error_analysis"] = save_json(run_error_analysis(ctx, out_dir), out_dir / "error_analysis.json")
    for name, path in written.items():
        print(f"[ablations] wrote {name}: {path}")
    return written


if __name__ == "__main__":
    main()
