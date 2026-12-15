"""Extract and cache pre/post-projection image features and text prototypes.

Usage (from the repo root)::

    python scripts/extract_features.py --model clip_vit_b16 --dataset eurosat
    python scripts/extract_features.py --model all --dataset all --download --skip-existing

Each dataset is loaded as one G01 :class:`~src.data.datasets.DatasetPool` (official
train+val pool plus fixed test set; a fixed stratified hold-out for EuroSAT). The whole
pool is encoded once, so the experiment runner only needs the ``.pt`` file: it draws the
few-shot train/val indices itself with ``make_few_shot_splits(labels, K, seed,
test_indices=cache["test_indices"])``.

Writes ``{cache_dir}/{model}_{dataset}.pt`` containing::

    {
      "model": str, "arch": str, "pretrained": str, "dataset": str,
      "class_names": [str], "templates": [str],
      "test_indices": LongTensor [N_test] (indices into the pool),
      "text": T [C, d_out] (prompt-ensembled, L2-normalized),
      "projector": {kind, layer, W0 [d_in, d_out], b0, logit_scale, logit_bias},
      "splits": {"pool": {"pre": [N, d_in], "post": [N, d_out], "labels": [N],
                          "residual": [N, d_out] (SigLIP only)}},
      "meta": {...},
    }

``post`` is recomputed in float32 from the cached ``pre`` (``project_pre``) so that
``post == [residual +] pre @ W0 [+ b0]`` holds exactly for the downstream methods; the max
deviation from the model's own (amp) output is stored in ``meta``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.datasets import DATASET_NAMES, DatasetPool, load_dataset  # noqa: E402
from src.data.prompts import get_class_names, get_templates  # noqa: E402
from src.models.vlm_wrapper import VLMWrapper  # noqa: E402
from src.utils.io import ensure_dir, load_yaml  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

POOL_SPLIT = "pool"


# ---------------------------------------------------------------- extraction
@torch.no_grad()
def extract_split(
    wrapper: VLMWrapper,
    dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Dict[str, torch.Tensor]:
    """Extract features for every sample of ``dataset`` (order preserved)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=wrapper.device.type == "cuda")
    chunks: Dict[str, List[torch.Tensor]] = {}
    labels: List[torch.Tensor] = []
    for images, y in loader:
        feats = wrapper.extract_visual_pre_post(images)
        for k, v in feats.items():
            chunks.setdefault(k, []).append(v)
        labels.append(torch.as_tensor(y).long())
    if wrapper.device.type == "cuda":
        torch.cuda.empty_cache()
    out = {k: torch.cat(v) for k, v in chunks.items()}
    out["labels"] = torch.cat(labels)
    return out


def build_cache(
    wrapper: VLMWrapper,
    split_datasets: Dict[str, Dataset],
    class_names: Sequence[str],
    templates: Sequence[str],
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    """Build the cache dict (see module docstring) without writing it."""
    projector = wrapper.get_projector_state()
    splits, native_diff = {}, {}
    for split, ds in split_datasets.items():
        feats = extract_split(wrapper, ds, batch_size=batch_size, num_workers=num_workers)
        post = VLMWrapper.project_pre(feats["pre"], projector["W0"], projector["b0"], feats.get("residual"))
        native_diff[split] = (post - feats["post"]).abs().max().item() if len(post) else 0.0
        feats["post"] = post
        splits[split] = feats
    text = wrapper.encode_text_prototypes(class_names, templates)
    return {
        "class_names": list(class_names),
        "templates": list(templates),
        "text": text,
        "projector": projector,
        "splits": splits,
        "meta": {
            "batch_size": batch_size,
            "amp_fp16": wrapper.use_amp,
            "post_vs_native_max_abs_diff": native_diff,
        },
    }


def build_pool_cache(
    wrapper: VLMWrapper,
    pool: DatasetPool,
    templates: Sequence[str],
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    """Cache for a whole :class:`DatasetPool`: one ``"pool"`` split plus ``test_indices``."""
    cache = build_cache(wrapper, {POOL_SPLIT: pool.dataset}, pool.class_names, templates,
                        batch_size=batch_size, num_workers=num_workers)
    cached_labels = cache["splits"][POOL_SPLIT]["labels"].tolist()
    if cached_labels != list(pool.labels):
        raise RuntimeError(f"{pool.name}: labels yielded by the loader differ from the pool metadata.")
    cache["test_indices"] = torch.as_tensor(pool.test_indices, dtype=torch.long)
    cache["meta"]["n_pool"] = len(pool)
    cache["meta"]["n_test"] = len(pool.test_indices)
    return cache


# ---------------------------------------------------------------- CLI
def _expand(value: str, choices: Sequence[str], what: str) -> List[str]:
    names = [v.strip() for v in value.split(",") if v.strip()]
    if names == ["all"]:
        return list(choices)
    unknown = [n for n in names if n not in choices]
    if unknown:
        raise SystemExit(f"Unknown {what} {unknown}; choose from {list(choices)} or 'all'.")
    return names


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="all",
                   help="clip_vit_b16 | siglip_vit_b16 | all (comma-separated list allowed)")
    p.add_argument("--dataset", default="all", help="eurosat | dtd | flowers102 | all (comma-separated)")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--data-root", default=None, help="defaults to paths.data_dir in the config")
    p.add_argument("--cache-dir", "--out-dir", dest="cache_dir", default=None,
                   help="defaults to paths.cache_dir in the config")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--download", action="store_true", help="download missing datasets")
    p.add_argument("--skip-existing", action="store_true", help="skip (model, dataset) caches that exist")
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true", help="disable fp16 autocast on CUDA")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _resolve(path: str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main(argv=None) -> List[Path]:
    args = parse_args(argv)
    set_seed(args.seed)
    cfg = load_yaml(args.config)
    models = _expand(args.model, list(cfg["models"]), "model")
    datasets = _expand(args.dataset, list(DATASET_NAMES), "dataset")
    out_dir = ensure_dir(_resolve(args.cache_dir or cfg["paths"]["cache_dir"]))
    data_root = str(_resolve(args.data_root or cfg["paths"]["data_dir"]))

    written: List[Path] = []
    for model_key in models:
        todo = [d for d in datasets
                if not (args.skip_existing and (out_dir / f"{model_key}_{d}.pt").exists())]
        for d in sorted(set(datasets) - set(todo), key=datasets.index):
            print(f"[extract] skip existing {out_dir / f'{model_key}_{d}.pt'}")
        if not todo:
            continue
        model_cfg = cfg["models"][model_key]
        wrapper = VLMWrapper.load(model_cfg["arch"], model_cfg["pretrained"], device=args.device,
                                  use_amp=not args.no_amp)
        print(f"[extract] {model_key} ({model_cfg['arch']}/{model_cfg['pretrained']}) "
              f"projector={wrapper.kind} device={wrapper.device} amp={wrapper.use_amp}")
        for dataset in todo:
            written.append(_extract_one(wrapper, model_key, model_cfg, dataset, data_root, out_dir, args))
        del wrapper
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return written


def _extract_one(wrapper: VLMWrapper, model_key: str, model_cfg: dict, dataset: str,
                 data_root: str, out_dir: Path, args) -> Path:
    pool = load_dataset(dataset, root=data_root, transform=wrapper.preprocess, download=args.download)
    if pool.class_names != get_class_names(dataset):
        raise ValueError(f"class_names of the {dataset} pool differ from src/data/prompts.py")
    templates = get_templates(dataset, ensemble=True)
    print(f"[extract] {model_key}/{dataset}: pool={len(pool)} test={len(pool.test_indices)} "
          f"classes={pool.num_classes} templates={len(templates)}")

    t0 = time.perf_counter()
    cache = build_pool_cache(wrapper, pool, templates, batch_size=args.batch_size,
                             num_workers=args.num_workers)
    cache.update(model=model_key, arch=model_cfg["arch"], pretrained=model_cfg["pretrained"],
                 dataset=dataset)
    cache["meta"]["extract_seconds"] = time.perf_counter() - t0

    out_path = out_dir / f"{model_key}_{dataset}.pt"
    tmp_path = out_path.with_suffix(".pt.tmp")
    torch.save(cache, tmp_path)
    tmp_path.replace(out_path)  # atomic: an interrupted run never leaves a half-written cache
    feats = cache["splits"][POOL_SPLIT]
    print(f"[extract] saved {out_path} pre={tuple(feats['pre'].shape)} post={tuple(feats['post'].shape)} "
          f"text={tuple(cache['text'].shape)} max|post-native|="
          f"{cache['meta']['post_vs_native_max_abs_diff'][POOL_SPLIT]:.2e} "
          f"({cache['meta']['extract_seconds']:.1f}s)")
    return out_path


if __name__ == "__main__":
    main()
