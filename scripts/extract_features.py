"""Extract and cache pre/post-projection image features and text prototypes.

Usage (from the repo root)::

    python scripts/extract_features.py --model clip_vit_b16 --dataset eurosat
    python scripts/extract_features.py --model siglip_vit_b16 --dataset dtd --batch-size 32

Writes ``cache/features/{model}_{dataset}.pt`` containing::

    {
      "model": str, "arch": str, "pretrained": str, "dataset": str,
      "class_names": [str], "templates": [str],
      "text": T [C, d_out] (prompt-ensembled, L2-normalized),
      "projector": {kind, layer, W0 [d_in, d_out], b0, logit_scale, logit_bias},
      "splits": {split: {"pre": [N, d_in], "post": [N, d_out], "labels": [N],
                         "residual": [N, d_out] (SigLIP only)}},
      "meta": {...},
    }

``post`` is recomputed in float32 from the cached ``pre`` (``project_pre``) so that
``post == [residual +] pre @ W0 [+ b0]`` holds exactly for the downstream methods; the max
deviation from the model's own (amp) output is stored in ``meta``.

Dataset loading is delegated to G01 (``src/data``) through ``load_g01_dataset`` /
``load_g01_templates`` — the only two functions to adapt if the G01 API differs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.vlm_wrapper import VLMWrapper  # noqa: E402
from src.utils.io import ensure_dir, load_yaml  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


# ---------------------------------------------------------------- G01 hooks
def load_g01_dataset(name: str, split: str, root: str, transform) -> Tuple[Dataset, List[str]]:
    """Return ``(dataset, class_names)`` for ``split``; dataset yields ``(image, label)``."""
    try:
        from src.data import datasets as g01_datasets
    except ImportError as e:  # pragma: no cover - depends on G01 merge
        raise RuntimeError("src/data/datasets.py (G01) is not available yet.") from e
    return g01_datasets.load_dataset(name, split=split, root=root, transform=transform)


def load_g01_templates(name: str) -> List[str]:
    """Return the prompt-ensemble templates (``"... {} ..."``) for dataset ``name``."""
    try:
        from src.data import prompts as g01_prompts
    except ImportError as e:  # pragma: no cover - depends on G01 merge
        raise RuntimeError("src/data/prompts.py (G01) is not available yet.") from e
    return g01_prompts.get_templates(name)


# ---------------------------------------------------------------- extraction
@torch.no_grad()
def extract_split(
    wrapper: VLMWrapper,
    dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 0,
) -> Dict[str, torch.Tensor]:
    """Extract features for every sample of ``dataset`` (order preserved)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="key under `models:` in the config (e.g. clip_vit_b16)")
    p.add_argument("--dataset", required=True, help="eurosat | dtd | flowers102")
    p.add_argument("--splits", default="train,val,test", help="comma-separated splits to extract")
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true", help="disable fp16 autocast on CUDA")
    p.add_argument("--out-dir", default=None, help="defaults to paths.cache_dir in the config")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> Path:
    args = parse_args(argv)
    set_seed(args.seed)
    cfg = load_yaml(args.config)
    model_cfg = cfg["models"][args.model]
    out_dir = ensure_dir(ROOT / (args.out_dir or cfg["paths"]["cache_dir"]))
    data_root = str(ROOT / cfg["paths"]["data_dir"])

    wrapper = VLMWrapper.load(
        model_cfg["arch"], model_cfg["pretrained"], device=args.device, use_amp=not args.no_amp
    )
    print(f"[extract] {args.model} ({model_cfg['arch']}/{model_cfg['pretrained']}) "
          f"projector={wrapper.kind} device={wrapper.device} amp={wrapper.use_amp}")

    split_datasets, class_names = {}, None
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        ds, names = load_g01_dataset(args.dataset, split, data_root, wrapper.preprocess)
        if class_names is not None and list(names) != list(class_names):
            raise ValueError(f"class_names differ across splits for {args.dataset}")
        class_names = names
        split_datasets[split] = ds
    templates = load_g01_templates(args.dataset)

    t0 = time.perf_counter()
    cache = build_cache(wrapper, split_datasets, class_names, templates,
                        batch_size=args.batch_size, num_workers=args.num_workers)
    cache.update(model=args.model, arch=model_cfg["arch"], pretrained=model_cfg["pretrained"],
                 dataset=args.dataset)
    cache["meta"]["extract_seconds"] = time.perf_counter() - t0

    out_path = out_dir / f"{args.model}_{args.dataset}.pt"
    torch.save(cache, out_path)
    sizes = {s: tuple(v["pre"].shape) for s, v in cache["splits"].items()}
    print(f"[extract] saved {out_path} splits={sizes} text={tuple(cache['text'].shape)} "
          f"({cache['meta']['extract_seconds']:.1f}s)")
    return out_path


if __name__ == "__main__":
    main()
