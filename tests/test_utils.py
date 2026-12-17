import csv
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.utils.io import ensure_dir, load_json, load_yaml, save_csv, save_json
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[1]


def _draw():
    return (
        random.random(),
        np.random.rand(3).tolist(),
        torch.rand(3).tolist(),
    )


def test_set_seed_is_deterministic():
    set_seed(42)
    first = _draw()
    set_seed(42)
    second = _draw()
    assert first == second


def test_different_seeds_differ():
    set_seed(42)
    a = _draw()
    set_seed(123)
    b = _draw()
    assert a != b


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_set_seed_cuda_deterministic():
    set_seed(456)
    x = torch.rand(4, device="cuda").cpu()
    set_seed(456)
    y = torch.rand(4, device="cuda").cpu()
    assert torch.equal(x, y)


def test_default_config_loads():
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    assert cfg["datasets"] == ["eurosat", "dtd", "flowers102"]
    assert cfg["shots"] == [1, 4, 16]
    assert cfg["seeds"] == [42, 123, 456, 789, 1024]  # frozen 5-seed protocol (PROTOCOL.md)
    archs = {m["arch"] for m in cfg["models"].values()}
    assert archs == {"ViT-B-16", "ViT-B-16-SigLIP"}


def test_json_roundtrip(tmp_path):
    obj = {"acc": 0.5, "method": "zero_shot", "shots": [1, 4]}
    path = save_json(obj, tmp_path / "nested" / "out.json")
    assert load_json(path) == obj


def test_save_csv(tmp_path):
    rows = [{"a": 1, "b": 2}, {"a": 3, "c": 4}]
    path = save_csv(rows, tmp_path / "out.csv")
    with open(path, newline="", encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert list(read[0].keys()) == ["a", "b", "c"]
    assert read[1] == {"a": "3", "b": "", "c": "4"}


def test_ensure_dir(tmp_path):
    d = ensure_dir(tmp_path / "x" / "y")
    assert d.is_dir()
