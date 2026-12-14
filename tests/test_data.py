"""Offline unit tests for src/data (synthetic labels, no downloads)."""

from collections import Counter

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.data.datasets import DATASET_NAMES, build_pool, load_dataset
from src.data.prompts import (
    CLASSNAMES,
    TEMPLATES,
    build_prompts,
    format_prompts,
    get_class_names,
    get_templates,
)
from src.data.splits import (
    FewShotSplit,
    assert_disjoint,
    load_splits,
    make_few_shot_splits,
    save_splits,
    split_path,
    stratified_holdout,
)

N_CLASSES = 10
PER_CLASS = 40


def synthetic_labels(n_classes=N_CLASSES, per_class=PER_CLASS, seed=0):
    rng = np.random.default_rng(seed)
    return rng.permutation(np.repeat(np.arange(n_classes), per_class)).tolist()


# --------------------------------------------------------------------- splits
@pytest.mark.parametrize("shots", [1, 4, 16])
@pytest.mark.parametrize("seed", [42, 123, 456])
def test_splits_are_disjoint_and_cover(shots, seed):
    labels = synthetic_labels()
    s = make_few_shot_splits(labels, shots, seed)
    tr, va, te = set(s.train), set(s.val), set(s.test)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(range(len(labels)))


@pytest.mark.parametrize("shots", [1, 4, 16])
def test_exactly_k_per_class(shots):
    labels = synthetic_labels()
    s = make_few_shot_splits(labels, shots, seed=42, val_per_class=4)
    train_counts = Counter(labels[i] for i in s.train)
    val_counts = Counter(labels[i] for i in s.val)
    assert train_counts == {c: shots for c in range(N_CLASSES)}
    assert val_counts == {c: 4 for c in range(N_CLASSES)}


def test_default_val_per_class_is_min_k_4():
    labels = synthetic_labels()
    assert make_few_shot_splits(labels, 1, 42).val_per_class == 1
    assert make_few_shot_splits(labels, 16, 42).val_per_class == 4


def test_same_seed_same_split_and_different_seed_differs():
    labels = synthetic_labels()
    a = make_few_shot_splits(labels, 4, seed=42)
    b = make_few_shot_splits(labels, 4, seed=42)
    c = make_few_shot_splits(labels, 4, seed=123)
    assert a.to_dict() == b.to_dict()
    assert a.train != c.train
    assert a.val != c.val


def test_train_sets_are_nested_across_shots():
    labels = synthetic_labels()
    t1, t4, t16 = (set(make_few_shot_splits(labels, k, 42).train) for k in (1, 4, 16))
    assert t1 <= t4 <= t16


def test_fixed_test_indices_respected_and_never_sampled():
    labels = synthetic_labels()
    pool, test = stratified_holdout(labels, 0.3, seed=0)
    for seed in (42, 123, 456):
        s = make_few_shot_splits(labels, 16, seed, test_indices=test)
        assert s.test == test
        assert not (set(s.train) | set(s.val)) & set(test)


def test_stratified_holdout_is_fixed_and_stratified():
    labels = synthetic_labels()
    p1, t1 = stratified_holdout(labels, 0.3, seed=0)
    p2, t2 = stratified_holdout(labels, 0.3, seed=0)
    assert (p1, t1) == (p2, t2)
    assert not set(p1) & set(t1) and len(p1) + len(t1) == len(labels)
    assert Counter(labels[i] for i in t1) == {c: 12 for c in range(N_CLASSES)}


def test_too_few_samples_raises():
    labels = synthetic_labels(per_class=5)
    with pytest.raises(ValueError):
        make_few_shot_splits(labels, 16, 42)


def test_assert_disjoint_detects_leakage():
    leaky = FewShotSplit(train=[0, 1], val=[1, 2], test=[3], shots=1, seed=0, val_per_class=1)
    with pytest.raises(ValueError):
        assert_disjoint(leaky)


def test_json_roundtrip(tmp_path):
    labels = synthetic_labels()
    s = make_few_shot_splits(labels, 4, 42)
    path = save_splits(s, split_path(tmp_path, "eurosat", 4, 42), dataset="eurosat")
    assert path.name == "shots4_seed42.json"
    loaded = load_splits(path)
    assert loaded == s
    assert loaded.meta["dataset"] == "eurosat"


# ------------------------------------------------------------------- datasets
def _tensor_part(labels):
    x = torch.zeros(len(labels), 3, 2, 2)
    return TensorDataset(x, torch.tensor(labels)), labels


def test_build_pool_with_official_test_part():
    tr, va, te = [0, 1, 2, 0], [1, 2], [0, 1, 2]
    pool = build_pool("toy", [_tensor_part(tr), _tensor_part(va), _tensor_part(te)], 2, ["a", "b", "c"])
    assert len(pool) == 9 and pool.labels == tr + va + te
    assert pool.test_indices == [6, 7, 8]
    _, y = pool[7]
    assert int(y) == 1
    s = make_few_shot_splits(pool.labels, 1, 42, val_per_class=0, test_indices=pool.test_indices)
    assert not set(s.train) & set(pool.test_indices)


def test_build_pool_without_test_part_uses_fixed_holdout():
    labels = synthetic_labels(n_classes=3, per_class=10)
    a = build_pool("toy", [_tensor_part(labels)], None, ["a", "b", "c"])
    b = build_pool("toy", [_tensor_part(labels)], None, ["a", "b", "c"])
    assert a.test_indices == b.test_indices and len(a.test_indices) == 9


def test_build_pool_rejects_missing_class_names():
    with pytest.raises(ValueError):
        build_pool("toy", [_tensor_part([0, 1, 2])], 0, ["a", "b"])


def test_unknown_dataset_raises(tmp_path):
    with pytest.raises(KeyError):
        load_dataset("imagenet", root=tmp_path)


# -------------------------------------------------------------------- prompts
def test_class_name_counts():
    assert DATASET_NAMES == ("eurosat", "dtd", "flowers102")
    assert [len(get_class_names(n)) for n in DATASET_NAMES] == [10, 47, 102]
    for names in CLASSNAMES.values():
        assert len(set(names)) == len(names)


def test_templates_have_single_placeholder():
    for tpls in TEMPLATES.values():
        assert tpls and all(t.count("{}") == 1 for t in tpls)


def test_prompt_formatting():
    assert format_prompts("forest", ["a centered satellite photo of {}."]) == [
        "a centered satellite photo of forest."
    ]
    assert get_templates("DTD", ensemble=False) == ["a photo of a {} texture."]
    prompts = build_prompts("flowers102")
    assert len(prompts) == 102
    assert prompts[0] == ["a photo of a pink primrose, a type of flower."]
    eurosat = build_prompts("eurosat", ensemble=True)
    assert len(eurosat) == 10 and all(len(p) == 3 for p in eurosat)
    assert all("{}" not in p for cls in eurosat for p in cls)


def test_unknown_prompt_dataset_raises():
    with pytest.raises(KeyError):
        get_templates("cifar10")
