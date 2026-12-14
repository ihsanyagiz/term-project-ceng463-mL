import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

open_clip = pytest.importorskip("open_clip")

from src.models.vlm_wrapper import (  # noqa: E402
    DEFAULT_MODELS,
    KIND_LINEAR,
    KIND_MAP_MLP,
    VLMWrapper,
)

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-4
IMG = 32

TEXT_CFG = dict(context_length=16, vocab_size=100, width=32, heads=2, layers=1)


def _tiny_clip():
    torch.manual_seed(0)
    vision_cfg = dict(layers=2, width=32, head_width=16, patch_size=8, image_size=IMG)
    return open_clip.CLIP(embed_dim=16, vision_cfg=vision_cfg, text_cfg=TEXT_CFG)


def _tiny_siglip():
    # Same head layout as ViT-B-16-SigLIP (timm MAP pooling, no extra projection),
    # on a tiny timm ViT so the test runs offline in seconds.
    torch.manual_seed(0)
    vision_cfg = dict(
        timm_model_name="vit_tiny_patch16_224",
        timm_model_pretrained=False,
        timm_pool="map",
        timm_proj="none",
        image_size=IMG,
        timm_model_kwargs={"img_size": IMG},
    )
    return open_clip.CLIP(embed_dim=192, vision_cfg=vision_cfg, text_cfg=TEXT_CFG, init_logit_bias=-10)


def _fake_tokenizer(texts):
    # Deterministic per-string token ids; avoids downloading a real tokenizer.
    rows = []
    for t in texts:
        g = torch.Generator().manual_seed(sum(map(ord, t)))
        rows.append(torch.randint(1, 100, (TEXT_CFG["context_length"],), generator=g))
    return torch.stack(rows)


@pytest.fixture(params=["clip", "siglip"])
def wrapper(request):
    model = _tiny_clip() if request.param == "clip" else _tiny_siglip()
    return VLMWrapper(model, tokenizer=_fake_tokenizer, device="cpu")


def _images(n=4, seed=1):
    return torch.randn(n, 3, IMG, IMG, generator=torch.Generator().manual_seed(seed))


def test_projector_kind_detected():
    assert VLMWrapper(_tiny_clip()).kind == KIND_LINEAR
    assert VLMWrapper(_tiny_siglip()).kind == KIND_MAP_MLP


def test_pre_post_shapes(wrapper):
    feats = wrapper.extract_visual_pre_post(_images())
    W0 = wrapper.get_projector_state()["W0"]
    assert feats["pre"].shape == (4, W0.shape[0])
    assert feats["post"].shape == (4, W0.shape[1])
    assert feats["pre"].dtype == torch.float32
    if wrapper.kind == KIND_MAP_MLP:
        assert feats["residual"].shape == feats["post"].shape
    else:
        assert "residual" not in feats


def test_post_equals_pre_projected(wrapper):
    images = _images()
    feats = wrapper.extract_visual_pre_post(images)
    state = wrapper.get_projector_state()
    z = VLMWrapper.project_pre(feats["pre"], state["W0"], state["b0"], feats.get("residual"))
    assert (z - feats["post"]).abs().max().item() < TOL
    # ``post`` must be the model's own un-normalized image embedding.
    native = wrapper.model.encode_image(images)
    assert (native - feats["post"]).abs().max().item() < TOL


def test_clip_projection_is_pure_matmul():
    w = VLMWrapper(_tiny_clip())
    feats = w.extract_visual_pre_post(_images())
    state = w.get_projector_state()
    assert state["b0"] is None and state["logit_bias"] is None
    assert state["layer"] == "visual.proj"
    assert (feats["pre"] @ state["W0"] - feats["post"]).abs().max().item() < TOL


def test_siglip_projector_is_map_fc2():
    model = _tiny_siglip()
    w = VLMWrapper(model)
    state = w.get_projector_state()
    fc2 = model.visual.trunk.attn_pool.mlp.fc2
    assert state["layer"] == "visual.trunk.attn_pool.mlp.fc2"
    assert torch.equal(state["W0"], fc2.weight.detach().t())
    assert torch.equal(state["b0"], fc2.bias.detach())
    assert state["logit_bias"] is not None


def test_projector_state_is_detached_copy(wrapper):
    state = wrapper.get_projector_state()
    state["W0"].add_(1.0)
    again = wrapper.get_projector_state()["W0"]
    assert not torch.equal(state["W0"], again)


def test_text_prototypes(wrapper):
    classes = ["cat", "dog", "forest"]
    templates = ["a photo of a {}.", "a picture of the {}."]
    T = wrapper.encode_text_prototypes(classes, templates)
    d_out = wrapper.get_projector_state()["W0"].shape[1]
    assert T.shape == (3, d_out)
    assert torch.allclose(T.norm(dim=-1), torch.ones(3), atol=1e-5)
    # Matches a manual ensemble for one class.
    with torch.no_grad():
        e = wrapper.model.encode_text(_fake_tokenizer([t.format("dog") for t in templates]))
    manual = F.normalize(F.normalize(e, dim=-1).mean(0), dim=-1)
    assert torch.allclose(T[1], manual, atol=1e-5)


def _load_script():
    path = ROOT / "scripts" / "extract_features.py"
    spec = importlib.util.spec_from_file_location("extract_features", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_cache_and_save(wrapper, tmp_path):
    mod = _load_script()
    ds = {
        "train": TensorDataset(_images(5, 2), torch.tensor([0, 1, 0, 1, 1])),
        "test": TensorDataset(_images(3, 3), torch.tensor([1, 0, 1])),
    }
    cache = mod.build_cache(wrapper, ds, ["a", "b"], ["{}"], batch_size=2)
    tr = cache["splits"]["train"]
    assert tr["pre"].shape[0] == 5 and tr["labels"].tolist() == [0, 1, 0, 1, 1]
    assert cache["text"].shape[0] == 2
    p = cache["projector"]
    z = VLMWrapper.project_pre(tr["pre"], p["W0"], p["b0"], tr.get("residual"))
    assert torch.equal(z, tr["post"])
    assert max(cache["meta"]["post_vs_native_max_abs_diff"].values()) < TOL

    out = tmp_path / "m_d.pt"
    torch.save(cache, out)
    loaded = torch.load(out, weights_only=False)
    assert torch.equal(loaded["splits"]["test"]["pre"], cache["splits"]["test"]["pre"])


@pytest.mark.skipif(os.environ.get("RUN_VLM_INTEGRATION") != "1",
                    reason="set RUN_VLM_INTEGRATION=1 to test real (downloaded) checkpoints")
@pytest.mark.parametrize("key", list(DEFAULT_MODELS))
def test_real_checkpoint_pre_post_consistency(key):
    arch, pretrained = DEFAULT_MODELS[key]
    w = VLMWrapper.load(arch, pretrained, use_amp=False)
    size = w.model.visual.image_size if key == "clip_vit_b16" else 224
    size = size[0] if isinstance(size, (tuple, list)) else size
    images = torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(0))
    feats = w.extract_visual_pre_post(images)
    state = w.get_projector_state()
    z = VLMWrapper.project_pre(feats["pre"], state["W0"], state["b0"], feats.get("residual"))
    assert (z - feats["post"]).abs().max().item() < TOL
    expected_kind = KIND_LINEAR if key == "clip_vit_b16" else KIND_MAP_MLP
    assert w.kind == expected_kind
