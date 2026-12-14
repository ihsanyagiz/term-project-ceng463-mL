"""CLIP / SigLIP wrapper exposing pre- and post-projection visual features.

The few-shot methods (in particular ProLIP) train only the *last linear map* of the
image tower on cached features, so we need, for every image, the input ``h`` of that
linear map and its output ``z``. The two supported towers differ:

CLIP ViT-B/16 (``open_clip.transformer.VisionTransformer``, ``pool_type='tok'``)::

    tokens -> ln_post -> CLS token  = h  (d_in = 768)
    z = h @ visual.proj                  (visual.proj: nn.Parameter [768, 512], no bias)

    The projection is a pure linear map, so ``z = h @ W_0`` exactly.

SigLIP ViT-B/16 (``open_clip.timm_model.TimmModel`` wrapping timm
``vit_base_patch16_siglip_224`` with ``timm_pool='map'``, ``timm_proj='none'``)::

    tokens -> trunk.norm (LayerNorm) -> trunk.attn_pool (AttentionPoolLatent, "MAP" head):
        a = attn_pool.proj(MHA(latent query, tokens))         # Linear 768->768, bias
        r = a                                                  # residual stream
        h = GELU(attn_pool.mlp.fc1(attn_pool.norm(r)))         # d_in = 3072
        z = r + attn_pool.mlp.fc2(h)                           # fc2: Linear 3072->768, bias
    trunk.fc_norm, trunk.head and the open_clip adapter head are all Identity, so the
    image embedding is z (d_out = 768).

    SigLIP has *no* dedicated projection matrix: the MAP head ends in a residual MLP.
    The only linear layer whose output is the image embedding (up to an additive term
    that does not depend on its weights) is ``attn_pool.mlp.fc2``. We therefore treat
    ``W_0 = fc2.weight.T`` (shape [3072, 768]) and ``b_0 = fc2.bias`` as the projector and
    also cache the residual ``r``, so that ``z = r + h @ W_0 + b_0`` holds exactly and a
    ProLIP-style update of (W, b) can be trained on cached (h, r) alone.

In both cases ``project_pre(h, residual)`` reproduces ``z`` from cached features.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

KIND_LINEAR = "linear_proj"  # CLIP: z = h @ W0
KIND_MAP_MLP = "map_mlp_fc2"  # SigLIP: z = r + h @ W0 + b0

DEFAULT_MODELS = {
    "clip_vit_b16": ("ViT-B-16", "openai"),
    "siglip_vit_b16": ("ViT-B-16-SigLIP", "webli"),
}


def detect_projector_kind(model: nn.Module) -> str:
    """Return which projector layout ``model.visual`` uses (see module docstring)."""
    visual = model.visual
    trunk = getattr(visual, "trunk", None)
    if trunk is not None:
        attn_pool = getattr(trunk, "attn_pool", None)
        head_is_identity = isinstance(trunk.head, nn.Identity) and len(visual.head) == 0
        if attn_pool is not None and getattr(attn_pool, "mlp", None) is not None and head_is_identity:
            assert isinstance(trunk.fc_norm, nn.Identity), "unexpected fc_norm after MAP head"
            return KIND_MAP_MLP
        raise NotImplementedError("Unsupported timm visual tower layout for pre/post extraction.")
    if getattr(visual, "proj", None) is not None and getattr(visual, "attn_pool", None) is None:
        if getattr(visual, "pool_type", "tok") != "tok" or getattr(visual, "final_ln_after_pool", False):
            raise NotImplementedError("Only CLS-token pooling with ln_post before pooling is supported.")
        return KIND_LINEAR
    raise NotImplementedError("Unsupported visual tower layout for pre/post extraction.")


class _LazyTokenizer:
    """Builds ``open_clip.get_tokenizer(arch)`` on first call."""

    def __init__(self, arch: str):
        self.arch = arch
        self._tok = None

    def __call__(self, texts):
        if self._tok is None:
            import open_clip

            self._tok = open_clip.get_tokenizer(self.arch)
        return self._tok(texts)


class VLMWrapper:
    """Thin wrapper around an ``open_clip`` CLIP/SigLIP model.

    Use ``VLMWrapper.load(arch, pretrained)`` for real checkpoints or pass an already
    built model/tokenizer (e.g. tiny random models in tests).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Optional[Callable] = None,
        preprocess: Optional[Callable] = None,
        device: str | torch.device = "cpu",
        use_amp: bool = False,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        self.use_amp = use_amp and self.device.type == "cuda"
        self.kind = detect_projector_kind(self.model)

    @classmethod
    def load(
        cls,
        arch: str,
        pretrained: str,
        device: Optional[str] = None,
        use_amp: bool = True,
    ) -> "VLMWrapper":
        import open_clip

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # OpenAI CLIP weights were trained with QuickGELU; the plain `ViT-B-16` config uses
        # nn.GELU, which silently changes the features unless forced here.
        kwargs = {"force_quick_gelu": True} if pretrained == "openai" else {}
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained, **kwargs)
        # Tokenizer is built lazily: SigLIP's HF tokenizer needs `transformers`, which
        # visual-only extraction should not depend on.
        tokenizer = _LazyTokenizer(arch)
        return cls(model, tokenizer, preprocess, device=device, use_amp=use_amp)

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ visual
    def _hook_targets(self) -> Dict[str, nn.Module]:
        if self.kind == KIND_LINEAR:
            return {"ln_post": self.model.visual.ln_post}
        attn_pool = self.model.visual.trunk.attn_pool
        return {"fc2": attn_pool.mlp.fc2, "norm": attn_pool.norm}

    @torch.no_grad()
    def extract_visual_pre_post(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run the image tower once and return un-normalized features.

        Returns a dict with ``pre`` (h, [B, d_in]) and ``post`` (z, [B, d_out]) and, for
        SigLIP, ``residual`` (r, [B, d_out]). All tensors are float32 on CPU.
        """
        captured: Dict[str, torch.Tensor] = {}

        def make_hook(name):
            def hook(module, inputs, output):
                if name == "ln_post":
                    captured["pre"] = output[:, 0]  # CLS token after ln_post
                elif name == "fc2":
                    captured["pre"] = inputs[0]
                elif name == "norm":
                    captured["residual"] = inputs[0]

            return hook

        handles = [m.register_forward_hook(make_hook(n)) for n, m in self._hook_targets().items()]
        try:
            with self._autocast():
                post = self.model.encode_image(images.to(self.device), normalize=False)
        finally:
            for h in handles:
                h.remove()

        out = {"pre": captured["pre"], "post": post}
        if self.kind == KIND_MAP_MLP:
            out["residual"] = captured["residual"]
        # MAP pooling keeps a latent-length axis of size 1 inside the head.
        return {k: v.reshape(v.shape[0], -1).float().cpu() for k, v in out.items()}

    def get_projector_state(self) -> Dict[str, Optional[torch.Tensor] | str]:
        """Initial projector (W_0 in ``h @ W_0`` orientation) plus logit scale/bias.

        Keys: ``kind``, ``W0`` [d_in, d_out], ``b0`` (None for CLIP), ``logit_scale``
        (raw, before exp), ``logit_bias`` (None for CLIP), ``layer`` (module path).
        """
        if self.kind == KIND_LINEAR:
            W0 = self.model.visual.proj.detach()
            b0 = None
            layer = "visual.proj"
        else:
            fc2 = self.model.visual.trunk.attn_pool.mlp.fc2
            W0 = fc2.weight.detach().t()
            b0 = fc2.bias.detach().float().cpu().clone() if fc2.bias is not None else None
            layer = "visual.trunk.attn_pool.mlp.fc2"
        logit_bias = getattr(self.model, "logit_bias", None)
        return {
            "kind": self.kind,
            "layer": layer,
            "W0": W0.float().cpu().clone(),
            "b0": b0,
            "logit_scale": self.model.logit_scale.detach().float().cpu().clone(),
            "logit_bias": logit_bias.detach().float().cpu().clone() if logit_bias is not None else None,
        }

    @staticmethod
    def project_pre(
        pre: torch.Tensor,
        W0: torch.Tensor,
        b0: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Recompute post-projection features ``z = [r +] h @ W0 [+ b0]`` in float32."""
        z = pre.float() @ W0.float()
        if b0 is not None:
            z = z + b0.float()
        if residual is not None:
            z = z + residual.float()
        return z

    # -------------------------------------------------------------------- text
    @torch.no_grad()
    def encode_text_prototypes(
        self,
        class_names: Sequence[str],
        templates: Sequence[str],
        batch_size: int = 256,
    ) -> torch.Tensor:
        """Prompt-ensembled, L2-normalized class prototypes ``T`` of shape [C, d_out].

        Each prompt embedding is L2-normalized, averaged over templates, then
        re-normalized (Radford et al., 2021).
        """
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required to encode text prototypes.")
        prompts: List[str] = [t.format(c) for c in class_names for t in templates]
        embs = []
        for i in range(0, len(prompts), batch_size):
            tokens = self.tokenizer(prompts[i : i + batch_size]).to(self.device)
            with self._autocast():
                e = self.model.encode_text(tokens, normalize=False)
            embs.append(F.normalize(e.float(), dim=-1))
        embs = torch.cat(embs).reshape(len(class_names), len(templates), -1)
        return F.normalize(embs.mean(dim=1), dim=-1).cpu()
