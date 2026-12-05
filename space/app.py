"""
Gradio Space for herbarium specimen identification.

Hosts a picker over one or more trained classifiers (currently the
Africa Angiosperms family-level model). Each entry in MODELS resolves
to a Hugging Face Hub repo containing:

    model.ckpt        — Lightning checkpoint (state_dict + hyper_parameters)
    nameslist.json    — list of class names at the model's label rank
    config.json       — { "model_name", "image_sz", "label_level" }

Geo-aware checkpoints (use_location=True at training time) are detected
automatically — the Space then exposes optional latitude / longitude
inputs and reconstructs the backbone + geo_mlp + head architecture
that the training script used.
"""

from __future__ import annotations

import base64
import html as _html
import io
import json
import math
import os
import re
import struct
import time
import urllib.request
from collections import OrderedDict
from typing import Any

import gradio as gr
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from torchvision import transforms

try:
    import onnxruntime as ort
except Exception:
    ort = None

# ZeroGPU support is optional. The `spaces` lib only has a working runtime
# on Spaces with ZeroGPU hardware (HF Pro). On a free CPU Space, importing
# the decorator works but calling it raises "No API found". Fall back to
# a no-op decorator so the same code runs on either tier.
try:
    import spaces  # noqa: F401
    _ZEROGPU = True
except Exception:
    _ZEROGPU = False

def _gpu_decorator(*dargs, **dkwargs):
    if _ZEROGPU:
        try:
            return spaces.GPU(*dargs, **dkwargs)
        except Exception:
            pass
    def _identity(fn):
        return fn
    return _identity


# --- Model registry --------------------------------------------------------
# Models are discovered on the Hub instead of being hardcoded: every repo
# published by push_model.py carries the `herbarium-pipeline` tag and a
# config.json, so a freshly-published family appears here automatically
# (use the Refresh button — no Space redeploy needed).
HF_AUTHOR = os.environ.get("HF_AUTHOR", "ggosline")
PIPELINE_TAG = "herbarium-pipeline"

# Used only if discovery returns nothing (offline / Hub hiccup) so the
# Space never launches empty.
FALLBACK_MODELS: dict[str, dict[str, str]] = {
    "Africa — Angiosperms (Magnoliopsida + Liliopsida), family rank": {
        "repo": "ggosline/herbarium-africa-angiosperms-family",
        "description": (
            "Family-level classifier (val_Accuracy ≈ 0.92) trained on GBIF-"
            "sourced herbarium sheets of African angiosperms — both "
            "Magnoliopsida (dicots) and Liliopsida (monocots)."
        ),
    },
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
TOPK = 5

# Bounded LRU of fully-built models. Family models are ~0.4–1.2 GB each, so
# we keep only the few most-recently-used in memory and evict the rest.
_MODEL_CACHE_MAX = int(os.environ.get("MODEL_CACHE_MAX", "3"))
_loaded: "OrderedDict[str, Any]" = OrderedDict()  # repo -> {model, nameslist, config, geo_dim}


def _describe(cfg: dict[str, Any]) -> str:
    bits = []
    if cfg.get("label_level"):
        bits.append(f"{cfg['label_level']}-rank")
    if cfg.get("num_classes"):
        bits.append(f"{cfg['num_classes']} classes")
    if cfg.get("val_accuracy") is not None:
        bits.append(f"val_acc≈{cfg['val_accuracy']:.3f}")
    elif cfg.get("valid_loss") is not None:
        bits.append(f"valid_loss≈{cfg['valid_loss']:.3f}")
    suffix = f" ({', '.join(bits)})" if bits else ""
    return f"Backbone `{cfg.get('model_name', '?')}`{suffix}."


# Fast ONNX INT4-W4 + Per-Family RMD multi-rank packs (identical to the offline Android app!)
ONNX_PACK_MODELS: dict[str, dict[str, Any]] = {
    "Africa — MegaFlora 3-Divisions (7,086 spp · 831 gen · 72 fam · RMD Novelty)": {
        "backend": "onnx_pack",
        "repo": "ggosline/herbarium-field-id-packs",
        "subdir": "megaflora_v1",
        "description": (
            "Lossless 4-bit DINOv3 ViT-L (640 px) + Per-Family Calibrated RMD Novelty covering "
            "Tropical African Ericales, Gentianales, Sapindales, Orchidaceae, and Ferns & Gymnosperms "
            "(7,086 species, 831 genera, 72 families; 1.7% false-alarm rate across 58,805 held-out sheets)."
        ),
    },
}


def discover_models() -> dict[str, dict[str, Any]]:
    """Scan the Hub for this project's published models and prepend verified ONNX RMD packs."""
    discovered: dict[str, dict[str, Any]] = {}
    try:
        repos = list(HfApi().list_models(author=HF_AUTHOR, filter=PIPELINE_TAG))
    except Exception as e:  # network / auth issues shouldn't crash the Space
        print(f"[discover] list_models failed: {e}")
        repos = []
    for r in repos:
        try:
            with open(hf_hub_download(repo_id=r.id, filename="config.json")) as f:
                cfg = json.load(f)
        except Exception as e:
            print(f"[discover] skipping {r.id}: no usable config.json ({e})")
            continue
        name = cfg.get("display_name") or r.id.split("/")[-1]
        discovered[name] = {"backend": "pytorch", "repo": r.id, "description": _describe(cfg), **cfg}

    out: dict[str, dict[str, Any]] = {}
    if ort is not None:
        out.update(ONNX_PACK_MODELS)
    if discovered:
        out.update(dict(sorted(discovered.items())))
    elif not out:
        print("[discover] no models found on the Hub — using fallback registry")
        out.update(FALLBACK_MODELS)
    print(f"[discover] found {len(out)} model(s): {', '.join(out)}")
    return out


MODELS: dict[str, dict[str, Any]] = discover_models()
DEFAULT_MODEL = next(iter(MODELS))


# ---------------------------------------------------------------------------
# Architecture matching train_herbarium.py / identify_herbarium.py
# ---------------------------------------------------------------------------

class _HerbModel(nn.Module):
    """Backbone (+ optional geo MLP) feeding one or two heads.

    Mirrors TimmModelHierarchical in train_herbarium.py: both heads read the
    same fused representation, so predicting genus as well as species costs one
    extra 1024×N matmul — the backbone pass is shared. That is why the Space
    returns both instead of making the user pick a rank up front.
    """

    def __init__(self, backbone: nn.Module, head: nn.Module,
                 geo_mlp: nn.Module | None = None,
                 genus_head: nn.Module | None = None):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.geo_mlp = geo_mlp
        self.genus_head = genus_head

    def forward(self, x: torch.Tensor, geo: torch.Tensor | None = None):
        z = self.backbone(x)
        if self.geo_mlp is not None:
            if geo is None:
                geo = torch.zeros(z.shape[0], 4, device=z.device)
            z = torch.cat([z, self.geo_mlp(geo)], dim=1)
        genus_logits = self.genus_head(z) if self.genus_head is not None else None
        return self.head(z), genus_logits


def _encode_coords(lat: float | None, lon: float | None) -> torch.Tensor:
    """4-feature encoding matching train_herbarium._encode_coords:
    (cos(lat)cos(lon), cos(lat)sin(lon), sin(lat), has_location)."""
    if lat is None or lon is None or not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        return torch.zeros(1, 4, dtype=torch.float32)
    lr, ln = np.radians(lat), np.radians(lon)
    return torch.tensor(
        [[np.cos(lr) * np.cos(ln), np.cos(lr) * np.sin(ln), np.sin(lr), 1.0]],
        dtype=torch.float32,
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _strip_lightning_prefix(sd: dict) -> dict:
    """Remove Lightning + torch.compile prefixes, matching identify_herbarium.py.

    TimmModel (non-geo) stores timm as self.model, so checkpoint keys are
    model.model.* — the double prefix must be stripped before the single one.
    TimmModelHierarchical uses self.backbone, giving model.backbone.* keys.
    on_save_checkpoint normalises _orig_mod away but we keep the fallback.
    """
    out: dict = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k
        for p in ("model._orig_mod.model.", "model._orig_mod.",
                  "model.model.",            "model."):
            if nk.startswith(p):
                nk = nk[len(p):]
                break
        out[nk] = v
    return out


def _optional_download(repo: str, filename: str) -> str | None:
    try:
        return hf_hub_download(repo_id=repo, filename=filename)
    except Exception:
        return None


def _linear_from(state: dict, prefix: str) -> nn.Linear | None:
    """Rebuild an nn.Linear from state_dict keys under `prefix`.

    The shape is read off the saved weight rather than assumed, which is what
    makes this safe: a hierarchical head's input width depends on whether geo
    features were fused, and its attribute name in timm varies by architecture
    (`head` on ViT, `fc` on ResNet, `classifier` on EfficientNet). Reconstructing
    from the weight sidesteps both problems.
    """
    sd = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if "weight" not in sd:
        return None
    out_dim, in_dim = sd["weight"].shape
    lin = nn.Linear(in_dim, out_dim, bias="bias" in sd)
    lin.load_state_dict(sd)
    return lin


def _build_genus_head(state: dict, genus_names: list[str]) -> nn.Module | None:
    head = _linear_from(state, "head_genus.")
    if head is None:
        return None
    if genus_names and head.out_features != len(genus_names):
        print(f"[load] genus head has {head.out_features} outputs but "
              f"genus_nameslist has {len(genus_names)} names — skipping genus head")
        return None
    return head


def _load_from_hub(repo: str) -> dict[str, Any]:
    if repo in _loaded:
        _loaded.move_to_end(repo)  # mark most-recently-used
        return _loaded[repo]
    ckpt_path = hf_hub_download(repo_id=repo, filename="model.ckpt")
    names_path = hf_hub_download(repo_id=repo, filename="nameslist.json")
    cfg_path = hf_hub_download(repo_id=repo, filename="config.json")
    # Only hierarchical models publish this.
    genus_names_path = _optional_download(repo, "genus_nameslist.json")

    with open(names_path) as f:
        nameslist: list[str] = json.load(f)
    with open(cfg_path) as f:
        config: dict[str, Any] = json.load(f)
    genus_nameslist: list[str] = []
    if genus_names_path:
        with open(genus_names_path) as f:
            genus_nameslist = json.load(f)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {}) or {}
    use_location = bool(hp.get("use_location", False))
    geo_dim = int(hp.get("geo_dim", 0)) if use_location else 0

    state = _strip_lightning_prefix(ckpt.get("state_dict", ckpt))
    num_classes = len(nameslist)

    if use_location and geo_dim > 0:
        backbone = timm.create_model(config["model_name"], pretrained=False, num_classes=0)
        feat_dim = backbone.num_features
        geo_mlp = nn.Sequential(
            nn.Linear(4, geo_dim), nn.GELU(), nn.Linear(geo_dim, geo_dim),
        )
        head = nn.Linear(feat_dim + geo_dim, num_classes)
        # Backbone keys: backbone.* (timm strips its own num_classes head when 0).
        bb_sd = {k[len("backbone."):]: v for k, v in state.items()
                 if k.startswith("backbone.")}
        gm_sd = {k[len("geo_mlp."):]: v for k, v in state.items()
                 if k.startswith("geo_mlp.")}
        # TimmModelHierarchical names the primary head head_species regardless
        # of label_level; fall back to bare head.* for non-hierarchical models.
        hd_sd = {k[len("head_species."):]: v for k, v in state.items()
                 if k.startswith("head_species.")}
        if not hd_sd:
            hd_sd = {k[len("head."):]: v for k, v in state.items()
                     if k.startswith("head.")}
        bb_missing, bb_unexp = backbone.load_state_dict(bb_sd, strict=False)
        gm_missing, gm_unexp = geo_mlp.load_state_dict(gm_sd, strict=False)
        hd_missing, hd_unexp = head.load_state_dict(hd_sd, strict=False)
        print(f"[load] geo: backbone missing={len(bb_missing)} unexp={len(bb_unexp)}; "
              f"geo_mlp missing={len(gm_missing)} unexp={len(gm_unexp)}; "
              f"head missing={len(hd_missing)} unexp={len(hd_unexp)}")
        genus_head = _build_genus_head(state, genus_nameslist)
        model = _HerbModel(backbone, head, geo_mlp=geo_mlp, genus_head=genus_head)
    elif any(k.startswith("backbone.") for k in state):
        # Hierarchical, no geo (TimmModelHierarchical): backbone.* +
        # head_species.* (+ head_genus/head_family). Build the backbone headless
        # and reconstruct each head from its saved weight. The previous code
        # renamed head_species.* to head.* and pushed it through the timm model,
        # which only works when timm happens to call its classifier `head` (ViT).
        # On a ResNet (`fc`) or EfficientNet (`classifier`) those keys were
        # silently unexpected and the species head stayed randomly initialised.
        backbone = timm.create_model(config["model_name"], pretrained=False,
                                     num_classes=0)
        bb_sd = {k[len("backbone."):]: v for k, v in state.items()
                 if k.startswith("backbone.")}
        bb_missing, bb_unexp = backbone.load_state_dict(bb_sd, strict=False)
        head = _linear_from(state, "head_species.")
        if head is None:
            raise RuntimeError("hierarchical checkpoint has no head_species.* weights")
        genus_head = _build_genus_head(state, genus_nameslist)
        print(f"[load] hier: backbone missing={len(bb_missing)} unexp={len(bb_unexp)}; "
              f"head {head.in_features}→{head.out_features}")
        model = _HerbModel(backbone, head, genus_head=genus_head)
    else:
        # Legacy flat model (TimmModel): bare timm keys after stripping
        # model.model. Keep timm's own head, then detach it so _HerbModel can
        # apply it explicitly. reset_classifier(0) handles the per-architecture
        # attribute name for us.
        timm_model = timm.create_model(config["model_name"], pretrained=False,
                                       num_classes=num_classes)
        missing, unexp = timm_model.load_state_dict(state, strict=False)
        print(f"[load] plain: missing={len(missing)} unexp={len(unexp)}")
        head = timm_model.get_classifier()
        timm_model.reset_classifier(0)
        model = _HerbModel(timm_model, head, genus_head=None)

    if model.genus_head is None:
        genus_nameslist = []
    print(f"[load] {repo}: {num_classes} species"
          + (f" + {len(genus_nameslist)} genera (trained genus head)"
             if genus_nameslist else " (no genus head)"))

    model.eval()
    _loaded[repo] = {
        "model": model,
        "nameslist": nameslist,
        "genus_nameslist": genus_nameslist,
        "config": config,
        "use_location": use_location,
        "geo_dim": geo_dim,
        # Taxa dropped as too sparse at train time — embedded in the checkpoint.
        "excluded": ckpt.get("excluded_species") or {},
    }
    _loaded.move_to_end(repo)
    while len(_loaded) > _MODEL_CACHE_MAX:
        evicted, _ = _loaded.popitem(last=False)
        print(f"[cache] evicted {evicted} (LRU, max={_MODEL_CACHE_MAX})")
    return _loaded[repo]


def _build_transform(image_sz: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(image_sz),
        transforms.CenterCrop(image_sz),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@_gpu_decorator(duration=30)
def _infer_on_gpu(repo: str, x: torch.Tensor,
                  geo: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Runs in a ZeroGPU subprocess. Args go through pickle — pass a
    short string + ~5 MB image tensor + 16-byte geo, not the 1.2 GB
    model. The model is fetched from the module-level cache, which
    ZeroGPU promotes to GPU memory on first call.

    Returns (species_probs, genus_probs); genus_probs is None for models
    without a trained genus head.
    """
    bundle = _load_from_hub(repo)
    model = bundle["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    x = x.to(device)
    with torch.no_grad():
        g = geo.to(device) if geo is not None else None
        logits, genus_logits = model(x, g)
    # Temperature scaling (Guo et al. 2017): divide logits by a calibration
    # temperature before softmax so confidences aren't pinned near 100%.
    # T is per-model, stored in config.json; absent/invalid → 1.0 (unchanged).
    try:
        temperature = float(bundle["config"].get("temperature", 1.0)) or 1.0
    except (TypeError, ValueError):
        temperature = 1.0
    if temperature != 1.0:
        logits = logits / temperature
        if genus_logits is not None:
            genus_logits = genus_logits / temperature
    genus_probs = (F.softmax(genus_logits, dim=1).cpu()
                   if genus_logits is not None else None)
    return F.softmax(logits, dim=1).cpu(), genus_probs


def _excluded_md(excluded: dict) -> str:
    """One-line notice of taxa the model can't predict (dropped as too sparse)."""
    taxa = (excluded or {}).get("taxa", {}) or {}
    if not taxa:
        return ""
    rank = (excluded or {}).get("rank", "species")
    names = sorted(taxa, key=lambda n: taxa[n])   # rarest first
    shown = ", ".join(f"*{n}*" for n in names[:15])
    more  = f" +{len(names) - 15} more" if len(names) > 15 else ""
    return (f"⚠️ **{len(taxa)} {rank} are not in this model** — too few training "
            f"images, so specimens of these get forced to the nearest trained "
            f"class:\n\n{shown}{more}")


def _topk_dict(probs: torch.Tensor, names: list[str]) -> dict[str, float]:
    topk = torch.topk(probs, k=min(TOPK, probs.numel()))
    return {names[i]: float(p)
            for i, p in zip(topk.indices.tolist(), topk.values.tolist())
            if i < len(names)}


# Novelty thresholds on the *calibrated* top-1 confidence. On the African
# Rubiaceae run, held-out (in-distribution) species confidence averaged 0.887,
# vs 0.51 for a novel species and 0.40 for a novel genus — so a species cut
# near 0.6 cleanly separates "known" from "novel", and a genus cut near 0.5
# does the same at genus rank (see docs/novelty_and_mislabel_detection.md §3-4).
# Overridable per model via config.json so a future push can inject values
# fitted on that model's own held-out split.
_OOD_SPECIES_THR_DEFAULT = 0.60
_OOD_GENUS_THR_DEFAULT = 0.50
# A genus head narrower than this can't represent "some other genus", so its
# confidence saturates and is useless as a novelty signal — the verdict then
# uses species max-softmax alone. Heuristic; the family-scoped Rubiaceae model
# has 164 genera and clears it comfortably.
_OOD_MIN_GENERA = 5


def _novelty_md(species_conf: float, genus_conf: float | None,
                top_genus: str | None, cfg: dict[str, Any]) -> str:
    """A plain-language novelty verdict from the two free signals the write-up
    validates (§4.3): max-softmax and the trained genus head's confidence.

    The logic mirrors the paper's set-A / set-B split. A new *Psychotria* still
    IS a *Psychotria*: the genus head is right to be confident, and only the
    species head has nowhere to put it. So high-genus/low-species reads as a
    likely *novel species in a known genus*, while low genus confidence reads
    as a genuinely out-of-distribution taxon.
    """
    sp_thr = float(cfg.get("ood_species_conf_thr", _OOD_SPECIES_THR_DEFAULT))
    ge_thr = float(cfg.get("ood_genus_conf_thr", _OOD_GENUS_THR_DEFAULT))

    if genus_conf is not None and top_genus:
        if genus_conf < ge_thr:
            return (
                f"### 🔶 Possibly out-of-distribution\n"
                f"Even the **genus** is uncertain (top genus *{top_genus}*, "
                f"{genus_conf:.0%}). This may be a taxon — or a family — the model "
                f"has never seen. Treat every prediction here with caution."
            )
        if species_conf < sp_thr:
            return (
                f"### 🟡 Possibly a novel species\n"
                f"The **genus is recognised** (*{top_genus}*, {genus_conf:.0%}), but "
                f"species confidence is low ({species_conf:.0%}) — this may be a "
                f"species not represented in the model. **The genus is the more "
                f"trustworthy answer.**"
            )
        extra = (
            "\n\n> ⚠️ **Near-100% confidence** — if you are testing a public "
            "GBIF/herbarium scan, this image may have been seen in training."
            if species_conf >= 0.995 else ""
        )
        return (
            f"### ✅ Recognised taxon\n"
            f"Confident at both ranks (genus *{top_genus}* {genus_conf:.0%}, "
            f"species {species_conf:.0%}). Consistent with a taxon the model was "
            f"trained on.{extra}"
        )

    # No genus head — fall back to species max-softmax alone.
    if species_conf < sp_thr:
        return (
            f"### 🟡 Low confidence ({species_conf:.0%})\n"
            f"This may be a taxon the model has not seen — the top species is a "
            f"best guess, not a recognition."
        )
    extra = (
        "\n\n> ⚠️ **Near-100% confidence** — if you are testing a public "
        "GBIF/herbarium scan, this image may have been seen in training."
        if species_conf >= 0.995 else ""
    )
    return (f"### ✅ Recognised ({species_conf:.0%})\n"
            f"Consistent with a taxon the model was trained on.{extra}")


# ---------------------------------------------------------------------------
# ONNX INT4-W4 + Per-Family Calibrated RMD Backend (matches Android v1.0.10!)
# ---------------------------------------------------------------------------

_onnx_cache: dict[str, dict[str, Any]] = {}


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _load_onnx_pack(repo: str, subdir: str) -> dict[str, Any]:
    cache_key = f"{repo}/{subdir}"
    if cache_key in _onnx_cache:
        return _onnx_cache[cache_key]
    if ort is None:
        raise RuntimeError("onnxruntime is not installed")

    manifest_path = hf_hub_download(repo_id=repo, filename=f"{subdir}/manifest.json")
    manifest = json.loads(open(manifest_path).read())
    pack_info = manifest["packs"][0]
    files = pack_info["files"]

    meta_path = hf_hub_download(repo_id=repo, filename=f"{subdir}/{files['metadata']['filename']}")
    model_path = hf_hub_download(repo_id=repo, filename=f"{subdir}/{files['model']['filename']}")
    nov_path = None
    if "novelty" in files:
        nov_path = hf_hub_download(repo_id=repo, filename=f"{subdir}/{files['novelty']['filename']}")

    meta = json.loads(open(meta_path).read())
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(2, min(8, os.cpu_count() or 4))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])

    novelty = None
    if nov_path:
        raw = open(nov_path, "rb").read()
        assert raw[:8] == b"HBNOVEL1", "Invalid novelty_pack.bin header"
        ver, feat_dim, proj_dim, num_sp, num_cdf, flags = struct.unpack_from("<6i", raw, 8)
        off = 32
        W_sp = np.frombuffer(raw, dtype="<f4", count=feat_dim * proj_dim, offset=off).reshape(feat_dim, proj_dim).copy(); off += feat_dim * proj_dim * 4
        W_bg = np.frombuffer(raw, dtype="<f4", count=feat_dim * proj_dim, offset=off).reshape(feat_dim, proj_dim).copy(); off += feat_dim * proj_dim * 4
        mu_bg = np.frombuffer(raw, dtype="<f4", count=proj_dim, offset=off).copy(); off += proj_dim * 4
        mu_sp = np.frombuffer(raw, dtype="<f2", count=num_sp * proj_dim, offset=off).reshape(num_sp, proj_dim).astype(np.float32); off += num_sp * proj_dim * 2
        cdf = np.frombuffer(raw, dtype="<f4", count=num_cdf, offset=off).copy()
        novelty = {"W_sp": W_sp, "W_bg": W_bg, "mu_bg": mu_bg, "mu_sp": mu_sp, "cdf": cdf, "num_cdf": num_cdf}

    bundle = {
        "session": sess,
        "input_name": sess.get_inputs()[0].name,
        "meta": meta,
        "log_prior": np.array(meta.get("log_prior", []), dtype=np.float32),
        "novelty": novelty,
    }
    _onnx_cache[cache_key] = bundle
    print(f"[onnx] loaded {cache_key} ({len(meta['species'])} spp, RMD={'yes' if novelty else 'no'})")
    return bundle


def _softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.maximum(e.sum(), 1e-12)


def _topk_np(probs: np.ndarray, names: list[str], k: int) -> dict[str, float]:
    k = min(k, len(probs), len(names))
    idx = np.argpartition(-probs, k - 1)[:k]
    idx = idx[np.argsort(-probs[idx])]
    return {names[int(i)]: float(probs[int(i)]) for i in idx}


def _fmt_pct(p: float) -> str:
    if p >= 0.999:
        return f"{p * 100:.2f}%"
    if p >= 0.99:
        return f"{p * 100:.1f}%"
    return f"{p:.0%}"


def _render_novelty_html(tier: int, headline: str, explanation: str, chips: list[str],
                         rmd_pct: float | None, rmd_scope: str, elapsed_s: float | None = None,
                         warning_note: str | None = None, show_meter: bool | None = None) -> str:
    styles = {
        1: ("background:linear-gradient(135deg,#7f1d1d 0%,#b91c1c 60%,#9a3412 100%);color:#fff;border:2px solid #fbbf24;",
            "background:#fbbf24;color:#450a0a;", "★ POSSIBLE NEW SPECIES"),
        2: ("background:linear-gradient(135deg,#fffbeb 0%,#fef3c7 100%);color:#78350f;border:2px solid #f59e0b;",
            "background:#f59e0b;color:#fff;", "UNCERTAIN SPECIES"),
        3: ("background:linear-gradient(135deg,#fff7ed 0%,#ffedd5 100%);color:#7c2d12;border:2px solid #fb923c;",
            "background:#ea580c;color:#fff;", "LOW CONFIDENCE / UNTRAINED"),
        4: ("background:linear-gradient(135deg,#ecfdf5 0%,#dcfce7 100%);color:#14532d;border:1.5px solid #86efac;",
            "background:#16a34a;color:#fff;", "✓ RECOGNISED SPECIES"),
    }
    card_css, kicker_css, kicker_txt = styles[tier]
    chip_bg = "rgba(255,255,255,0.18)" if tier == 1 else "rgba(255,255,255,0.85)"
    chips_html = "".join(
        f'<span style="display:inline-block;padding:3px 9px;border-radius:999px;font-size:12px;'
        f'font-weight:700;background:{chip_bg};margin:2px 4px 2px 0;">{_html.escape(c)}</span>'
        for c in chips
    )
    meter_html = ""
    if show_meter is None:
        show_meter = tier in (1, 2)
    if rmd_pct is not None and show_meter:
        pos = max(2.0, min(98.0, float(rmd_pct)))
        box_bg = "rgba(0,0,0,0.22)" if tier == 1 else "rgba(255,255,255,0.72)"
        meter_html = (
            f'<div style="margin-top:10px;padding:8px 10px;border-radius:10px;background:{box_bg};">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;font-weight:700;margin-bottom:5px;">'
            f'<span>Embedding Novelty ({_html.escape(rmd_scope)})</span>'
            f'<span>{rmd_pct:.1f}th percentile</span></div>'
            f'<div style="height:8px;border-radius:999px;background:linear-gradient(90deg,#22c55e 0%,#eab308 72%,#f97316 88%,#ef4444 100%);position:relative;">'
            f'<div style="position:absolute;top:-3px;left:{pos:.1f}%;width:14px;height:14px;border-radius:50%;'
            f'background:#fff;border:3px solid #111;transform:translateX(-50%);"></div></div></div>'
        )
    warn_html = ""
    if warning_note:
        warn_html = (
            f'<div style="margin-top:9px;padding:8px 10px;border-radius:10px;'
            f'background:#fef3c7;color:#78350f;border:1px solid #f59e0b;'
            f'font-size:12.5px;line-height:1.4;font-weight:600;">'
            f'⚠️ {_html.escape(warning_note)}</div>'
        )
    time_html = f'<span style="font-size:11px;opacity:0.8;margin-left:8px;">({elapsed_s:.2f} s)</span>' if elapsed_s else ""
    return (
        f'<div style="border-radius:16px;padding:15px 16px;margin-bottom:8px;{card_css}">'
        f'<span style="display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;'
        f'font-weight:900;letter-spacing:0.06em;{kicker_css}">{kicker_txt}</span>{time_html}'
        f'<div style="font-size:20px;font-weight:900;margin-top:6px;line-height:1.2;">{_html.escape(headline)}</div>'
        f'<div style="font-size:13px;line-height:1.45;margin-top:5px;opacity:0.95;">{_html.escape(explanation)}</div>'
        f'{meter_html}'
        f'{warn_html}'
        f'<div style="margin-top:9px;">{chips_html}</div>'
        f'</div>'
    )


def _identify_onnx_pack(image: Image.Image, entry: dict[str, Any]):
    t0 = time.time()
    bundle = _load_onnx_pack(entry["repo"], entry["subdir"])
    meta = bundle["meta"]
    img_sz = int(meta.get("img_size", 640))

    img = ImageOps.exif_transpose(image).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize(img_sz, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_sz),
        transforms.ToTensor(),
        transforms.Normalize(mean=meta.get("mean", IMAGENET_MEAN), std=meta.get("std", IMAGENET_STD)),
    ])
    x = tfm(img).unsqueeze(0).numpy().astype(np.float32)

    outs = bundle["session"].run(None, {bundle["input_name"]: x})
    sp_lg, ge_lg, fa_lg = outs[0][0], outs[1][0], outs[2][0]
    emb = outs[3][0] if len(outs) >= 4 else None

    temp = max(float(meta.get("temperature", 0.6845)), 0.05)
    temp_ge = max(float(meta.get("temperature_genus", 0.670)), 0.05)
    temp_fa = max(float(meta.get("temperature_family", 0.590)), 0.05)
    tau = float(meta.get("recommended_tau", -0.5))
    lp = bundle["log_prior"]
    adj_sp = (sp_lg + (tau * lp if len(lp) == len(sp_lg) else 0.0)) / temp

    sp_p = _softmax_np(adj_sp)
    ge_p = _softmax_np(ge_lg / temp_ge)
    fa_p = _softmax_np(fa_lg / temp_fa)

    sp_dict = _topk_np(sp_p, meta["species"], TOPK)
    ge_dict = _topk_np(ge_p, meta["genus"], TOPK)
    fa_dict = _topk_np(fa_p, meta["family"], 3)

    top_sp_name, sp_conf = next(iter(sp_dict.items()))
    top_ge_name, ge_conf = next(iter(ge_dict.items()))
    top_fa_name, fa_conf = next(iter(fa_dict.items()))
    fa_idx = int(np.argmax(fa_p))

    nov = bundle["novelty"]
    has_rmd = nov is not None and emb is not None
    fam_med = meta.get("family_rmd_median") or []
    fam_sd = meta.get("family_rmd_mad_sd") or []
    has_fam_norm = has_rmd and fa_idx < len(fam_med) and fa_idx < len(fam_sd)

    rmd_pct: float | None = None
    if has_rmd:
        d_sp = float(np.sqrt(((nov["mu_sp"] - (emb @ nov["W_sp"])[None, :]) ** 2).sum(axis=1).min()))
        d_bg = float(np.sqrt(((nov["mu_bg"] - (emb @ nov["W_bg"])) ** 2).sum()))
        rmd = d_sp - d_bg
        if has_fam_norm:
            z = (rmd - float(fam_med[fa_idx])) / max(float(fam_sd[fa_idx]), 0.5)
            rmd_pct = max(0.0, min(100.0, _normal_cdf(z) * 100.0))
        else:
            cdf = nov["cdf"]
            idx = int(np.searchsorted(cdf, rmd))
            if idx <= 0:
                rmd_pct = 0.0
            elif idx >= nov["num_cdf"]:
                rmd_pct = 100.0
            else:
                frac = (rmd - float(cdf[idx - 1])) / max(float(cdf[idx] - cdf[idx - 1]), 1e-8)
                rmd_pct = ((idx - 1) + frac) * (100.0 / (nov["num_cdf"] - 1))

    # Calibrated Genus (T=0.670) & Family (T=0.590) heads undo ε=0.1 label-smoothing compression.
    # Also guard against a rare-family head overriding a very high-confidence species match.
    is_t3 = ((ge_conf < 0.65) or (fa_conf < 0.75)) and (sp_conf < 0.85)
    gap = ge_conf - sp_conf
    if has_fam_norm and rmd_pct is not None:
        is_t1 = (not is_t3) and ge_conf >= 0.70 and (
            (sp_conf < 0.45 and rmd_pct >= 80.0)
            or (sp_conf < 0.58 and gap >= 0.25 and rmd_pct >= 88.0)
            or (sp_conf < 0.65 and rmd_pct >= 95.0)
        )
    else:
        is_t1 = (not is_t3) and ge_conf >= 0.70 and (
            (sp_conf < 0.45 and (rmd_pct is None or rmd_pct >= 60.0))
            or (sp_conf < 0.58 and gap >= 0.25 and (rmd_pct is None or rmd_pct >= 70.0))
        )
    is_t2 = (not is_t3) and (not is_t1) and ge_conf >= 0.55 and sp_conf < 0.65
    rmd_scope = f"in {top_fa_name}" if has_fam_norm else "RMD"

    warning_note: str | None = None
    if is_t1:
        tier = 1
        headline = f"Possible New Species in {top_ge_name}"
        expl = (
            f"Genus {top_ge_name} is confident ({ge_conf:.0%}), while species match is low ({sp_conf:.0%})"
            + (f" and embedding novelty is high ({rmd_pct:.0f}th pct {rmd_scope})." if rmd_pct is not None else ".")
            + " Check omitted rare congeners or flag for specialist review."
        )
        chips = [f"Genus: {top_ge_name} {ge_conf:.0%}", f"Top Species: {sp_conf:.0%}"]
        if rmd_pct is not None:
            chips.append(f"Novelty ({rmd_scope}): {rmd_pct:.0f}th pct")
    elif is_t2:
        tier = 2
        headline = f"Genus {top_ge_name} ({ge_conf:.0%}) — Species Uncertain"
        expl = f"Placed reliably in {top_ge_name}, with split species confidence (top match {top_sp_name} at {sp_conf:.0%}). Compare the top candidates below."
        chips = [f"Genus: {top_ge_name} {ge_conf:.0%}", f"Top Species: {sp_conf:.0%}"]
        if rmd_pct is not None:
            chips.append(f"Novelty ({rmd_scope}): {rmd_pct:.0f}th pct")
    elif is_t3:
        tier = 3
        ge_vals = list(ge_dict.values())
        ge_conf2 = ge_vals[1] if len(ge_vals) > 1 else 0.0
        ge_ratio = ge_conf / max(ge_conf2, 1e-4)
        fam_conf_novel = (fa_conf >= 0.90) and (rmd_pct is not None and rmd_pct >= 92.0)
        if fam_conf_novel:
            headline = f"Uncertain Genus in {top_fa_name} — High Novelty"
            if ge_ratio >= 3.0:
                expl = (
                    f"Family {top_fa_name} is confident ({fa_conf:.0%}) and embedding novelty is very high "
                    f"({rmd_pct:.0f}th pct {rmd_scope}), with {top_ge_name} leading ({ge_conf:.0%}, {ge_ratio:.0f}× above #2). "
                    f"Could be an untrained family resembling {top_fa_name}, OR a novel/unrepresented species in a rare genus."
                )
            else:
                expl = (
                    f"Family {top_fa_name} is confident ({fa_conf:.0%}) and embedding novelty is very high "
                    f"({rmd_pct:.0f}th pct {rmd_scope}), but Genus is uncertain ({top_ge_name} {ge_conf:.0%}). "
                    f"Could be an untrained family resembling {top_fa_name}, OR an unrepresented genus/species."
                )
            chips = [
                f"Family: {top_fa_name} {fa_conf:.0%}",
                f"Top Genus: {top_ge_name} {ge_conf:.0%}",
                f"Novelty ({rmd_scope}): {rmd_pct:.0f}th pct",
            ]
        else:
            headline = "Low Confidence — Possible Untrained Taxon"
            expl = f"Family ({fa_conf:.0%}) or Genus ({ge_conf:.0%}) confidence is low. Active pack covers {meta.get('covered_summary', '72 families')}."
            chips = [f"Family: {fa_conf:.0%}", f"Genus: {ge_conf:.0%}"]
            if rmd_pct is not None:
                chips.append(f"Novelty ({rmd_scope}): {rmd_pct:.0f}th pct")
    else:
        tier = 4
        headline = top_sp_name
        high_rmd = rmd_pct is not None and rmd_pct >= 95.0
        sp_str = _fmt_pct(sp_conf)
        ge_str = _fmt_pct(ge_conf)
        fa_str = _fmt_pct(fa_conf)
        expl = (
            f"Confident match ({sp_str} species, {ge_str} genus). Elevated embedding distance ({rmd_pct:.0f}th pct {rmd_scope}) — often caused by lighting, angle, or unusual preservation."
            if high_rmd else
            f"Confident species match ({sp_str}; Genus {ge_str}, Family {fa_str}). Family head was less certain — check the Family & Genus ranks below (or try the full-resolution image if you dragged a small thumbnail)."
            if fa_conf < 0.70 else
            f"Confident match across Family ({fa_str}), Genus ({ge_str}), and Species ({sp_str})."
        )
        if sp_conf >= 0.999:
            warning_note = (
                f"Extreme confidence ({sp_conf * 100:.2f}%): fewer than 4% of unseen held-out sheets reach ≥99.9%. "
                f"If you are testing a public GBIF/herbarium scan, this image was probably seen in training."
            )
        elif sp_conf >= 0.995:
            warning_note = (
                f"Near-100% confidence ({sp_conf * 100:.1f}%, rounds to 100%): if you are testing a public "
                f"GBIF/herbarium scan, this image may have been seen in training (note: ~26% of genuinely unseen "
                f"specimens also reach ≥99.5%)."
            )
        chips = [f"Species: {sp_str} ✓", f"Genus: {ge_str} ✓"]
        if rmd_pct is not None:
            chips.append(f"Novelty ({rmd_scope}): {rmd_pct:.0f}th pct")

    excl_genus = (meta.get("excluded_species_by_genus") or {}).get(top_ge_name, [])
    notice = ""
    if excl_genus:
        shown = ", ".join(f"*{s}*" for s in excl_genus[:20])
        more = f" +{len(excl_genus) - 20} more" if len(excl_genus) > 20 else ""
        notice = f"⚠️ **{len(excl_genus)} rare *{top_ge_name}* species were omitted from training** — verify before declaring new:\n\n{shown}{more}"

    elapsed = time.time() - t0
    show_meter = (tier in (1, 2)) or (tier == 3 and fa_conf >= 0.90)
    verdict_html = _render_novelty_html(
        tier, headline, expl, chips, rmd_pct, rmd_scope, elapsed,
        warning_note=warning_note, show_meter=show_meter,
    )
    return (
        sp_dict,
        gr.update(value=ge_dict, visible=True),
        gr.update(value=fa_dict, visible=True),
        gr.update(value=verdict_html, visible=True),
        notice,
    )


def identify(image: Image.Image, model_choice: str,
             lat: float | None, lon: float | None):
    """Returns (species preds, genus panel, family panel, novelty verdict HTML, excluded notice)."""
    blank = gr.update(visible=False)
    if image is None:
        return {}, blank, blank, blank, ""
    entry = MODELS.get(model_choice)
    if entry is None:
        return {}, blank, blank, blank, ""

    if entry.get("backend") == "onnx_pack":
        return _identify_onnx_pack(image, entry)

    repo = entry["repo"]
    bundle = _load_from_hub(repo)
    cfg = bundle["config"]
    image_sz = int(cfg.get("image_sz", 640))
    tfm = _build_transform(image_sz)
    x = tfm(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
    geo = _encode_coords(lat, lon) if bundle["use_location"] else None
    probs, genus_probs = _infer_on_gpu(repo, x, geo)
    preds = _topk_dict(probs.squeeze(0), bundle["nameslist"])
    species_conf = float(probs.squeeze(0).max())

    notice = _excluded_md(bundle.get("excluded") or {})
    genus_names = bundle.get("genus_nameslist") or []
    has_genus = genus_probs is not None and bool(genus_names)

    genus_panel = blank
    top_genus = genus_conf = None
    if has_genus:
        genus_preds = _topk_dict(genus_probs.squeeze(0), genus_names)
        genus_panel = gr.update(value=genus_preds, visible=True)
        if len(genus_names) >= _OOD_MIN_GENERA:
            top_genus, genus_conf = next(iter(genus_preds.items()))
    novelty_md = _novelty_md(species_conf, genus_conf, top_genus, cfg)
    verdict_html = f'<div style="padding:12px 14px;border-radius:12px;background:#f5f8f6;border:1px solid #d5e2d9;">{novelty_md}</div>'
    return preds, genus_panel, blank, gr.update(value=verdict_html, visible=True), notice


def _resolve_specimen_urls(u: str) -> list[str]:
    """Expand GBIF occurrence pages & upgrade small GBIF cache thumbnails to crisp 1200 px."""
    # 1) GBIF occurrence webpage URL -> query public GBIF API for StillImage media URLs
    m_occ = re.match(r"^https?://(?:www\.)?gbif\.org/(?:[a-z]{2}/)?occurrence/(\d+)", u, re.I)
    if m_occ:
        occ_id = m_occ.group(1)
        try:
            api_req = urllib.request.Request(
                f"https://api.gbif.org/v1/occurrence/{occ_id}",
                headers={"User-Agent": "Mozilla/5.0 HerbariumID/1.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(api_req, timeout=15) as resp:
                rec = json.loads(resp.read().decode("utf-8", errors="ignore"))
            urls = [
                m["identifier"]
                for m in (rec.get("media") or [])
                if m.get("identifier") and (m.get("type", "").lower() in ("stillimage", "") or "image" in (m.get("format") or "").lower())
            ]
            if urls:
                return urls
        except Exception as e:
            print(f"[gbif-resolve] occurrence {occ_id} failed: {e}")

    # 2) GBIF image cache small thumbnail (e.g. /x260/ or /fit-in/500x/) -> try 1200 px first!
    if "api.gbif.org/v1/image/cache/" in u:
        upgraded = re.sub(r"/(?:fit-in/\d*x\d*|x\d+|\d+x\d*)/", "/fit-in/1200x/", u, count=1)
        if upgraded != u:
            return [upgraded, u]
    return [u]


def identify_url(url: str, model_choice: str,
                 lat: float | None, lon: float | None):
    """Fetch a herbarium image URL (or data:image base64 payload) server-side and run identify()."""
    blank = gr.update(visible=False)
    u = (url or "").strip()
    if not u:
        return gr.update(), {}, blank, blank, blank, ""

    # Direct base64 image payload from cross-browser drag-and-drop / Ctrl+V paste
    if u.startswith("data:image/"):
        try:
            header, b64_data = u.split(",", 1)
            raw = base64.b64decode(b64_data)
            image = Image.open(io.BytesIO(raw))
            image.load()
        except Exception as e:
            err_html = _render_novelty_html(
                3, "Could Not Decode Dropped Image",
                f"Failed to read dropped/pasted image data: {e}.",
                [], None, "", None
            )
            return gr.update(), {}, blank, blank, gr.update(value=err_html, visible=True), ""
        sp, ge, fa, nov, notice = identify(image, model_choice, lat, lon)
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        return preview, sp, ge, fa, nov, notice

    if not (u.startswith("http://") or u.startswith("https://")):
        err_html = _render_novelty_html(
            3, "Invalid Image URL",
            "Please paste or drop an image, or a direct http(s) link from GBIF, JACQ, Kew, or Meise.",
            [], None, "", None
        )
        return gr.update(), {}, blank, blank, gr.update(value=err_html, visible=True), ""

    candidates = _resolve_specimen_urls(u)
    image = None
    last_err = None
    for cand in candidates:
        try:
            req = urllib.request.Request(
                cand,
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) HerbariumID/1.0",
                    "Accept": "image/*,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read(40 * 1024 * 1024)  # 40 MB safety cap
            im = Image.open(io.BytesIO(data))
            im.load()
            image = im
            break
        except Exception as e:
            last_err = e

    if image is None:
        err_html = _render_novelty_html(
            3, "Could Not Fetch Image URL",
            f"Failed to download {u}: {last_err}. Try right-clicking the image -> Copy image, then Ctrl+V here.",
            [], None, "", None
        )
        return gr.update(), {}, blank, blank, gr.update(value=err_html, visible=True), ""

    sp, ge, fa, nov, notice = identify(image, model_choice, lat, lon)
    preview = ImageOps.exif_transpose(image).convert("RGB")
    preview.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    return preview, sp, ge, fa, nov, notice


def _model_info(model_choice: str) -> str:
    e = MODELS.get(model_choice)
    if not e:
        return "_No model selected._"
    return f"**{model_choice}** — {e['description']}\n\nRepo: `{e['repo']}`"


# Show the filter box only once the list gets long enough to be awkward.
_PICKER_SEARCH_THRESHOLD = 6


def _refresh_models():
    """Re-scan the Hub and repopulate the picker. Lets a just-published
    family appear without redeploying the Space."""
    global MODELS, DEFAULT_MODEL
    MODELS = discover_models()
    DEFAULT_MODEL = next(iter(MODELS))
    return (gr.update(choices=list(MODELS), value=DEFAULT_MODEL),
            _model_info(DEFAULT_MODEL),
            gr.update(value="", visible=len(MODELS) > _PICKER_SEARCH_THRESHOLD))


def _filter_models(query: str, current: str):
    """Filter the model radio by a case-insensitive substring. The current
    selection is always kept selectable so changing the filter never drops
    it."""
    q = (query or "").strip().lower()
    keys = [k for k in MODELS if q in k.lower()] if q else list(MODELS)
    if current in MODELS and current not in keys:
        keys = [current, *keys]
    value = current if current in keys else (keys[0] if keys else None)
    return gr.update(choices=keys, value=value)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

# 1) Apply capture="environment" ONLY on phones (keeps desktop drag/drop clean).
# 2) On desktop, let users drag an image straight from another browser tab (which
#    browsers deliver as a URL, not a File) OR press Ctrl+V with an image URL or
#    copied image anywhere on the page!
_CUSTOM_CSS = """
.herb-hidden {
  position: fixed !important;
  left: -9999px !important;
  top: -9999px !important;
  width: 1px !important;
  height: 1px !important;
  opacity: 0 !important;
  pointer-events: none !important;
  overflow: hidden !important;
}
body.herb-drop-active {
  outline: 4px dashed #16a34a !important;
  outline-offset: -8px;
}
"""

_CAPTURE_JS = """
() => {
  const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  if (isMobile) {
    const apply = () => document.querySelectorAll('input[type=file]')
        .forEach(el => el.setAttribute('capture', 'environment'));
    apply();
    new MutationObserver(apply).observe(document.body, {childList: true, subtree: true});
    return;
  }

  const setGradioInputAndClick = (boxSelector, btnSelector, val) => {
    try {
      const input = document.querySelector(boxSelector + ' textarea, ' + boxSelector + ' input');
      const btn = document.querySelector(btnSelector);
      if (!input || !btn) {
        console.warn('[HerbariumID] missing bridge element:', boxSelector, btnSelector);
        return false;
      }
      const proto = input.tagName === 'TEXTAREA'
        ? window.HTMLTextAreaElement.prototype
        : window.HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
      if (setter) setter.call(input, val);
      else input.value = val;
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.dispatchEvent(new Event('change', { bubbles: true }));
      setTimeout(() => btn.click(), 80);
      return true;
    } catch (err) {
      console.error('[HerbariumID] bridge error:', err);
      return false;
    }
  };

  const triggerUrlFetch = (url) => setGradioInputAndClick('#herb-url-in', '#herb-url-btn', url);
  const triggerB64Fetch = (dataUrl) => setGradioInputAndClick('#herb-b64-in', '#herb-b64-btn', dataUrl);

  const decodeHtml = (s) => {
    const t = document.createElement('textarea');
    t.innerHTML = s;
    return t.value;
  };

  const extractImgUrlFromHtml = (html) => {
    if (!html) return '';
    // Prefer <img src="..."> over wrapping <a href="..."> (essential for GBIF cards/galleries!)
    const mImg = html.match(/<img[^>]+\\bsrc=["']([^"']+)["']/i);
    if (mImg) {
      const u = decodeHtml(mImg[1]).trim();
      if (/^https?:\\/\\//i.test(u) || /^data:image\\//i.test(u)) return u;
    }
    const mBg = html.match(/background-image\\s*:\\s*url\\(["']?([^"')]+)["']?\\)/i);
    if (mBg) {
      const u = decodeHtml(mBg[1]).trim();
      if (/^https?:\\/\\//i.test(u)) return u;
    }
    return '';
  };

  const extractHttpUrl = (raw) => {
    if (!raw) return '';
    for (const line of raw.split(/\\r?\\n/)) {
      const s = line.trim();
      if (!s || s.startsWith('#')) continue;
      if (/^https?:\\/\\//i.test(s)) return s;
    }
    return '';
  };

  const sendImageFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const rawDataUrl = reader.result;
      if (typeof rawDataUrl !== 'string') return;
      // Downscale huge multi-MB bitmaps client-side to crisp <=1400 px JPEG so upload is instant
      const img = new Image();
      img.onload = () => {
        const maxSide = 1400;
        let w = img.naturalWidth || img.width;
        let h = img.naturalHeight || img.height;
        if (Math.max(w, h) > maxSide || rawDataUrl.length > 1500000) {
          const scale = Math.min(1, maxSide / Math.max(w, h));
          w = Math.max(1, Math.round(w * scale));
          h = Math.max(1, Math.round(h * scale));
          const c = document.createElement('canvas');
          c.width = w;
          c.height = h;
          const ctx = c.getContext('2d');
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          triggerB64Fetch(c.toDataURL('image/jpeg', 0.93));
        } else {
          triggerB64Fetch(rawDataUrl);
        }
      };
      img.onerror = () => triggerB64Fetch(rawDataUrl);
      img.src = rawDataUrl;
    };
    reader.readAsDataURL(file);
  };

  // Capture-phase dragover so cross-browser drags (Chrome <-> Firefox, GBIF -> HF Space iframe)
  // ALWAYS show a valid drop cursor even when an image is already loaded.
  window.addEventListener('dragover', (e) => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    document.body.classList.add('herb-drop-active');
  }, true);

  window.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) document.body.classList.remove('herb-drop-active');
  }, true);

  window.addEventListener('drop', (e) => {
    document.body.classList.remove('herb-drop-active');
    const dt = e.dataTransfer;
    if (!dt) return;
    e.preventDefault();
    e.stopPropagation();

    // 1) Check text/html FIRST for <img src="..."> (GBIF wraps images in <a href="/occurrence/...">!)
    const htmlUrl = extractImgUrlFromHtml(dt.getData('text/html') || '');
    if (htmlUrl) {
      if (htmlUrl.startsWith('data:image/')) triggerB64Fetch(htmlUrl);
      else triggerUrlFetch(htmlUrl);
      return;
    }

    // 2) Dropped image File (local file OR cross-browser binary image drag) — works even if an image is already loaded!
    if (dt.files && dt.files.length > 0) {
      for (const f of dt.files) {
        if ((f.type && f.type.startsWith('image/')) || /\\.(jpe?g|png|webp|gif|bmp|tif|tiff)$/i.test(f.name || '')) {
          sendImageFile(f);
          return;
        }
      }
    }

    // 3) Cross-browser URL MIME types: Firefox text/x-moz-url, text/uri-list, text/plain
    const directUrl = extractHttpUrl(dt.getData('text/x-moz-url') || '')
                   || extractHttpUrl(dt.getData('text/uri-list') || '')
                   || extractHttpUrl(dt.getData('text/plain') || '');
    if (directUrl) {
      triggerUrlFetch(directUrl);
      return;
    }

    // 4) Async DataTransferItem fallback (some cross-browser drags expose items without sync getData)
    for (const item of (dt.items || [])) {
      if (item.kind === 'file' && item.type && item.type.startsWith('image/')) {
        const f = item.getAsFile();
        if (f) { sendImageFile(f); return; }
      }
      if (item.kind === 'string' && (item.type === 'text/html' || item.type === 'text/uri-list' || item.type === 'text/plain')) {
        item.getAsString((str) => {
          const u = item.type === 'text/html' ? extractImgUrlFromHtml(str) : extractHttpUrl(str);
          if (u) {
            if (u.startsWith('data:image/')) triggerB64Fetch(u);
            else triggerUrlFetch(u);
          }
        });
        return;
      }
    }
  }, true);

  // Global Ctrl+V paste: works repeatedly for BOTH copied bitmaps and image URLs (even if an image is already loaded!)
  window.addEventListener('paste', (e) => {
    const cd = e.clipboardData;
    if (!cd) return;
    // 1) Copied bitmap image
    for (const item of (cd.items || [])) {
      if (item.type && item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          e.preventDefault();
          sendImageFile(file);
          return;
        }
      }
    }
    // 2) If focused inside ANY text input/textarea, NEVER block native paste!
    //    If it's the URL box itself, simply auto-click "Fetch URL" once native paste settles.
    const active = document.activeElement;
    if (active && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA')) {
      if (active.closest('#herb-url-in')) {
        setTimeout(() => {
          const btn = document.querySelector('#herb-url-btn');
          if (btn) btn.click();
        }, 120);
      }
      return;
    }
    const htmlUrl = extractImgUrlFromHtml(cd.getData('text/html') || '');
    if (htmlUrl) {
      e.preventDefault();
      if (htmlUrl.startsWith('data:image/')) triggerB64Fetch(htmlUrl);
      else triggerUrlFetch(htmlUrl);
      return;
    }
    const textUrl = extractHttpUrl(cd.getData('text/plain') || '');
    if (textUrl) {
      e.preventDefault();
      triggerUrlFetch(textUrl);
    }
  });
}
"""


def _image_kwargs() -> dict:
    """Desktop drag-and-drop + Ctrl+V clipboard paste + mobile rear-camera upload."""
    return dict(
        type="pil",
        format="jpeg",
        elem_id="herb-img-in",
        label="Specimen photo — drag & drop a file or web image, paste (Ctrl+V), or click to upload",
        sources=["upload", "clipboard"],
        height=500,
    )


with gr.Blocks(title="Herbarium ID", js=_CAPTURE_JS, css=_CUSTOM_CSS) as demo:
    gr.Markdown("# 🌿 Herbarium Specimen Identification")
    gr.Markdown(
        "**Drag & drop** a local file *or* an image from another browser window (GBIF, JACQ, Kew, Smithsonian), **paste (`Ctrl+V`)** "
        "a copied image or image URL, or upload below. Returns **Family**, **Genus** (*most reliable*), and **Species** (`τ = -0.50`) "
        "with a **per-family calibrated RMD novelty check**. "
        "Need offline field use on Android? [Download the Android Field App (`v1.0.12`)](https://github.com/ggosline/herbarium-field-id/releases/latest)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            img = gr.Image(**_image_kwargs())
            with gr.Row():
                url_in = gr.Textbox(
                    elem_id="herb-url-in",
                    placeholder="Or paste / drop an image or GBIF occurrence URL…",
                    show_label=False,
                    scale=4,
                )
                url_btn = gr.Button("Fetch URL", elem_id="herb-url-btn", variant="secondary", scale=1, min_width=100)
            b64_in = gr.Textbox(elem_id="herb-b64-in", elem_classes=["herb-hidden"], show_label=False)
            b64_btn = gr.Button("", elem_id="herb-b64-btn", elem_classes=["herb-hidden"])
            run = gr.Button("Identify Specimen", variant="primary", size="lg")
            with gr.Accordion("Model Picker & Options", open=False):
                search = gr.Textbox(
                    placeholder="Filter models…", show_label=False, container=False,
                    visible=len(MODELS) > _PICKER_SEARCH_THRESHOLD,
                )
                with gr.Row():
                    model_dd = gr.Radio(
                        choices=list(MODELS), value=DEFAULT_MODEL,
                        label="Model", interactive=True, scale=5,
                    )
                    refresh = gr.Button("⟳", scale=1, min_width=48)
                info = gr.Markdown(_model_info(DEFAULT_MODEL))
                with gr.Row():
                    lat_in = gr.Number(label="Latitude (° — geo models)", value=None,
                                       minimum=-90, maximum=90)
                    lon_in = gr.Number(label="Longitude (° — geo models)", value=None,
                                       minimum=-180, maximum=180)
        with gr.Column(scale=1):
            # Prominent 4-Tier Novelty Hero Card FIRST (exact parity with Android v1.0.11!)
            novelty_out = gr.HTML(visible=False)
            family_out = gr.Label(num_top_classes=3,
                                  label="Family — top 3",
                                  visible=False)
            genus_out = gr.Label(num_top_classes=TOPK,
                                 label="Genus — top 5 (★ Most Reliable Rank)",
                                 visible=False)
            out = gr.Label(num_top_classes=TOPK, label="Species — top 5 (calibrated τ = -0.50)")
            excluded_note = gr.Markdown("")

    outputs = [out, genus_out, family_out, novelty_out, excluded_note]
    url_outputs = [img, out, genus_out, family_out, novelty_out, excluded_note]
    model_dd.change(fn=_model_info, inputs=model_dd, outputs=info)
    search.change(fn=_filter_models, inputs=[search, model_dd], outputs=model_dd)
    refresh.click(fn=_refresh_models, outputs=[model_dd, info, search])
    run.click(fn=identify, inputs=[img, model_dd, lat_in, lon_in], outputs=outputs)
    img.input(fn=identify, inputs=[img, model_dd, lat_in, lon_in], outputs=outputs)
    url_btn.click(fn=identify_url, inputs=[url_in, model_dd, lat_in, lon_in], outputs=url_outputs)
    url_in.submit(fn=identify_url, inputs=[url_in, model_dd, lat_in, lon_in], outputs=url_outputs)
    b64_btn.click(fn=identify_url, inputs=[b64_in, model_dd, lat_in, lon_in], outputs=url_outputs)


# ---------------------------------------------------------------------------
# Pre-load only the default model at import.
# ---------------------------------------------------------------------------
try:
    _def_entry = MODELS[DEFAULT_MODEL]
    if _def_entry.get("backend") == "onnx_pack":
        _load_onnx_pack(_def_entry["repo"], _def_entry["subdir"])
        print(f"[startup] preloaded ONNX pack {_def_entry['repo']}/{_def_entry['subdir']}")
    else:
        _load_from_hub(_def_entry["repo"])
        print(f"[startup] preloaded {_def_entry['repo']}")
except Exception as e:
    print(f"[startup] preload of default model failed: {e}")


if __name__ == "__main__":
    demo.launch(ssr_mode=False)
