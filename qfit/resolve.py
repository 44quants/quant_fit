"""Resolve a model name (+ user knobs) into a sizing.ModelReq.

Local models:  /api/tags size + /api/show model_info (the real gguf kv table).
Remote models: OCI manifest → blob size + ranged GGUF header fetch, cached
               on disk (arch data never changes for a digest).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from . import gguf
from .config import load
from .ollama import OllamaClient, base_tag, registry_name
from .sizing import ModelReq


CACHE_V = 3        # bump when meta_to_arch output changes meaning
CACHE_DAYS = 7


def _cache_path(name: str, tag: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{name}__{tag}")
    return load().home / "gguf-cache" / f"{safe}.json"


def _meta_from_show(show: dict) -> dict[str, Any]:
    """/api/show model_info is already the flat gguf kv dict."""
    return show.get("model_info") or {}


def local_arch(name: str, ollama: OllamaClient,
               tags_entry: dict | None = None,
               models_dir: str = "") -> dict[str, Any]:
    weights_gb = (tags_entry or {}).get("size", 0) / gguf.GiB
    show = ollama.show(name)
    meta = _meta_from_show(show)
    mf_ctx = re.search(r"(?m)^\s*num_ctx\s+([\d.eE+]+)", show.get("parameters") or "")
    name_only, _, tag = name.partition(":")
    tag = tag or "latest"
    # MoE/PLE? then we need the tensor table from the local blob — some
    # tensors (per-layer embeddings, PLE token_embd) are CPU-mapped and
    # don't use VRAM.
    if models_dir and any(k.endswith("expert_count") or "per_layer" in k
                          for k in meta):
        bp = gguf.local_blob_path(name_only, tag, models_dir)
        if bp:
            try:
                meta["__tensors__"] = gguf.local_tensors(bp)
            except OSError:
                pass
    # mmproj (vision/audio) + speculative draft blobs ride the same tag and
    # land on the GPU eagerly at load — count them separately.
    extra_gb = 0.0
    if models_dir:
        extra_gb = (gguf.extra_blob_bytes(
            gguf.local_manifest_layers(name_only, tag, models_dir)) / gguf.GiB)
    a = gguf.meta_to_arch(meta, weights_gb, registry_name(name),
                          extra_gb=extra_gb)
    det = (tags_entry or {}).get("details") or {}
    a["quant"] = det.get("quantization_level") or ""
    a["param_label"] = a["param_label"] or det.get("parameter_size") or ""
    a["ctx_modelfile"] = int(float(mf_ctx.group(1))) if mf_ctx else 0  # 1.048576e+06
    return a


def remote_arch(name: str, tag: str, size_gib: float = 0.0,
                use_cache: bool = True) -> dict[str, Any]:
    """Fetch the GGUF header for a registry tag (cached on disk)."""
    cp = _cache_path(name, tag)
    if use_cache:
        try:
            # tags move (":latest" most of all) — a week-old header may
            # describe a different model
            if time.time() - cp.stat().st_mtime < CACHE_DAYS * 86400:
                d = json.loads(cp.read_text())
                if d.get("cache_v") == CACHE_V:
                    return d
        except (ValueError, OSError):
            pass
    try:
        info = gguf.manifest_layers(name, tag)
        blob_gb = (info.get("size") or 0) / gguf.GiB
        extra_gb = (info.get("extra_bytes") or 0) / gguf.GiB
        meta, _ = gguf.fetch_remote_meta(name, tag)
    except Exception as e:
        raise ValueError(f"{name}:{tag} not resolvable — "
                         f"{str(e).splitlines()[0][:160]}") from e
    # meta_to_arch wants the whole tag and takes the projector/draft blobs
    # out again; the listed tag size is only a fallback
    a = gguf.meta_to_arch(meta, blob_gb + extra_gb if blob_gb else size_gib,
                          registry_name(name), extra_gb=extra_gb)
    a["cache_v"] = CACHE_V
    try:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(a))
    except OSError:
        pass
    return a


def to_req(spec: dict, arch: dict, server_kv: str = "q8_0",
           server_ctx: int = 0) -> ModelReq:
    """No explicit ctx → what the server would pick: Modelfile num_ctx, then
    OLLAMA_CONTEXT_LENGTH, never past the native window. With neither set,
    size for the full native window (ollama's own fallback depends on VRAM)."""
    native = int(arch.get("ctx_native") or 0)
    ctx = int(spec.get("ctx") or 0)
    if ctx <= 0:
        ctx = int(arch.get("ctx_modelfile") or 0) or server_ctx or native or 8192
        if native:
            ctx = min(ctx, native)
    return ModelReq(
        name=spec.get("name") or arch["name"],
        ctx=ctx,
        kv_type=spec.get("kv_type") or server_kv,
        offload=float(spec.get("offload", 1.0)),
        parallel=max(1, int(spec.get("parallel", 1))),
        iids=[spec["iid"]] if spec.get("iid") is not None else [],
        weights_gb=float(arch.get("weights_gb") or 0.0),
        layers=int(arch.get("layers") or 0),
        attn_layers=int(arch.get("attn_layers") or arch.get("layers") or 0),
        swa_layers=int(arch.get("swa_layers") or 0),
        kv_attn_layers=int(arch.get("kv_attn_layers") or 0),
        kv_swa_layers=int(arch.get("kv_swa_layers") or 0),
        swa_cells=int(arch.get("swa_cells") or 0),
        recurrent_layers=int(arch.get("recurrent_layers") or 0),
        draft_layers=int(arch.get("draft_layers") or 0),
        ssm_state_gb=float(arch.get("ssm_state_gb") or 0.0),
        kv_heads=int(arch.get("kv_heads") or 0),
        head_dim=int(arch.get("head_dim") or 0),
        swa_head_dim=int(arch.get("swa_head_dim") or 0),
        emb=int(arch.get("emb") or 0),
        ff=int(arch.get("ff") or 0),
        ctx_native=int(arch.get("ctx_native") or 0),
        sliding_window=int(arch.get("sliding_window") or 0),
        arch=arch.get("arch") or "",
        quant=arch.get("quant") or "",
        params=int(arch.get("params") or 0),
        cpu_weights_gb=float(arch.get("cpu_weights_gb") or 0.0),
        extra_gb=float(arch.get("extra_gb") or 0.0),
        downloaded=bool(arch.get("downloaded", True)),
        download_gb=float(arch.get("download_gb") or 0.0),
    )
