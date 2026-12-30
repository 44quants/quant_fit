# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF header extraction — local files and remote range requests.

For a model that isn't pulled yet we still want its real architecture
(layers, kv heads, head dim, ctx, hybrid flags). The GGUF metadata sits at
the start of the blob, so a few MB of range requests on
registry.ollama.ai gives the full kv table without downloading weights.
"""
from __future__ import annotations

import functools
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import httpx

REGISTRY = "https://registry.ollama.ai"

VT_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
           8: None, 9: None, 10: 8, 11: 8, 12: 8}
VT_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
          6: "f", 10: "Q", 11: "q", 12: "d"}

# keys we care about — parsed greedily, we can stop early once seen
_WANT_SUFFIXES = (
    "block_count", "context_length", "embedding_length",
    "attention.head_count", "attention.head_count_kv",
    "attention.key_length", "attention.value_length",
    "attention.sliding_window", "attention.sliding_window_pattern",
    "attention.recurrent_layers", "full_attention_interval",
    "rope.dimension_count", "rope.dimension_sections",
    "ssm.conv_kernel", "ssm.group_count", "ssm.inner_size",
    "ssm.state_size", "ssm.time_step_rank",
    "attention.shared_kv_layers", "nextn_predict_layers",
    "feed_forward_length", "vocab_size",
    "expert_count", "expert_used_count",
    "general.architecture", "general.parameter_count",
    "general.size_label", "general.name", "general.basename",
    "vision.block_count", "pooling_type",
)


# ggml tensor types → (block_size, type_size bytes)
GGML_TYPE = {
    0: (1, 4), 1: (1, 2),                      # F32 F16
    2: (32, 18), 3: (32, 20),                  # Q4_0 Q4_1
    6: (32, 22), 7: (32, 24),                  # Q5_0 Q5_1
    8: (32, 34), 9: (32, 40),                  # Q8_0 Q8_1
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 15: (256, 292),            # Q2_K..Q8_K
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
    20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
    24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2),                 # IQ1_M BF16
    31: (32, 18), 32: (32, 18), 33: (32, 18),  # Q4_0_4_4/8/8
    34: (256, 54), 35: (256, 66),              # TQ1_0 TQ2_0
    36: (32, 18), 37: (32, 18), 38: (32, 18),  # IQ4_NL_4_4/8/8
    39: (32, 17),                              # MXFP4
}

# Tensors ollama leaves CPU-mapped even at 100% GPU offload — observed:
# qwen4exp maps per_layer_token_embd (13.1 GiB PLE table); gemma4 (full PLE
# arch — has per_layer_model_proj) additionally CPU-maps token_embd itself
# (315 MiB). Verified byte-for-byte against load_tensors journal lines.
_CPUMAP_RE = re.compile(r"per_layer_token_embd|per_layer_model_proj|per_layer_proj_norm")


def _rd(fmt: str, buf: bytes, off: int):
    sz = struct.calcsize(fmt)
    return struct.unpack_from(fmt, buf, off)[0], off + sz


def parse_tensor_infos(buf: bytes, off: int, n: int) -> list[dict[str, Any]]:
    """Tensor info section after the kv pairs → [{name, bytes, type}]."""
    out = []
    for _ in range(n):
        try:
            nlen, off = _rd("<Q", buf, off)
            name = buf[off:off + nlen].decode("utf-8", "replace")
            off += nlen
            nd, off = _rd("<I", buf, off)
            dims = struct.unpack_from(f"<{nd}Q", buf, off)
            off += 8 * nd
            ttype, off = _rd("<I", buf, off)
            _toff, off = _rd("<Q", buf, off)
        except (struct.error, IndexError):
            break
        bs, ts = GGML_TYPE.get(ttype, (1, 8))
        nelem = 1
        for d in dims:
            nelem *= d
        out.append({"name": name, "type": ttype,
                    "bytes": ((nelem + bs - 1) // bs) * ts})
    return out


@functools.lru_cache(maxsize=64)
def local_tensors(path: str) -> tuple[dict, ...]:
    """Tensor table of a blob. Blobs are content-addressed, so the answer
    never changes — and parsing up to 96 MiB of header is not free."""
    return tuple(read_local_meta(path, want_tensors=True).get("__tensors__") or ())


def cpu_mapped_bytes(tensors: list[dict] | None) -> int:
    """Weight bytes ollama keeps in host RAM even at full GPU offload."""
    if not tensors:
        return 0
    # gemma-style full-PLE: per_layer_model_proj exists → token_embd too
    full_ple = any(t["name"] == "per_layer_model_proj.weight"
                   for t in tensors)
    # the input embedding is a table lookup, done on the CPU; it only takes
    # VRAM when it doubles as the output matrix (tied weights)
    untied = any(t["name"] == "output.weight" for t in tensors)
    total = 0
    for t in tensors:
        n = t["name"]
        if _CPUMAP_RE.search(n) or ((full_ple or untied) and n == "token_embd.weight"):
            total += t["bytes"]
    return total


def parse_header(buf: bytes, want_all: bool = False,
                 want_tensors: bool = False) -> dict[str, Any]:
    """Parse GGUF metadata kv-pairs from a leading chunk of the file.

    Returns {} if the buffer isn't GGUF or is truncated before we finish
    the header — caller decides whether to fetch more. With want_tensors
    the whole kv table + tensor infos are parsed (no early exit) and the
    result carries __tensors__.
    """
    if len(buf) < 24 or buf[:4] != b"GGUF":
        return {}
    off = 4
    _ver, off = _rd("<I", buf, off)
    ntensors, off = _rd("<Q", buf, off)
    nkv, off = _rd("<Q", buf, off)
    out: dict[str, Any] = {}
    for _ in range(nkv):
        try:
            klen, off = _rd("<Q", buf, off)
            key = buf[off:off + klen].decode("utf-8", "replace")
            off += klen
            vtype, off = _rd("<I", buf, off)
            if vtype == 8:                       # STRING
                slen, off = _rd("<Q", buf, off)
                val = buf[off:off + slen].decode("utf-8", "replace")
                off += slen
            elif vtype == 9:                     # ARRAY
                etype, off = _rd("<I", buf, off)
                n, off = _rd("<Q", buf, off)
                wanted = any(key.endswith(s) for s in _WANT_SUFFIXES)
                if etype == 8:
                    vals = []
                    for _j in range(n):
                        sl, off = _rd("<Q", buf, off)
                        if wanted:
                            vals.append(buf[off:off + sl].decode("utf-8", "replace"))
                        off += sl
                    val = vals if wanted else f"<array[{n}]>"
                elif etype == 7 or etype in VT_FMT:
                    sz = 1 if etype == 7 else struct.calcsize(VT_FMT[etype])
                    if wanted and n <= 64:
                        val = list(struct.unpack_from(f"<{n}B" if etype == 7
                                                      else f"<{n}{VT_FMT[etype]}",
                                                      buf, off))
                        if etype == 7:
                            val = [bool(x) for x in val]
                    else:
                        val = f"<array[{n}]>"
                    off += sz * n
                else:
                    return out                    # unknown elem type — bail
            elif vtype == 7:                     # BOOL
                val, off = _rd("<B", buf, off)
                val = bool(val)
            elif vtype in VT_FMT:
                val, off = _rd(VT_FMT[vtype], buf, off)
            else:
                return out
        except (struct.error, IndexError):
            return out                           # truncated mid-header
        out[key] = val
        if not want_tensors:
            # ollama writes all <arch>.*/general.* keys before the tokenizer
            # block — once we hit tokenizer.* with the structural set
            # complete, the header is done (saves parsing 100k+ strings)
            structural = ("general.architecture", "block_count",
                          "context_length", "embedding_length",
                          "attention.head_count")
            have = all(any(kk.endswith(s) for kk in out) for s in structural)
            if have and key.startswith("tokenizer."):
                out["__complete__"] = True
                return out
            if not want_all and len(out) >= 400:
                break
    if want_tensors:
        tensors = parse_tensor_infos(buf, off, ntensors)
        out["__tensors__"] = tensors
        if len(tensors) == ntensors:
            out["__complete__"] = True
        return out
    out["__complete__"] = True
    return out


def local_manifest_layers(name: str, tag: str,
                          models_dir: str) -> list[dict]:
    """Parsed 'layers' array from the model's manifest (v1 + v2 stores)."""
    ns, _, base = name.partition("/")
    if not base:
        ns, base = "library", name
    roots = [Path(models_dir) / "manifests-v2" / "ollama.com",
             Path(models_dir) / "manifests" / "registry.ollama.ai",
             Path(models_dir) / "manifests"]
    for root in roots:
        mp = root / ns / base / tag
        try:
            man = json.loads(mp.read_text())
        except (OSError, ValueError):      # missing, or not ours to read
            continue
        layers = man.get("layers", [])
        if layers:
            return layers
    return []


def extra_blob_bytes(layers: list[dict]) -> int:
    """Non-model blobs that still load onto the GPU at startup —
    mmproj (vision/audio 'projector') and speculative 'draft' models."""
    return sum(l.get("size", 0) for l in layers
               if any(t in l.get("mediaType", "")
                      for t in ("projector", "draft")))


def local_blob_path(name: str, tag: str, models_dir: str) -> str | None:
    """model blob path under an ollama models dir (v1 + v2 manifest stores)."""
    layers = local_manifest_layers(name, tag, models_dir)
    if not layers:
        return None
    model = [l for l in layers if "model" in l.get("mediaType", "")]
    pick = (model or layers)
    blob = max(pick, key=lambda l: l.get("size", 0))
    digest = blob.get("digest", "").replace(":", "-")
    bp = Path(models_dir) / "blobs" / digest
    return str(bp) if digest and os.access(bp, os.R_OK) else None


def read_local_meta(path: str, want_tensors: bool = False) -> dict[str, Any]:
    """Parse the GGUF header from a local blob file."""
    meta: dict[str, Any] = {}
    with open(path, "rb") as f:
        for want in ((4, 16, 96) if want_tensors else (4,)):
            f.seek(0)
            buf = f.read(want * 1024 * 1024)
            meta = parse_header(buf, want_tensors=want_tensors)
            if meta.get("__complete__"):
                break
    meta.pop("__complete__", None)
    return meta


def manifest_layers(name: str, tag: str,
                    client: httpx.Client | None = None) -> dict:
    """OCI manifest for name:tag → {digest, size} of the model blob."""
    ns, _, base = name.partition("/")
    if not base:
        ns, base = "library", name
    cl = client or httpx.Client(timeout=30)
    r = cl.get(f"{REGISTRY}/v2/{ns}/{base}/manifests/{tag}",
               headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    r.raise_for_status()
    man = r.json()
    blobs = []
    for layer in man.get("layers", []):
        mt = layer.get("mediaType", "")
        if "gguf" in mt or "model" in mt:
            blobs.append(layer)
    if not blobs and man.get("layers"):
        blobs = [max(man["layers"], key=lambda l: l.get("size", 0))]
    if not blobs:
        return {}
    b = max(blobs, key=lambda l: l.get("size", 0))
    return {"digest": b["digest"], "size": b.get("size", 0),
            "ns": ns, "base": base,
            "extra_bytes": extra_blob_bytes(man.get("layers", [])),
            "all_layers": [l.get("size", 0) for l in man.get("layers", [])]}


def fetch_remote_meta(name: str, tag: str,
                      on_note=None) -> tuple[dict[str, Any], int]:
    """Range-fetch a registry model's GGUF header → (meta, blob_size)."""
    info = manifest_layers(name, tag)
    if not info:
        return {}, 0
    digest, size = info["digest"], info["size"]
    url = f"{REGISTRY}/v2/{info['ns']}/{info['base']}/blobs/{digest}"
    got = b""
    meta: dict[str, Any] = {}
    with httpx.Client(timeout=60, follow_redirects=True) as cl:
        # grow the window until the header parses complete or we hit the cap
        for want in (2, 8, 32):
            n = min(want * 1024 * 1024, size)
            r = cl.get(url, headers={"Range": f"bytes=0-{n - 1}"})
            r.raise_for_status()
            got = r.content
            meta = parse_header(got)
            if meta.get("__complete__"):
                break
            if on_note:
                on_note(f"gguf header truncated at {want}MiB — refetching bigger")
        # MoE/PLE? then we also want the tensor table — some tensors
        # (per-layer embeddings, experts) get CPU-mapped by the scheduler
        want_t = any(k.endswith("expert_count") or "per_layer" in k
                     for k in meta)
        if want_t:
            if on_note:
                on_note("MoE/PLE model — fetching tensor table for CPU-map sizing")
            for want in (16, 48, 128):
                n = min(want * 1024 * 1024, size)
                if n <= len(got):
                    continue
                r = cl.get(url, headers={"Range": f"bytes=0-{n - 1}"})
                r.raise_for_status()
                got = r.content
                meta = parse_header(got, want_tensors=True)
                if meta.get("__complete__"):
                    break
                if on_note:
                    on_note(f"tensor table truncated at {want}MiB — growing")
    meta.pop("__complete__", None)
    return meta, size


def meta_to_arch(meta: dict[str, Any], weights_gb: float,
                 name: str, extra_gb: float = 0.0) -> dict[str, Any]:
    """Raw gguf kv dict → the fields sizing.ModelReq consumes."""
    def k(suffix, default=None):
        for key, v in meta.items():
            if key.endswith("." + suffix) or key == suffix:
                return v
        return default

    def _num(v, default=0):
        """list-valued metadata (per-layer) → take the max."""
        if isinstance(v, list):
            vals = [x for x in v if isinstance(x, (int, float))]
            return int(max(vals)) if vals else default
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    arch = meta.get("general.architecture") or ""
    layers = _num(k("block_count"))
    emb = _num(k("embedding_length"))
    heads = _num(k("attention.head_count"))
    kv_heads = _num(k("attention.head_count_kv")) or heads
    head_dim = _num(k("attention.key_length")) or (emb // heads if heads else 0)
    swa_head_dim = _num(k("attention.key_length_swa")) or \
        _num(k("rope.dimension_count_swa")) or head_dim

    # layer classification — recurrent (SSM), sliding-window, full attention
    rec = k("attention.recurrent_layers")
    swa_pat = k("attention.sliding_window_pattern")
    fai = _num(k("full_attention_interval"))
    if isinstance(rec, list):
        recurrent = sum(1 for x in rec if x)
    elif fai and _num(k("ssm.inner_size")):
        # qwen35-style hybrid export without the recurrent_layers bool
        # list — every `interval`-th layer is full attention, the rest
        # are gated-deltanet/SSM (verified: 65 layers, interval 4 →
        # llama.cpp allocates KV for exactly 16)
        recurrent = max(0, layers - layers // fai)
    else:
        recurrent = 0
    attn_total = layers - recurrent
    swa_layers = 0
    if isinstance(swa_pat, list):
        # gemma-style: bool per layer — True means sliding
        swa_layers = sum(1 for x in swa_pat if x)
    elif _num(k("attention.sliding_window")):
        interval = fai or 6
        full_count = max(1, attn_total // interval)
        swa_layers = max(0, attn_total - full_count)
    attn_layers = max(0, attn_total - swa_layers)

    # shared-KV archs (gemma4): only layers at index ≥ shared_kv_layers
    # own a KV buffer — earlier layers of the same type delegate to them
    # (verified: 35 layers, shared=20 → 3 full + 12 SWA KV holders; the
    # SWA cache then allocates 5×window cells per holder)
    shared = _num(k("attention.shared_kv_layers"))
    kv_attn_layers, kv_swa_layers, swa_cells = attn_layers, swa_layers, 0
    if shared and isinstance(swa_pat, list):
        kv_attn_layers = sum(1 for i in range(shared, len(swa_pat))
                             if not swa_pat[i])
        kv_swa_layers = sum(1 for i in range(shared, len(swa_pat))
                            if swa_pat[i])
        swa_cells = 5 * _num(k("attention.sliding_window"))

    inner = _num(k("ssm.inner_size"))
    state = _num(k("ssm.state_size"))
    ssm_gb = recurrent * inner * state * 4 / GiB if inner and state else 0.0
    tensors = meta.get("__tensors__")
    if tensors:
        # exact weight bytes beat the blob size (excludes tokenizer/mmproj
        # blobs that /api/tags and the manifest size lump in)
        weights_gb = sum(t["bytes"] for t in tensors) / GiB
    else:
        # /api/tags size lumps projector+draft blobs in — they're counted
        # separately in extra_gb, so don't double them up.
        weights_gb = max(0.0, weights_gb - extra_gb)
    return {
        "name": name,
        "arch": arch,
        "params": int(meta.get("general.parameter_count") or 0),
        "param_label": meta.get("general.size_label") or "",
        "layers": layers,
        "attn_layers": attn_layers,
        "swa_layers": swa_layers,
        "kv_attn_layers": kv_attn_layers,
        "kv_swa_layers": kv_swa_layers,
        "swa_cells": swa_cells,
        "draft_layers": _num(k("nextn_predict_layers")),
        "recurrent_layers": recurrent,
        "ssm_state_gb": ssm_gb,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "swa_head_dim": swa_head_dim,
        "emb": emb,
        "ff": _num(k("feed_forward_length")),
        "ctx_native": _num(k("context_length")),
        "sliding_window": _num(k("attention.sliding_window")),
        "shared_kv_layers": _num(k("attention.shared_kv_layers")),
        "expert_count": _num(k("expert_count")),
        "cpu_weights_gb": cpu_mapped_bytes(tensors) / GiB,
        "extra_gb": extra_gb,
        "weights_gb": weights_gb,
    }


GiB = 1024 ** 3
