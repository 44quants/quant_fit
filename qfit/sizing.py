# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sizing engine — how big a model is in memory, and where it lands.

Calibrated against ollama 0.40.21 and 0.40.25 on 2× RTX 3090, matching the
llama.cpp memory anatomy seen in `journalctl -u ollama`:

    size_vram ≈ model buffers + KV buffers + rotation + compute reserve

- weights   — GGUF blob bytes (ollama /api/tags `size`; registry tag size
              for models not yet pulled). Split by layers across devices.
- KV cache  — ctx × attn_layers × kv_heads × head_dim × 2(K+V) × bytes/el.
              bytes/el: f16/bf16 = 2, q8_0 = 1.0625, q4_0 = 0.5625.
              Hybrid/SSM archs (qwen35, …): only non-recurrent layers hold
              ctx-scaling KV; recurrent layers get a fixed state buffer
              (~inner_size×state_size×4B each). Sliding-window archs cap
              sliding layers at their window.
- compute   — llama.cpp graph reserve per device: masks and activations,
              all proportional to the ubatch ollama picks from the context.
              Linear in ctx; the jumps are ubatch steps and the 4× masks of
              a multi-GPU pipeline.
- host side — the staged masks + ~1.1 GiB of runner/CUDA runtime in RAM.

Placement mimics the ollama scheduler with OLLAMA_SCHED_SPREAD=false:
single GPU if predicted + headroom fits → else spread across GPUs ∝ free
VRAM → else CPU-offload the remainder into RAM.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .hw import Gpu, Hardware

GiB = 1024 ** 3
MiB = 1024 ** 2

KV_ELEM_BYTES = {
    "f16": 2.0, "bf16": 2.0, "fp16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625, "q4_1": 0.625,
    "q5_0": 0.6875, "q5_1": 0.75,
    "q6_k": 0.8125,
    "iq4_nl": 0.5625,
}

# llama.cpp's compute graph, in units it actually allocates (ollama 0.40.25,
# buffer lines in the journal, llama/qwen35/bielik/smollm2, 2k…256k ctx):
#   E    = ubatch × emb × 4 B       activations, f32
#   F    = ubatch × ff × 4 B        the feed-forward hidden state
#   mask = ubatch × ctx × 2 B       attention mask, f16
#   K    = ctx × kv_heads × head_dim × 4 B    one layer's keys, dequantized
# one GPU:  mask + max(3E + 3F, K + 5E)      → within 1 MiB on llama archs
# split:  4·mask + max(3E + 3F, K + 10E)     → pipeline parallelism keeps 4 inputs
SPLIT_COPIES = 4
ROTATION_MIB = 2.5
OUTPUT_HOST_MIB = 0.5
RUNNER_RSS_GIB = 1.1                         # llama-server + CUDA runtime, any model
AUX_BUFFER_GIB = 0.2                         # draft/mmproj own compute+KV buffers
DRAFT_COMPUTE_MIB_PER_TOK = 4.7e-3           # MTP/draft runner compute ≈ ctx-scaling (1.2 GiB @262k measured)
SCHED_MIN_HEADROOM_GIB = 0.45                # ollama's per-GPU "minimum" margin


@dataclass
class ModelReq:
    """What the user asked for, resolved to architecture numbers."""
    name: str
    ctx: int                          # requested tokens (already clamped)
    kv_type: str = "q8_0"
    offload: float = 1.0              # user-pinned GPU layer fraction (1 = auto)
    parallel: int = 1
    count: int = 1                  # identical loadout instances merged into this req
    iids: list[int] = field(default_factory=list)
    # resolved from /api/show or registry:
    weights_gb: float = 0.0
    layers: int = 0
    attn_layers: int = 0              # full-context attention layers
    swa_layers: int = 0               # sliding-window attention layers
    kv_attn_layers: int = 0           # full layers owning KV (0 → =attn_layers)
    kv_swa_layers: int = 0            # swa layers owning KV (0 → =swa_layers)
    swa_cells: int = 0                # cells per swa KV holder (0 → window)
    recurrent_layers: int = 0         # SSM/linear-attn layers (fixed state)
    draft_layers: int = 0             # MTP/speculative layers (own f16 KV)
    ssm_state_gb: float = 0.0         # fixed recurrent state, all layers
    kv_heads: int = 0
    head_dim: int = 0                 # per-token dim on full-attn layers
    swa_head_dim: int = 0             # dim on sliding layers (0 = same)
    emb: int = 0
    ff: int = 0                       # feed-forward width (0 = unknown)
    ctx_native: int = 0
    sliding_window: int = 0
    arch: str = ""
    quant: str = ""
    params: int = 0
    cpu_weights_gb: float = 0.0     # weight bytes ollama CPU-maps (PLE tables)
    extra_gb: float = 0.0           # mmproj vision/audio + draft-MTP blobs
    downloaded: bool = True
    download_gb: float = 0.0


def kv_cache_gb(m: ModelReq, ctx: int | None = None,
                kv_type: str | None = None) -> float:
    ctx = ctx if ctx is not None else m.ctx
    eb = KV_ELEM_BYTES.get(kv_type or m.kv_type, 2.0)
    attn = m.kv_attn_layers or m.attn_layers
    swa_n = m.kv_swa_layers or m.swa_layers
    swa_ctx = m.swa_cells or m.sliding_window or ctx
    full = m.kv_heads * m.head_dim * 2 * attn * ctx
    swa_dim = m.swa_head_dim or m.head_dim
    swa = m.kv_heads * swa_dim * 2 * swa_n * min(ctx, swa_ctx)
    return (full + swa) * eb * m.parallel / GiB


def ubatch(m: ModelReq, ctx: int) -> int:
    """The batch ollama picks for a context. Models with an MTP/draft head get
    smaller ones; it sometimes goes lower still, so this errs on the big side."""
    if ctx <= 4096:
        return 512
    if m.draft_layers:
        return 1024 if ctx <= 65536 else 512
    return 1024 if ctx < 65536 else 2048


def _graph_mib(m: ModelReq, ctx: int) -> tuple[float, float, float, float]:
    """(mask, E, F, K) of the compute graph, MiB."""
    ub, mib = ubatch(m, ctx), 1024 * 1024
    emb = m.emb or 4096
    return (ub * ctx * 2 / mib, ub * emb * 4 / mib, ub * (m.ff or 3.5 * emb) * 4 / mib,
            ctx * m.kv_heads * m.head_dim * 4 / mib if m.attn_layers else 0.0)


def device_compute_gb(m: ModelReq, ctx: int | None = None, split: bool = False) -> float:
    """llama.cpp compute reserve per participating GPU."""
    mask, e, f, k = _graph_mib(m, ctx if ctx is not None else m.ctx)
    if m.recurrent_layers:          # hybrids keep a few more activations around
        mine = k + (14 if split else 11) * e
    else:
        mine = k + (10 if split else 5) * e
    return ((SPLIT_COPIES if split else 1) * mask + max(3 * e + 3 * f, mine)) / 1024


def aux_gb(m: ModelReq) -> float:
    """mmproj/draft weights + their own KV/compute buffers — loaded
    eagerly, ride the roomiest GPU whole (not layer-split).
    The draft/MTP runner holds its own KV at f16 — it ignores
    OLLAMA_KV_CACHE_TYPE (journal: K/V (f16) under q8_0)."""
    if m.extra_gb <= 0.01 and not m.draft_layers:
        return 0.0
    draft_kv = m.draft_layers * m.kv_heads * m.head_dim * 2 * m.ctx * 2.0 / GiB
    draft_cmp = m.draft_layers * m.ctx * DRAFT_COMPUTE_MIB_PER_TOK / 1024
    return m.extra_gb + AUX_BUFFER_GIB + draft_kv + draft_cmp


def host_compute_gb(m: ModelReq, split: bool = False) -> float:
    """Pinned host buffers: the same masks, staged in RAM."""
    mask, e, _, _ = _graph_mib(m, m.ctx)
    mib = SPLIT_COPIES * mask + 11 * e if split else mask + 5 * e
    return (mib + OUTPUT_HOST_MIB) / 1024


def total_gb(m: ModelReq, gpus: int = 1) -> float:
    """Everything the model takes; each GPU of a split holds its own graph."""
    return (m.weights_gb + aux_gb(m) + kv_cache_gb(m) + m.ssm_state_gb
            + gpus * (device_compute_gb(m, split=gpus > 1) + ROTATION_MIB / 1024))


# ------------------------------------------------------------------ plan

@dataclass
class Slot:
    kind: str                    # 'gpu' | 'ram'
    index: int
    name: str
    capacity_gb: float
    system_gb: float             # already used / reserved
    segments: list[dict] = field(default_factory=list)

    @property
    def used_gb(self) -> float:
        return sum(s["gb"] for s in self.segments)

    @property
    def free_gb(self) -> float:
        return max(0.0, self.capacity_gb - self.system_gb - self.used_gb)


def _add(slot: Slot, model: str, part: str, gb: float) -> None:
    if gb > 1e-4:
        slot.segments.append({"model": model, "part": part, "gb": gb})


def _gpu_weights(m: ModelReq) -> float:
    """Weight bytes that live on devices — CPU-mapped tensors stay in RAM."""
    return max(0.0, m.weights_gb - m.cpu_weights_gb)


def _place_full(m: ModelReq, slot: Slot) -> None:
    _add(slot, m.name, "weights", _gpu_weights(m))
    _add(slot, m.name, "aux", aux_gb(m))
    _add(slot, m.name, "kv", kv_cache_gb(m))
    _add(slot, m.name, "state", m.ssm_state_gb)
    _add(slot, m.name, "compute", device_compute_gb(m) + ROTATION_MIB / 1024)


def _split_compute(m: ModelReq, gslots: list[Slot], pipeline: bool = True) -> float:
    # the four-copy pipeline only exists with every layer on ≥ 2 GPUs
    return (device_compute_gb(m, split=pipeline and len(gslots) > 1)
            + ROTATION_MIB / 1024)


def _spread_usable(m: ModelReq, gslots: list[Slot],
                   pipeline: bool = True) -> tuple[list[Slot], float]:
    """Slots that can hold this model's compute copy + scheduler margin,
    and their summed allocatable free space (net of the aux reservation —
    the mmproj/draft blob rides the roomiest GPU whole)."""
    c = _split_compute(m, gslots, pipeline)
    usable = [s for s in gslots
              if s.free_gb - c - SCHED_MIN_HEADROOM_GIB > 0.05]
    room = {s.index: s.free_gb - c - SCHED_MIN_HEADROOM_GIB for s in usable}
    if usable and aux_gb(m) > 0.01:
        aux = max(usable, key=lambda s: s.free_gb)
        room[aux.index] = max(0.0, room[aux.index] - aux_gb(m))
    return usable, sum(room.values())


def _place_spread(m: ModelReq, usable: list[Slot], frac: float) -> float:
    """Spread `frac` of the model's layers over usable slots ∝ free space
    (each keeps the scheduler margin — never fills a GPU to 100%).
    Returns the compute reserve all of them hold together."""
    c = _split_compute(m, usable, frac >= 0.999)     # each device holds a copy
    aux_slot = max(usable, key=lambda s: s.free_gb) \
        if aux_gb(m) > 0.01 and frac > 0 else None
    room = {}
    for s in usable:
        r = s.free_gb - c - SCHED_MIN_HEADROOM_GIB
        if s is aux_slot:
            r -= aux_gb(m)
        room[s.index] = max(0.0, r)
    free_total = sum(room.values())
    if free_total <= 0:
        return 0.0
    w = _gpu_weights(m) * frac
    k = (kv_cache_gb(m) + m.ssm_state_gb) * frac
    for s in usable:
        share = room[s.index] / free_total
        _add(s, m.name, "weights", w * share)
        _add(s, m.name, "kv", k * share)
        _add(s, m.name, "compute", c)
    if aux_slot is not None:
        _add(aux_slot, m.name, "aux", aux_gb(m))
    return c * len(usable)


def plan(models: list[ModelReq], hw: Hardware,
         gpu_reserve_gb: float = 0.4, ram_reserve_gb: float = 4.0,
         resident: dict[str, dict] | None = None) -> dict:
    """Pack requested models onto the hardware, ollama-scheduler style.

    `resident`: name → {"vram_gb", "ram_gb"} for specs that exactly match
    a running ollama instance (same ctx). Those aren't re-placed — their
    real measured footprint is carved out of the 'used' share instead of
    a prediction (simulate-this-state reproduces reality).
    """
    resident = resident or {}
    gslots = [Slot("gpu", g.index, g.name, g.vram_gb,
                   g.used_gb + gpu_reserve_gb)
              for g in hw.gpus if g.vram_gb > 0]
    ram = Slot("ram", -1, "System RAM", hw.ram_total_gb,
               hw.ram_used_gb + ram_reserve_gb)

    out_models = []
    evicts = False
    # what is already loaded sits where it sits; the rest lands around it
    for m in sorted(models, key=lambda m: (m.name not in resident, -total_gb(m))):
        res = resident.get(m.name)
        if res is not None:
            # carve the model's real bytes out of system_gb → its own
            # segments; the bar shows measured usage, not a prediction
            used_now = [s.system_gb for s in gslots]
            tot = sum(used_now)
            per_gpu = res.get("per_gpu")
            placed = []
            for s, u in zip(gslots, used_now):
                share = min(per_gpu.get(s.index, 0.0) if per_gpu
                            else res["vram_gb"] * (u / tot if tot else 0.0),
                            max(0.0, s.system_gb - gpu_reserve_gb))
                if share > 0.01:
                    s.system_gb -= share
                    _add(s, m.name, "resident", share)
                    placed.append(s.index)
            ram_share = min(res["ram_gb"],
                            max(0.0, ram.system_gb - ram_reserve_gb))
            if ram_share > 0.01:
                ram.system_gb -= ram_share
                _add(ram, m.name, "resident", ram_share)
            placement = ("+".join(f"gpu{i}" for i in placed)
                         if placed else "cpu only")
            out_models.append({
                "name": m.name, "ctx": m.ctx, "ctx_native": m.ctx_native,
                "kv_type": m.kv_type, "parallel": m.parallel,
                "count": m.count, "iids": m.iids,
                "weights_gb": round(m.weights_gb, 2),
                "cpu_weights_gb": round(m.cpu_weights_gb, 2),
                "extra_gb": round(m.extra_gb, 2),
                "aux_gb": round(aux_gb(m), 2),
                "kv_gb": round(kv_cache_gb(m), 2),
                "state_gb": round(m.ssm_state_gb, 2),
                "compute_gb": round(device_compute_gb(m)
                                    + ROTATION_MIB / 1024, 2),
                "total_gb": round(res["vram_gb"] + res["ram_gb"], 2),
                "placement": placement, "resident": True,
                "downloaded": m.downloaded,
                "download_gb": round(m.download_gb, 1),
                "warnings": ["already resident in ollama — showing "
                             "measured footprint, not a prediction"],
                "arch": m.arch, "quant": m.quant, "layers": m.layers,
                "attn_layers": m.attn_layers,
            })
            continue
        warnings = []
        if m.ctx_native and m.ctx > m.ctx_native:
            warnings.append(f"ctx {m.ctx:,} exceeds native window {m.ctx_native:,} — clamped")
            m = ModelReq(**{**m.__dict__, "ctx": m.ctx_native})
        need = total_gb(m)
        # ollama's scheduler decides single-vs-split on its own pessimistic
        # estimate: full weight bytes (CPU-mapped tensors included) and KV
        # priced at f16 regardless of OLLAMA_KV_CACHE_TYPE. Verified:
        # qwen4exp@8k splits across both 3090s although only 21.5 GiB lands
        # on metal; llama3.1@128k-q8 splits because 16 GiB of f16 KV plus the
        # pipeline's own compute cost would not fit one card.
        decision_need = (_gpu_weights(m) + m.cpu_weights_gb + aux_gb(m)
                         + kv_cache_gb(m, kv_type="f16")
                         + m.ssm_state_gb + _split_compute(m, gslots))
        placement, compute, split = "", device_compute_gb(m), False
        if gslots:
            best = max(gslots, key=lambda s: s.free_gb)
            if (m.offload >= 1.0 and
                    decision_need + SCHED_MIN_HEADROOM_GIB <= best.free_gb):
                _place_full(m, best)
                placement = f"gpu{best.index}"
            else:
                # each participating GPU must hold a compute copy + the
                # scheduler's per-device margin — too-full GPUs don't join
                usable, avail = _spread_usable(m, gslots)
                layer_gb = (_gpu_weights(m) + kv_cache_gb(m)
                            + m.ssm_state_gb)
                frac = min(m.offload, avail / layer_gb) \
                    if layer_gb > 0 else 0.0
                if frac < 0.999:          # offloading: no pipeline, smaller graphs
                    usable, avail = _spread_usable(m, gslots, pipeline=False)
                    n = max(1, m.layers)  # at least one whole layer goes to RAM
                    frac = min(m.offload, avail / layer_gb, (n - 1) / n) \
                        if layer_gb > 0 else 0.0
                # with company, ollama unloads the others rather than offload.
                # Measured: llama3.1@128k next to qwen3.8:27b@128k, 25.7 GiB
                # free, 20.6 predicted + a pipeline graph per card → evicted.
                crowd = (decision_need + (len(gslots) - 1) * _split_compute(m, gslots)
                         > sum(s.free_gb for s in gslots))
                if out_models and m.offload >= 1.0 and crowd:
                    evicts = True
                    warnings.append("won't fit next to the others: ollama "
                                    "unloads them to make room")
                if frac >= 0.999:
                    compute = _place_spread(m, usable, 1.0)
                    split = len(usable) > 1
                    placement = (f"gpu{usable[0].index}" if len(usable) == 1
                                 else "split " + "+".join(
                                     f"gpu{s.index}" for s in usable))
                elif frac > 0.005:
                    compute = _place_spread(m, usable, frac)
                    rest = 1 - frac
                    _add(ram, m.name, "weights", _gpu_weights(m) * rest)
                    _add(ram, m.name, "kv", kv_cache_gb(m) * rest)
                    _add(ram, m.name, "state", m.ssm_state_gb * rest)
                    placement = f"{frac*100:.0f}% gpu · {rest*100:.0f}% cpu"
                    warnings.append("partial CPU offload — inference will be slow")
                else:
                    _add(ram, m.name, "weights", _gpu_weights(m))
                    _add(ram, m.name, "kv", kv_cache_gb(m))
                    _add(ram, m.name, "state", m.ssm_state_gb)
                    placement = "cpu only"
                    warnings.append("no GPU room — runs entirely on CPU")
            # host-side buffers + CPU-mapped weight tensors live in RAM
            _add(ram, m.name, "host", host_compute_gb(m, split) + RUNNER_RSS_GIB)
            if m.cpu_weights_gb > 0.01:
                _add(ram, m.name, "experts", m.cpu_weights_gb)
            if m.cpu_weights_gb > 1:       # a plain embedding table is no news
                warnings.append(
                    f"{m.cpu_weights_gb:.1f} GiB of weights stay CPU-mapped "
                    "in RAM (PLE/expert side-tables)")
            if m.extra_gb > 0.01:
                warnings.append(
                    f"{m.extra_gb:.1f} GiB of projector/draft weights load "
                    "eagerly on GPU (multimodal/speculative)")
        else:
            _add(ram, m.name, "weights", m.weights_gb)
            _add(ram, m.name, "aux", aux_gb(m))
            _add(ram, m.name, "kv", kv_cache_gb(m))
            _add(ram, m.name, "state", m.ssm_state_gb)
            placement = "cpu only (no GPU detected)"

        out_models.append({
            "name": m.name, "ctx": m.ctx, "ctx_native": m.ctx_native,
            "kv_type": m.kv_type, "parallel": m.parallel,
            "count": m.count, "iids": m.iids,
            "weights_gb": round(m.weights_gb, 2),
            "cpu_weights_gb": round(m.cpu_weights_gb, 2),
            "extra_gb": round(m.extra_gb, 2),
            "aux_gb": round(aux_gb(m), 2),
            "kv_gb": round(kv_cache_gb(m), 2),
            "state_gb": round(m.ssm_state_gb, 2),
            "compute_gb": round(compute, 2),
            "total_gb": round(need - device_compute_gb(m) - ROTATION_MIB / 1024 + compute, 2),
            "placement": placement, "downloaded": m.downloaded,
            "download_gb": round(m.download_gb, 1), "warnings": warnings,
            "arch": m.arch, "quant": m.quant, "layers": m.layers,
            "attn_layers": m.attn_layers,
        })

    def slot_dict(s: Slot) -> dict:
        return {
            "kind": s.kind, "index": s.index, "name": s.name,
            "capacity_gb": round(s.capacity_gb, 2),
            "system_gb": round(s.system_gb, 2),
            "used_gb": round(s.used_gb, 2),
            "free_gb": round(s.free_gb, 2),
            "pct": round(100 * (s.used_gb + s.system_gb) / s.capacity_gb, 1)
                   if s.capacity_gb else 0,
            "segments": [{"model": x["model"], "part": x["part"],
                          "gb": round(x["gb"], 2)} for x in s.segments],
        }

    all_slots = [slot_dict(s) for s in gslots] + [slot_dict(ram)]
    ram_over = ram.used_gb + ram.system_gb > ram.capacity_gb
    gpu_over = any(s.used_gb + s.system_gb > s.capacity_gb for s in gslots)
    any_cpu = any("cpu" in mo["placement"] for mo in out_models)
    verdict = ("over capacity" if (ram_over or gpu_over)
               else "too big together: ollama evicts" if evicts
               else "partial CPU offload" if any_cpu
               else "fits on GPU")
    return {
        "slots": all_slots,
        "models": out_models,
        "verdict": verdict,
        "fits": not (ram_over or gpu_over or evicts),
    }
