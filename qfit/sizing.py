"""Sizing engine — how big a model is in memory, and where it lands.

Calibrated against ollama 0.40.21 on 2× RTX 3090 (2026-12-08), matching the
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
- compute   — llama.cpp graph reserve per device. Empirical: base grows
              slowly to ~32k ctx, then a ctx² term dominates the
              attention tiling worst case.
- host side — CUDA_Host compute (~0.4× the device compute) + CPU_Mapped
              model stub (~0.28 GiB) live in RAM, not VRAM.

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

# per-device compute reserve, fitted on llama3.1:8b (2026-12-08):
#   8k→248MiB 16k→264 32k→296 64k→720 128k→~2960   (MiB)
# base term: ~220 + 2.5 MiB per 1024 ctx tokens; tail: c·ctx² kicks in ~>48k
COMPUTE_BASE_MIB = 200.0
COMPUTE_LIN_PER_TOK = 60.0 / 32768          # MiB per token (~2.4 MiB / 1k ctx)
COMPUTE_QUAD = 1.72e-7                       # MiB per token²  (emb≈4096 ref)
ROTATION_MIB = 2.5
OUTPUT_HOST_MIB = 0.5
HOST_COMPUTE_SHARE = 0.38                    # host compute ≈ 38% of Σ device
CPU_MAPPED_GIB = 0.28                        # mmap'd model stub always in RAM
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


def device_compute_gb(m: ModelReq, ctx: int | None = None) -> float:
    """llama.cpp compute reserve per participating GPU."""
    ctx = ctx if ctx is not None else m.ctx
    emb_scale = max(0.3, (m.emb or 4096) / 4096)
    # the ctx² attention-tiling term only applies to layers that attend
    # over the context — recurrent/SSM layers hold fixed-size state
    # (qwen35@262k: predicted 14.4 GiB/GPU unscaled vs 2.2 measured)
    ctx_share = min(1.0, (m.attn_layers + m.swa_layers)
                    / m.layers) if m.layers else 1.0
    mib = max(COMPUTE_BASE_MIB + COMPUTE_LIN_PER_TOK * ctx * emb_scale,
              COMPUTE_QUAD * emb_scale * ctx * ctx * ctx_share)
    return mib / 1024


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


def host_compute_gb(m: ModelReq) -> float:
    return HOST_COMPUTE_SHARE * device_compute_gb(m) + OUTPUT_HOST_MIB / 1024


def total_gb(m: ModelReq) -> float:
    return (m.weights_gb + aux_gb(m) + kv_cache_gb(m) + m.ssm_state_gb
            + device_compute_gb(m) + ROTATION_MIB / 1024)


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


def _spread_usable(m: ModelReq, gslots: list[Slot]) -> tuple[list[Slot], float]:
    """Slots that can hold this model's compute copy + scheduler margin,
    and their summed allocatable free space (net of the aux reservation —
    the mmproj/draft blob rides the roomiest GPU whole)."""
    c = device_compute_gb(m) + ROTATION_MIB / 1024
    usable = [s for s in gslots
              if s.free_gb - c - SCHED_MIN_HEADROOM_GIB > 0.05]
    room = {s.index: s.free_gb - c - SCHED_MIN_HEADROOM_GIB for s in usable}
    if usable and aux_gb(m) > 0.01:
        aux = max(usable, key=lambda s: s.free_gb)
        room[aux.index] = max(0.0, room[aux.index] - aux_gb(m))
    return usable, sum(room.values())


def _place_spread(m: ModelReq, usable: list[Slot], frac: float) -> None:
    """Spread `frac` of the model's layers over usable slots ∝ free space
    (each keeps the scheduler margin — never fills a GPU to 100%)."""
    c = device_compute_gb(m) + ROTATION_MIB / 1024   # each device holds a copy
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
        return
    w = _gpu_weights(m) * frac
    k = (kv_cache_gb(m) + m.ssm_state_gb) * frac
    for s in usable:
        share = room[s.index] / free_total
        _add(s, m.name, "weights", w * share)
        _add(s, m.name, "kv", k * share)
        _add(s, m.name, "compute", c)
    if aux_slot is not None:
        _add(aux_slot, m.name, "aux", aux_gb(m))


def plan(models: list[ModelReq], hw: Hardware,
         gpu_reserve_gb: float = 0.4, ram_reserve_gb: float = 4.0,
         ctx_cap: int = 0,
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
    for m in sorted(models, key=total_gb, reverse=True):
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
        if ctx_cap and m.ctx > ctx_cap:
            warnings.append(f"ctx {m.ctx:,} > server OLLAMA_CONTEXT_LENGTH — clamped to {ctx_cap:,}")
            m = ModelReq(**{**m.__dict__, "ctx": ctx_cap})
        if m.ctx_native and m.ctx > m.ctx_native:
            warnings.append(f"ctx {m.ctx:,} exceeds native window {m.ctx_native:,} — clamped")
            m = ModelReq(**{**m.__dict__, "ctx": m.ctx_native})
        need = total_gb(m)
        # ollama's scheduler decides single-vs-split on its own pessimistic
        # estimate: full weight bytes (CPU-mapped tensors included) and KV
        # priced at f16 regardless of OLLAMA_KV_CACHE_TYPE. Verified:
        # qwen4exp@8k splits across both 3090s although only 21.5 GiB lands
        # on metal; llama3.1@128k-q8 splits because predicted f16 KV ~17 GiB.
        decision_need = (_gpu_weights(m) + m.cpu_weights_gb + aux_gb(m)
                         + kv_cache_gb(m, kv_type="f16")
                         + m.ssm_state_gb + device_compute_gb(m)
                         + ROTATION_MIB / 1024)
        placement = ""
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
                if frac >= 0.999:
                    _place_spread(m, usable, 1.0)
                    placement = (f"gpu{usable[0].index}" if len(usable) == 1
                                 else "split " + "+".join(
                                     f"gpu{s.index}" for s in usable))
                elif frac > 0.005:
                    _place_spread(m, usable, frac)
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
            _add(ram, m.name, "host", host_compute_gb(m) + CPU_MAPPED_GIB)
            if m.cpu_weights_gb > 0.01:
                _add(ram, m.name, "experts", m.cpu_weights_gb)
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
            "compute_gb": round(device_compute_gb(m) + ROTATION_MIB / 1024, 2),
            "total_gb": round(need, 2),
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
               else "partial CPU offload" if any_cpu
               else "fits on GPU")
    return {
        "slots": all_slots,
        "models": out_models,
        "verdict": verdict,
        "fits": not (ram_over or gpu_over),
    }
