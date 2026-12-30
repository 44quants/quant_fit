# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify predictions against reality — actually load the models in ollama,
read back `ollama ps` + nvidia-smi deltas + runner RSS, and score it."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .hw import RUNNER_COMMS as _RUNNER_COMMS, detect_gpus
from .ollama import OllamaClient, canon_name
from .sizing import ModelReq, total_gb, kv_cache_gb, device_compute_gb


@dataclass
class VerifyEvent:
    kind: str            # phase|pull|load|measure|done|error
    model: str = ""
    msg: str = ""
    data: dict = field(default_factory=dict)


def _gpu_used(ollama_url_note=None) -> dict[int, float]:
    try:
        return {g.index: g.used_gb for g in detect_gpus(None)}
    except Exception:
        return {}


def _ollama_rss_gb() -> float:
    """Resident memory of ollama + llama runner processes. CPU-mapped
    weights are lazily-faulted mmap — RSS is a *lower bound* that grows
    as real inference touches pages."""
    total = 0.0
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/comm') as f:
                comm = f.read().strip()
            if not any(c in comm for c in _RUNNER_COMMS):
                continue
            with open(f'/proc/{pid}/status') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        total += float(line.split()[1])
                        break
        except (OSError, UnicodeDecodeError):
            continue
    return round(total / 1024**2, 2)


def verify(models: list[ModelReq], predictions: dict[str, dict],
           ollama: OllamaClient,
           event: Callable[[VerifyEvent], None] | None = None,
           keep_loaded: bool = False,
           pull_missing: bool = True) -> dict:
    """Load each model for real; compare predicted vs actual residency."""
    ev = event or (lambda e: None)
    results: dict[str, Any] = {"models": [], "ts": time.time()}

    base_gpu = _gpu_used()
    last_ram = _ollama_rss_gb()
    ev(VerifyEvent("phase", msg="baseline snapshot",
                   data={"gpu_used": base_gpu, "rss_gb": last_ram}))

    loaded: list[str] = []
    for m in models:
        name = m.name
        cname = canon_name(name)
        rec: dict[str, Any] = {"name": name, "ctx": m.ctx,
                               "kv_type": m.kv_type,
                               "predicted": predictions.get(name, {})}
        did_load = False
        try:
            # asked per model: loading the previous one may have evicted it
            resident = next((p for p in ollama.ps()
                             if canon_name(p["name"]) == cname), None)
            # a resident runner only counts if it was loaded with the
            # same ctx — measuring the wrong instance lies about the fit
            if resident is not None and \
                    (resident.get("context_length") or 0) == m.ctx:
                pass
            else:
                if not m.downloaded:
                    if not pull_missing:
                        rec["error"] = "model not pulled"
                        results["models"].append(rec)
                        continue
                    ev(VerifyEvent("pull", name, f"pulling {name}…"))
                    def _prog(e, _n=name):
                        if e.get("total") and e.get("completed"):
                            ev(VerifyEvent("pull", _n, e.get("status", ""),
                                           {"pct": round(100 * e["completed"] / e["total"], 1),
                                            "done_gb": round(e["completed"] / 1e9, 2),
                                            "total_gb": round(e["total"] / 1e9, 2)}))
                    ollama.pull(name, _prog)
                    ev(VerifyEvent("pull", name, "downloaded",
                                   {"pct": 100.0, "status": "done"}))
                ev(VerifyEvent("load", name, f"loading ctx={m.ctx:,} …"))
                num_gpu = None
                if m.offload < 1.0 and m.layers:
                    num_gpu = max(0, round(m.layers * m.offload))
                gpu_before = _gpu_used()
                ollama.load(name, num_ctx=m.ctx, num_gpu=num_gpu,
                            num_parallel=m.parallel,
                            keep_alive="10m" if keep_loaded else "2m",
                            timeout_s=600)
                time.sleep(0.8)
                loaded.append(name)
                did_load = True

            ps = {canon_name(p["name"]): p for p in ollama.ps()}
            psr = ps.get(cname)
            gpu_now = _gpu_used()
            # this model's own growth — against the state right before its
            # load, not the start of the run, or model #2 is billed for #1
            delta = {i: round(max(0.0, gpu_now[i] - gpu_before.get(i, 0)), 2)
                     for i in gpu_now} if did_load else {}
            ram_now = _ollama_rss_gb()
            # this model's own RAM footprint = RSS growth since last load;
            # other runners evicting between loads can push it negative —
            # floor at 0 (can't occupy negative memory)
            ram_delta = max(0.0, round(ram_now - last_ram, 2)) \
                if did_load else None
            last_ram = ram_now
            if psr:
                ps_vram = psr.get("size_vram", 0) / 1024**3
                actual_total = psr.get("size", 0) / 1024**3
                # nvidia-smi delta is ground truth — ollama's size_vram
                # under-reports on multi-blob archs (gemma4 reports only
                # the ~0.3 GiB draft model while real use is ~3 GiB).
                smi_vram = round(sum(delta.values()), 2)
                under = smi_vram > 0.3 and ps_vram < 0.6 * smi_vram
                actual_vram = smi_vram if under else ps_vram
                rec["actual"] = {
                    "size_gb": round(actual_total, 2),
                    "vram_gb": round(actual_vram, 2),
                    "vram_ps_gb": round(ps_vram, 2),
                    "cpu_gb": round(actual_total - ps_vram, 2),
                    "processor": psr.get("processor") or
                        ("100% GPU" if ps_vram >= actual_total - 0.05
                         else "split"),
                    "context_length": psr.get("context_length"),
                    "gpu_delta": delta,
                }
                if ram_delta is not None:
                    rec["actual"]["ram_gb"] = ram_delta
                    pred_ram = rec["predicted"].get("ram_gb")
                    if pred_ram and pred_ram > 0.2:
                        rec["ram_error_pct"] = round(
                            100 * (ram_delta - pred_ram) / pred_ram, 1)
                    if (rec["predicted"].get("ram_gb") or 0) - ram_delta > 2:
                        rec.setdefault("note",
                            "RAM prediction counts CPU-mapped buffer "
                            "reservations; RSS faults pages lazily — "
                            "resident grows with real inference")
                if under:
                    under_note = ("ollama ps under-reports VRAM for this "
                                  "arch — scored vs nvidia-smi Δ "
                                  f"{smi_vram:.1f} GiB")
                    rec["note"] = (rec["note"] + " · " + under_note
                                   if rec.get("note") else under_note)
                pred_vram = rec["predicted"].get("vram_gb")
                if pred_vram:
                    err = 100 * (actual_vram - pred_vram) / pred_vram
                    rec["error_pct"] = round(err, 1)
                ram_txt = (f" · ram {ram_delta:.1f} GiB"
                           if ram_delta is not None else "")
                ev(VerifyEvent("measure", name,
                               f"{actual_vram:.1f} GiB vram{ram_txt} "
                               f"({rec['actual']['processor']})",
                               rec["actual"]))
            else:
                rec["error"] = "model did not appear in ollama ps"
        except Exception as e:
            rec["error"] = str(e)[:300]
            ev(VerifyEvent("pull", name, "pull failed", {"status": "error"}))
            ev(VerifyEvent("error", name, str(e)[:200]))
        results["models"].append(rec)

    if not keep_loaded:
        for name in loaded:
            ev(VerifyEvent("load", name, "unloading"))
            ollama.unload(name)

    # accuracy summary
    scored = [r for r in results["models"] if r.get("error_pct") is not None]
    if scored:
        results["avg_abs_error_pct"] = round(
            sum(abs(r["error_pct"]) for r in scored) / len(scored), 1)
    ev(VerifyEvent("done", msg="verification complete", data=results))
    return results
