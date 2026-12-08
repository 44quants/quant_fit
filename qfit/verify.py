"""Verify predictions against reality — actually load the models in ollama,
read back `ollama ps` + nvidia-smi deltas, and score the prediction."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .hw import detect_gpus
from .ollama import OllamaClient, registry_name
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


def verify(models: list[ModelReq], predictions: dict[str, dict],
           ollama: OllamaClient,
           event: Callable[[VerifyEvent], None] | None = None,
           keep_loaded: bool = False,
           pull_missing: bool = True) -> dict:
    """Load each model for real; compare predicted vs actual residency."""
    ev = event or (lambda e: None)
    results: dict[str, Any] = {"models": [], "ts": time.time()}

    base_gpu = _gpu_used()
    ev(VerifyEvent("phase", msg="baseline snapshot", data={"gpu_used": base_gpu}))
    pre_ps = {m["name"]: m for m in ollama.ps()}

    loaded: list[str] = []
    for m in models:
        name = m.name
        rec: dict[str, Any] = {"name": name, "ctx": m.ctx,
                               "kv_type": m.kv_type,
                               "predicted": predictions.get(name, {})}
        try:
            if name not in pre_ps:
                if not m.downloaded:
                    if not pull_missing:
                        rec["error"] = "model not pulled"
                        results["models"].append(rec)
                        continue
                    ev(VerifyEvent("pull", name, f"pulling {name}…"))
                    def _prog(e, _n=name):
                        if e.get("total") and e.get("completed"):
                            ev(VerifyEvent("pull", _n, e.get("status", ""),
                                           {"pct": round(100 * e["completed"] / e["total"], 1)}))
                    ollama.pull(name, _prog)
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

            ps = {p["name"]: p for p in ollama.ps()}
            psr = ps.get(name) or ps.get(registry_name(name))
            gpu_now = _gpu_used()
            delta = {i: round(gpu_now.get(i, 0) - base_gpu.get(i, 0), 2)
                     for i in gpu_now}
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
                if under:
                    rec["note"] = ("ollama ps under-reports VRAM for this "
                                   "arch — scored vs nvidia-smi Δ "
                                   f"{smi_vram:.1f} GiB")
                pred_vram = rec["predicted"].get("vram_gb")
                if pred_vram:
                    err = 100 * (actual_vram - pred_vram) / pred_vram
                    rec["error_pct"] = round(err, 1)
                ev(VerifyEvent("measure", name,
                               f"{actual_vram:.1f} GiB vram "
                               f"({rec['actual']['processor']})",
                               rec["actual"]))
            else:
                rec["error"] = "model did not appear in ollama ps"
        except Exception as e:
            rec["error"] = str(e)[:300]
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
