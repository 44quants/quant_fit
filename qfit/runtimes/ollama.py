# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ollama runtime adapter — observe resident models through /api/ps."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Callable

import httpx

from .. import gguf
from ..hw import runner_procs
from ..ollama import OllamaClient, canon_name
from .proc import cmdline, is_ollama_runner, kib_to_gib, memory_info
from .speed import SpeedMeter
from .types import RuntimeInstance

GiB = 1024 ** 3
# libraries the runner maps (CUDA, ggml): file pages in RAM that are not weights.
# Measured 0.23 GiB with 0.4 MB of a model resident.
RUNNER_LIBS_GIB = 0.23
DISK_NOISE_GIB = 0.15       # below this the estimate can't tell it from zero


def weights_on_disk(arch: dict, gpu_frac: float, rss_file_gib: float) -> float:
    """GiB of weights a runner reads from disk when needed.

    The runner belongs to another user, so its maps are not readable. What it
    maps is known though: the CPU-side tables plus the layers that didn't go to
    a GPU. RssFile says how much of that is in RAM.
    """
    table = float(arch.get("cpu_weights_gb") or 0)
    layers = max(0.0, float(arch.get("weights_gb") or 0) - table) * (1 - min(1.0, gpu_frac))
    left = table + layers - max(0.0, rss_file_gib - RUNNER_LIBS_GIB)
    return left if left > DISK_NOISE_GIB else 0.0


def expired(expires_at: str | None, now: float | None = None) -> bool:
    """Ollama marks a stopping runner by leaving expires_at in the past."""
    if not expires_at:
        return False
    try:
        dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
        ts = dt.timestamp()
    except (ValueError, OverflowError):
        return False
    return ts <= (now if now is not None else time.time())


def _value(x):
    return x() if callable(x) else x


class OllamaRuntimeProvider:
    name = "ollama"

    def __init__(self, client: OllamaClient,
                 models_dir: str | Callable[[], str] = "",
                 arch_lookup: Callable[[str], dict] | None = None,
                 env_lookup: Callable[[], dict[str, str]] | None = None):
        self.client = client
        self.models_dir = models_dir
        self.arch_lookup = arch_lookup
        self.env_lookup = env_lookup
        self._speed = SpeedMeter()
        self._http = httpx.Client(timeout=httpx.Timeout(0.5, connect=0.2))

    def _live(self, pids: list[int]) -> dict:
        """phase and tok/s, asked from the runner itself: ollama's API has
        neither. Runners that are no llama-server just don't answer."""
        for pid in pids:
            args = cmdline(pid)
            port = next((b for a, b in zip(args, args[1:]) if a == "--port"), "")
            if not port.isdigit():
                continue
            try:
                r = self._http.get(f"http://127.0.0.1:{port}/slots")
                if r.status_code == 200 and (now := self._speed.read(pid, r.json())):
                    return now
            except (httpx.HTTPError, ValueError):
                pass
        return {}

    def runner_rows(self, rows: list[dict] | None = None) -> list[dict]:
        """nvidia-smi rows owned by ollama — never foreign llama-server copies."""
        rows = runner_procs() if rows is None else rows
        return [r for r in rows if is_ollama_runner(r["pid"])]

    def _blob2name(self, ps: list[dict]) -> dict[str, str]:
        models_dir = _value(self.models_dir)
        blob2name: dict[str, str] = {}
        for p in ps:
            name = p.get("name") or ""
            base, _, tag = name.partition(":")
            layers = gguf.local_manifest_layers(base, tag or "latest", models_dir)
            pick = ([l for l in layers if "model" in l.get("mediaType", "")] or layers)
            if pick:
                dig = max(pick, key=lambda l: l.get("size", 0)).get("digest", "")
                if dig:
                    blob2name[dig.replace(":", "-")] = canon_name(name)
        return blob2name

    @staticmethod
    def _shares(ps: list[dict]) -> dict[str, float]:
        ps_tot = sum((p.get("size_vram") or 0) for p in ps) or 1
        return {canon_name(p.get("name") or ""):
                (p.get("size_vram") or 0) / ps_tot for p in ps}

    def runner_by_model(self, ps: list[dict],
                        rows: list[dict] | None = None) -> dict[str, dict[int, float]]:
        """canon_name → {gpu_idx: measured GiB}, exact where possible.

        Runner cmdline --model blobs map exactly to manifests; unmapped
        ollama rows fall back to a proportional split. Foreign llama.cpp
        servers are filtered out before attribution — they can even point
        at the same GGUF blob, so the blob alone is not an ownership proof.
        """
        rows = self.runner_rows(rows)
        if not rows:
            return {}
        blob2name = self._blob2name(ps)
        shares = self._shares(ps)
        out: dict[str, dict[int, float]] = {n: {} for n in shares}
        mapped: set[str] = set()
        pending: list[dict] = []
        for r in rows:
            n = blob2name.get(r["blob"])
            if n in shares:
                out[n][r["index"]] = out[n].get(r["index"], 0) + r["gib"]
                mapped.add(n)
            elif n is None:
                pending.append(r)
        rest = {n: w for n, w in shares.items() if n not in mapped}
        rest_tot = sum(rest.values())
        if rest_tot > 0:
            rest = {n: w / rest_tot for n, w in rest.items()}
        for r in pending:
            for tn, w in rest.items():
                out[tn][r["index"]] = out[tn].get(r["index"], 0) + r["gib"] * w
        return out

    def runner_memory_by_model(self, ps: list[dict],
                               rows: list[dict] | None = None) -> dict[str, dict]:
        """canon_name → measured host memory/pids for ollama runner processes.

        nvidia-smi gives one row per (pid, GPU); host memory is per pid, so
        deduplicate before reading /proc. Unknown-blob pids are spread by the
        same proportional fallback as VRAM (without inventing a pid owner).
        """
        rows = self.runner_rows(rows)
        if not rows:
            return {}
        blob2name = self._blob2name(ps)
        shares = self._shares(ps)
        out = {n: {"rss": 0.0, "pss": 0.0, "file": 0.0, "pids": set()} for n in shares}
        uniq = {}
        for r in rows:
            uniq.setdefault(r["pid"], r.get("blob", ""))
        meminfo = {pid: memory_info(pid) for pid in uniq}
        mapped: set[str] = set()
        pending: list[tuple[int, float, float]] = []
        for pid, blob in uniq.items():
            n = blob2name.get(blob)
            mem = meminfo[pid]
            rss = kib_to_gib(mem["rss_kib"])
            pss = kib_to_gib(mem["pss_kib"] or mem["rss_kib"])
            if n in shares:
                out[n]["rss"] += rss
                out[n]["pss"] += pss
                out[n]["file"] += kib_to_gib(mem.get("file_kib", 0.0))
                out[n]["pids"].add(pid)
                mapped.add(n)
            elif n is None:
                pending.append((pid, rss, pss))
        rest = {n: w for n, w in shares.items() if n not in mapped}
        rest_tot = sum(rest.values())
        if rest_tot > 0:
            rest = {n: w / rest_tot for n, w in rest.items()}
            for _pid, rss, pss in pending:
                for n, w in rest.items():
                    out[n]["rss"] += rss * w
                    out[n]["pss"] += pss * w
        return out

    def instances(self) -> list[RuntimeInstance]:
        ps = self.client.ps()
        rows = runner_procs()
        by_model = self.runner_by_model(ps, rows)
        mem_by_model = self.runner_memory_by_model(ps, rows)
        env = self.env_lookup() if self.env_lookup else {}
        env_cap = int(env.get("OLLAMA_CONTEXT_LENGTH") or 0)
        out = []
        for p in ps:
            name = p.get("name") or ""
            cn = canon_name(name)
            size, vram = p.get("size") or 0, p.get("size_vram") or 0
            size_gib = size / GiB
            vram_gib = vram / GiB
            proc = p.get("processor")
            if proc is None and size:
                frac = vram / size
                proc = ("GPU" if frac >= 0.999 else "CPU" if frac <= 0.001
                        else f"{round(frac * 100)}% GPU")
            meas = by_model.get(cn) or {}
            ctx = p.get("context_length") or 0
            tag, a = "", {}
            if self.arch_lookup:
                try:
                    a = self.arch_lookup(name) or {}
                except Exception:
                    a = {}
            native, mf = a.get("ctx_native") or 0, a.get("ctx_modelfile") or 0
            if ctx:
                if native and ctx == native:
                    tag = "native"
                elif env_cap and ctx == env_cap:
                    tag = "env"
                elif mf and ctx == mf:
                    tag = "modelfile"
                elif ctx == 4096 and not env_cap and not mf:
                    tag = "default"
                else:
                    tag = "explicit"
            stopping = expired(p.get("expires_at"))
            meas_tot = sum(meas.values()) if meas else None
            ram_alloc_gib = max(0.0, size_gib - vram_gib)
            rmem = mem_by_model.get(cn) or {}
            ram_live_gib = max(ram_alloc_gib, rmem.get("rss", 0.0))
            pids = sorted(rmem.get("pids") or [])
            base, _, mtag = name.partition(":")
            file_gib = sum(l.get("size", 0) for l in gguf.local_manifest_layers(
                base, mtag or "latest", _value(self.models_dir))) / GiB
            disk = weights_on_disk(a, vram / size, rmem["file"]) \
                if pids and size and a.get("weights_gb") else None
            out.append(RuntimeInstance(
                key=cn,
                provider=self.name,
                name=name,
                status="stopping" if stopping else "ready",
                size_gb=size_gib,
                vram_gb=vram_gib,
                ram_gb=ram_live_gib,
                ram_rss_gb=rmem.get("rss", 0.0),
                ram_alloc_gb=ram_alloc_gib,
                vram_meas_gb=meas_tot,
                vram_per_gpu=meas,
                file_gb=file_gib,
                disk_gb=disk,
                disk_est=True,
                context_length=ctx,
                ctx_tag=tag,
                ctx_native=native,
                processor=proc or "",
                expires_at=p.get("expires_at"),
                endpoint=self.client.base_url,
                pid=pids[0] if pids else None,
                pids=pids,
                quant=(p.get("details") or {}).get("quantization_level", ""),
                param_size=(p.get("details") or {}).get("parameter_size", ""),
                family=(p.get("details") or {}).get("family", ""),
                can_unload=not stopping,
                detail=(p.get("runner") or ""),
                meta={"digest": p.get("digest", ""), "model": p.get("model", ""),
                      "ram_pss_gb": round(rmem.get("pss", 0.0), 3),
                      **self._live(pids)},
            ))
        return out
