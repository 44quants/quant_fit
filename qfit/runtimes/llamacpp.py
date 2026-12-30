# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""llama.cpp runtime adapter — discover and observe local llama-server processes.

The adapter is deliberately independent of ollama: it scans /proc, separates
ollama's private runners by parentage, measures CUDA memory per pid with
nvidia-smi, reads host memory from /proc, and optionally enriches the result
through llama-server's own HTTP endpoints.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx

from ..gguf import read_local_meta
from ..hw import runner_procs
from .proc import (PROC, is_ollama_runner, kib_to_gib, mapped_files,
                   memory_info, scan_processes)
from .speed import SpeedMeter
from .types import RuntimeInstance


def arg_value(args: list[str], *names: str, default: str = "") -> str:
    """Value of a CLI option in either '--opt value' or '--opt=value' form."""
    for i, a in enumerate(args):
        for n in names:
            if a == n and i + 1 < len(args):
                return args[i + 1]
            if a.startswith(n + "="):
                return a.split("=", 1)[1]
    return default


def arg_values(args: list[str], *names: str) -> list[str]:
    """All values of a repeatable CLI option in split or = form."""
    out = []
    for i, a in enumerate(args):
        for n in names:
            if a == n and i + 1 < len(args):
                out.append(args[i + 1])
            elif a.startswith(n + "="):
                out.append(a.split("=", 1)[1])
    return out


def flag_present(args: list[str], *names: str) -> bool:
    return any(a in names or any(a.startswith(n + "=") for n in names)
               for a in args)


def as_int(x, default: int = 0) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def int_arg(args: list[str], *names: str, default: int = 0) -> int:
    return as_int(arg_value(args, *names), default)


def format_params(n: int | float | None) -> str:
    if not n:
        return ""
    n = float(n)
    if n >= 1e9:
        return f"{n / 1e9:.1f}".rstrip("0").rstrip(".") + "B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    return str(int(n))


def connect_host(host: str) -> str:
    host = (host or "127.0.0.1").strip("[]")
    if host in ("0.0.0.0", "", "::"):
        return "127.0.0.1"
    return host


def hostport(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host and not host.startswith("[") \
        else f"{host}:{port}"


def file_parts(path: str) -> list[str]:
    """All files of a model: name-00001-of-00004.gguf stands for four."""
    m = re.fullmatch(r"(.*-)\d{5}(-of-(\d{5})\.gguf)", path)
    if not m:
        return [path]
    return [f"{m[1]}{i:05d}{m[2]}" for i in range(1, int(m[3]) + 1)]


def size_gib(paths: list[str]) -> float:
    total = 0
    for p in paths:
        try:
            total += os.path.getsize(p)
        except OSError:
            pass
    return total / 1024 ** 3


class LlamaCppProvider:
    name = "llama.cpp"

    def __init__(self, probe_timeout: float = 0.8):
        self._http = httpx.Client(
            timeout=httpx.Timeout(probe_timeout, connect=0.35),
            follow_redirects=False)
        self._meta_cache: dict[str, tuple[float, int, dict]] = {}
        self._speed = SpeedMeter()

    def _servers(self) -> list[dict]:
        out = []
        for p in scan_processes():
            exe_base = os.path.basename(p.get("exe") or "")
            cmd_base = os.path.basename((p.get("cmdline") or [""])[0])
            if "llama-server" not in {p.get("comm"), exe_base, cmd_base}:
                continue
            if is_ollama_runner(p["pid"]):
                continue
            out.append(p)
        return out

    def _gguf_meta(self, path: str) -> dict:
        if not path.endswith(".gguf") or not path.startswith("/") or not Path(path).exists():
            return {}
        try:
            st = os.stat(path)
        except OSError:
            return {}
        hit = self._meta_cache.get(path)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
        try:
            meta = read_local_meta(path)
        except Exception:
            meta = {}
        self._meta_cache[path] = (st.st_mtime, st.st_size, meta)
        if len(self._meta_cache) > 32:
            oldest = sorted(self._meta_cache, key=lambda k: self._meta_cache[k][0])[:8]
            for k in oldest:
                self._meta_cache.pop(k, None)
        return meta

    def _get_json(self, url: str, headers: dict | None = None) -> tuple[int, Any]:
        try:
            r = self._http.get(url, headers=headers or {})
            if r.status_code == 404:
                return 404, None
            try:
                return r.status_code, r.json()
            except ValueError:
                return r.status_code, None
        except httpx.HTTPError:
            return 0, None

    def _get_text(self, url: str, api_key: str = "") -> str:
        try:
            r = self._http.get(url, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
            return r.text if r.status_code == 200 else ""
        except httpx.HTTPError:
            return ""

    def _probe(self, base: str, api_key: str = "") -> dict:
        """Small, non-sensitive slice of llama-server's HTTP state."""
        out = {"health_status": 0, "health": None, "props": None,
               "models": None, "slots": None}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        code, health = self._get_json(base + "/health", headers)
        out["health_status"] = code
        out["health"] = health
        for key, path in (("props", "/props"), ("models", "/v1/models"),
                          ("slots", "/slots")):
            c, data = self._get_json(base + path, headers)
            if c == 200:
                out[key] = data
        return out

    def _files(self, args: list[str], model_path: str, pid: int) -> list[str]:
        """The files this server loads: model (all parts), projector, draft model."""
        found = [model_path, *arg_values(args, "--mmproj", "-mm"),
                 *arg_values(args, "--model-draft", "-md")]
        try:
            cwd = os.readlink(PROC / str(pid) / "cwd")
        except OSError:
            cwd = "/"
        return [os.path.join(cwd, f) for p in found if p for f in file_parts(p)]

    def _on_disk(self, p: dict, files: list[str], file_gib: float, vram: float,
                 probe: dict) -> tuple[dict[str, float] | None, bool]:
        """({part: GiB} the server reads from disk when needed, is it an estimate).

        llama.cpp keeps one range mapped, from the first to the last tensor that
        stays off the GPU. With tensors picked by a rule, GPU tensors can lie in
        between; what can't fit beside the VRAM in use is taken out again.
        """
        m = mapped_files(p["pid"], set(files))
        if m is None:
            return None, False
        mapped = kib_to_gib(m["size_kib"])
        left = mapped - kib_to_gib(m["rss_kib"])
        both = mapped + vram - file_gib
        if both > vram / 4:              # more than KV cache and buffers explain
            return {"weights": max(0.0, left - both)}, True
        return {"weights": left}, False

    def _live(self, pid: int, slots: list) -> dict:
        """What the server is doing right now: phase, tok/s, tokens in context."""
        return self._speed.read(pid, slots)

    def _instance(self, p: dict, gpu_rows: list[dict]) -> RuntimeInstance:
        args = p.get("cmdline") or []
        pid = p["pid"]
        host = arg_value(args, "--host", default="127.0.0.1") or "127.0.0.1"
        port = int_arg(args, "--port", default=8080) or 8080
        prefix = arg_value(args, "--api-prefix").strip("/")
        chost = connect_host(host)
        base = f"http://{hostport(chost, port)}" + (f"/{prefix}" if prefix else "")
        # --api-key is visible in the command line already; use it only for
        # these local probes and never copy it into the instance payload.
        probe = self._probe(base, arg_value(args, "--api-key"))
        props = probe.get("props") or {}
        models = probe.get("models") or {}
        slots = probe.get("slots") or []
        if not isinstance(props, dict):
            props = {}
        if not isinstance(models, dict):
            models = {}
        if not isinstance(slots, list):
            slots = []

        model_path = (props.get("model_path")
                      or arg_value(args, "--model", "-m"))
        hf_repo = arg_value(args, "--hf-repo", "-hf", "-hfr")
        alias = (props.get("model_alias")
                 or arg_value(args, "--alias", "-a").split(",")[0].strip())
        data = models.get("data") if isinstance(models, dict) else None
        oai = data[0] if isinstance(data, list) and data else {}
        oai_meta = oai.get("meta") if isinstance(oai, dict) else None
        if not isinstance(oai_meta, dict):
            oai_meta = {}
        if not alias:
            alias = oai.get("id") or ""
        if not alias and hf_repo:
            alias = hf_repo.split(":", 1)[0].rsplit("/", 1)[-1]
        if not alias and model_path:
            alias = Path(model_path).name
            if alias.lower().endswith((".gguf", ".basalt")):
                alias = alias.rsplit(".", 1)[0]
        name = alias or f"pid {pid}"

        gg = self._gguf_meta(model_path)
        arch = gg.get("general.architecture") or ""
        nparams = as_int(oai_meta.get("n_params")
                         or gg.get("general.parameter_count") or 0)
        quant = (oai_meta.get("ftype") or props.get("model_ftype") or "")
        ctx = 0
        if slots:
            ctx = max((as_int(s.get("n_ctx") or 0) for s in slots if isinstance(s, dict)),
                      default=0)
        if not ctx:
            ctx = as_int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
        if not ctx:
            ctx = int_arg(args, "--ctx-size", "-c", "--max-context")
        total_slots = as_int(props.get("total_slots") or len(slots)
                             or int_arg(args, "--parallel", "-np") or 0)
        processing = sum(1 for s in slots
                         if isinstance(s, dict) and s.get("is_processing"))

        hc = probe.get("health_status") or 0
        if p.get("state") == "Z":
            status, detail = "stopping", "zombie process — waiting for the parent to reap it"
        elif hc == 200:
            status, detail = "ready", ""
        elif hc == 503:
            status, detail = "loading", "model still loading"
        elif hc == 0:
            status, detail = "loading", "process is up; API is not answering yet"
        else:
            status, detail = "unreachable", f"health HTTP {hc}"
        if props.get("is_sleeping") and status == "ready":
            detail = "sleeping on idle"

        rows = [r for r in gpu_rows if r["pid"] == pid]
        per_gpu: dict[int, float] = {}
        for r in rows:
            per_gpu[r["index"]] = per_gpu.get(r["index"], 0.0) + r["gib"]
        vram = sum(per_gpu.values())
        mem = memory_info(pid)
        rss = kib_to_gib(mem["rss_kib"])
        ram = kib_to_gib(mem["pss_kib"] or mem["rss_kib"])
        total = vram + ram
        files = self._files(args, model_path, pid)
        file_gib = size_gib(files)
        parts, est = self._on_disk(p, files, file_gib, vram, probe) \
            if file_gib and status == "ready" else (None, False)

        tensor_rules = arg_values(args, "--override-tensor", "-ot")
        cpu_tensors = [t for t in tensor_rules
                       if t.rsplit("=", 1)[-1].strip().lower() == "cpu"]
        cmoe = (flag_present(args, "-cmoe", "--cpu-moe")
                or any(any(tok in t.lower() for tok in
                           ("expert", "moe", "per_layer_token_embd"))
                       for t in cpu_tensors))
        if vram > 0:
            processor = "GPU + CPU experts" if cmoe else "GPU"
        else:
            processor = "CPU" if status == "ready" else "loading"
        endpoint = base
        key_src = f"{name}@{port}"
        meta = {
            "host": host, "port": port,
            "total_slots": total_slots,
            "api_prefix": prefix,
            "fit": arg_value(args, "--fit"),
            "n_gpu_layers": arg_value(args, "--gpu-layers", "--n-gpu-layers", "-ngl"),
            "cpu_moe": cmoe,
            "cpu_tensors": cpu_tensors[:6],
            "moe_cache_fit": flag_present(args, "--moe-cache-fit"),
            "load_mode": arg_value(args, "--load-mode"),
            "lazy_mode": arg_value(args, "--lazy-mode"),
            "cache_type_k": arg_value(args, "--cache-type-k", "-ctk"),
            "cache_type_v": arg_value(args, "--cache-type-v", "-ctv"),
            "model_size_bytes": as_int(oai_meta.get("size") or 0),
            "gguf_size_label": gg.get("general.size_label") or "",
            "build_info": props.get("build_info") or "",
            "sleeping": bool(props.get("is_sleeping")),
            "cmd_ctx": int_arg(args, "--ctx-size", "-c", "--max-context"),
            **self._live(pid, slots),
            "cmd_parallel": int_arg(args, "--parallel", "-np"),
        }
        return RuntimeInstance(
            key=f"{self.name}:{key_src}",
            provider=self.name,
            name=name,
            status=status,
            size_gb=total,
            vram_gb=vram,
            ram_gb=ram,
            ram_rss_gb=rss,
            vram_meas_gb=vram if rows else None,
            vram_per_gpu=per_gpu,
            file_gb=file_gib,
            disk_gb=None if parts is None else sum(parts.values()),
            disk_parts=parts or {},
            disk_est=est,
            context_length=ctx,
            total_slots=total_slots,
            processing=processing,
            processor=processor,
            endpoint=endpoint,
            pid=pid,
            pids=[pid],
            model_path=model_path,
            quant=quant,
            param_size=format_params(nparams),
            arch=arch,
            family=arch,
            can_unload=False,
            detail=detail,
            meta=meta,
        )

    def instances(self) -> list[RuntimeInstance]:
        rows = runner_procs()
        out = []
        for p in self._servers():
            try:
                out.append(self._instance(p, rows))
            except Exception as e:
                out.append(RuntimeInstance(
                    key=f"{self.name}:pid{p['pid']}", provider=self.name,
                    name=f"{self.name} pid {p['pid']}", status="unreachable",
                    pid=p["pid"], pids=[p["pid"]], can_unload=False,
                    detail=f"probe failed: {str(e)[:160]}"))
        return out
