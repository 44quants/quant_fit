# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Basalt runtime adapter — observe local Basalt servers.

Basalt speaks llama-server's HTTP API, so reading the state is shared with
that adapter. The processes differ: a Python front end (`-m serve.server`)
owns the address, and its child `basalt --serve` owns the GPU memory and the
locked RAM. The front end can be up with no model loaded; then it is listed
as loading or as idle, with the little memory it uses itself.

The model file is far bigger than the memory: the n-gram table and the experts
that fit neither card nor RAM are read from it with O_DIRECT, so nothing in
/proc shows them. The file's section table and the server's /metrics do.
"""
from __future__ import annotations

import json
import os
import re
import struct

from .llamacpp import LlamaCppProvider, arg_value, as_int, flag_present
from .proc import scan_processes
from .types import RuntimeInstance


def is_engine(p: dict) -> bool:
    args = p.get("cmdline") or [""]
    return "basalt" in {p.get("comm"), os.path.basename(args[0])} \
        and flag_present(args, "--serve")


def is_front_end(p: dict) -> bool:
    args = p.get("cmdline") or []
    return "serve.server" in args and flag_present(args, "--engine-bin")


def quant_label(model_path: str) -> str:
    """Basalt files carry their quantization in the name: …-1.750bpw-…"""
    m = re.search(r"(\d+(?:\.\d+)?)bpw", model_path)
    return f"{float(m.group(1)):g}-bit" if m else ""


NGRAM_TENSOR = "per_layer_token_embd.weight"


def read_pack(path: str) -> dict[str, int]:
    """Bytes of the experts and of the n-gram table, plus the count of further
    parts, from a .basalt header (basalt: include/basalt/core/model_format.hpp)."""
    with open(path, "rb") as f:
        head = f.read(64 << 10)
        if head[:8] != b"BASALTMF":
            return {}
        n, parts = struct.unpack_from("<I", head, 12)[0], head[25]
        rows = {}
        for i in range(n):
            at = 64 + 128 * i
            rows[head[at:at + 64].rstrip(b"\0").decode("utf-8", "replace")] = \
                struct.unpack_from("<QQ", head, at + 64)
        table = rows.get("engram", (0, 0))[1]
        if not table and "meta" in rows:         # other models keep it among the plain tensors
            f.seek(rows["meta"][0])
            tensors = json.loads(f.read(rows["meta"][1])).get("tensors") or {}
            table = as_int((tensors.get(NGRAM_TENSOR) or {}).get("bytes"))
    return {"experts": rows.get("experts", (0, 0))[1], "ngram": table, "parts": parts}


def metric(text: str, name: str) -> float | None:
    """Sum of one Prometheus gauge over its label sets."""
    got = re.findall(rf"^{name}(?:\{{[^\n]*\}})? ([\d.eE+-]+)", text, re.M)
    return sum(map(float, got)) if got else None


class BasaltProvider(LlamaCppProvider):
    name = "basalt"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._packs: dict[str, tuple[float, dict]] = {}

    def _pack(self, path: str) -> dict:
        """read_pack, once per file."""
        try:
            mtime = os.stat(path).st_mtime
            if self._packs.get(path, (0,))[0] != mtime:
                self._packs[path] = (mtime, read_pack(path))
            return self._packs[path][1]
        except (OSError, ValueError, struct.error, AttributeError):
            return {}

    def _probe(self, base: str, api_key: str = "") -> dict:
        out = super()._probe(base, api_key)
        if out["health_status"] == 200:
            out["metrics"] = self._get_text(base + "/metrics?format=prometheus", api_key)
        return out

    def _files(self, args: list[str], model_path: str, pid: int) -> list[str]:
        files = super()._files(args, model_path, pid)
        more = self._pack(files[0]).get("parts", 0) if files else 0
        m = re.fullmatch(r"(.*-)01(\.basalt)", files[0]) if more else None
        return files + [f"{m[1]}{i:02d}{m[2]}" for i in range(2, more + 2)] if m else files

    def _on_disk(self, p, files, file_gib, vram, probe):
        pack = self._pack(files[0])
        text = probe.get("metrics") or ""
        total = metric(text, "basalt_experts")
        if not pack or not text or p.get("front_pid") == p["pid"]:
            return None, False
        parts = {}
        # "ram" loads the table; the default reads its rows from the file
        if pack["ngram"] and arg_value(p.get("engine_cmdline") or [], "--ple-io") != "ram":
            parts["n-gram table"] = pack["ngram"] / 1024 ** 3
        # the server's own byte count takes every expert at the size of the largest
        # one (87 % too much, measured); the share of the section is within 10 %
        spilled = metric(text, "basalt_experts_spilled") or 0
        if spilled and total:
            parts["experts"] = pack["experts"] * spilled / total / 1024 ** 3
        return parts, bool(spilled)

    def _servers(self) -> list[dict]:
        procs = scan_processes()
        # from "serve.server" on: the -m before it is Python's, not a model
        fronts = {p["pid"]: {**p, "cmdline": p["cmdline"][p["cmdline"].index("serve.server"):]}
                  for p in procs if is_front_end(p)}
        out = []
        for e in (p for p in procs if is_engine(p)):
            front = fronts.pop(e["ppid"], None)
            # the address is in the front end's arguments, the memory in the engine
            e = {**e, "engine_cmdline": e["cmdline"]}
            out.append({**e, "cmdline": front["cmdline"], "front_pid": front["pid"]}
                       if front else e)
        return out + [{**p, "front_pid": p["pid"]} for p in fronts.values()]

    def _instance(self, p: dict, gpu_rows: list[dict]) -> RuntimeInstance:
        row = super()._instance(p, gpu_rows)
        front = p.get("front_pid")
        if front and front != p["pid"]:
            row.pids = [front, p["pid"]]
        row.quant = row.quant or quant_label(row.model_path)
        # experts that fit neither card are computed from RAM or read from disk
        row.meta["cpu_moe"] = True
        if row.vram_gb > 0:
            row.processor = "GPU + CPU experts"
        elif front == p["pid"] and row.status == "ready":
            row.processor, row.detail = "—", "no model loaded"
        return row

    def _live(self, pid: int, slots: list) -> dict:
        busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")]
        if not busy:
            return {}
        s = busy[0]
        return {"tok_s": round(sum(float(x.get("tok_s") or 0) for x in busy), 1),
                "ctx_used": as_int(s.get("ctx_used")),
                "phase": str(s.get("request_state") or s.get("state") or "")}
