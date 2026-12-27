"""Basalt runtime adapter — observe local Basalt servers.

Basalt speaks llama-server's HTTP API, so reading the state is shared with
that adapter. The processes differ: a Python front end (`-m serve.server`)
owns the address, and its child `basalt --serve` owns the GPU memory and the
locked RAM. The front end can be up with no model loaded; then it is listed
as loading or as idle, with the little memory it uses itself.
"""
from __future__ import annotations

import os
import re

from .llamacpp import LlamaCppProvider, as_int, flag_present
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


class BasaltProvider(LlamaCppProvider):
    name = "basalt"

    def _servers(self) -> list[dict]:
        procs = scan_processes()
        # from "serve.server" on: the -m before it is Python's, not a model
        fronts = {p["pid"]: {**p, "cmdline": p["cmdline"][p["cmdline"].index("serve.server"):]}
                  for p in procs if is_front_end(p)}
        out = []
        for e in (p for p in procs if is_engine(p)):
            front = fronts.pop(e["ppid"], None)
            # the address is in the front end's arguments, the memory in the engine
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

    def _live(self, slots: list) -> dict:
        busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")]
        if not busy:
            return {}
        s = busy[0]
        return {"tok_s": round(sum(float(x.get("tok_s") or 0) for x in busy), 1),
                "ctx_used": as_int(s.get("ctx_used")),
                "phase": str(s.get("request_state") or s.get("state") or "")}
