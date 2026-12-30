# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runtime-neutral model residency types.

A runtime provider reports what is actually loaded right now. Planning and
pulling remain ollama-specific; this layer is only about observing running
inference servers, no matter which program owns the memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class RuntimeInstance:
    """One model server instance, normalised across inference runtimes.

    Memory units are GiB despite the historic `_gb` suffix used by the UI.
    `size_gb` is the runtime-reported resident footprint when one exists
    (ollama ps), otherwise measured VRAM + host RAM; it is not the size of
    the model file on disk.
    """
    key: str                       # stable, collision-free UI/segment identity
    provider: str                  # ollama | llama.cpp | basalt
    name: str                      # human-facing model/server name
    status: str = "ready"          # ready | loading | stopping | unreachable
    size_gb: float = 0.0
    vram_gb: float = 0.0
    ram_gb: float = 0.0            # host memory footprint used for LIVE occupancy
    ram_rss_gb: float = 0.0        # plain resident-set size, when measurable
    ram_alloc_gb: float = 0.0      # runtime-reported host allocation/reservation
    vram_meas_gb: float | None = None
    file_gb: float = 0.0           # the model's files on disk, 0 = unknown
    disk_gb: float | None = None   # weights neither in VRAM nor RAM, read from disk when needed; None = unknown
    disk_parts: dict[str, float] = field(default_factory=dict)   # what disk_gb is made of, when known
    disk_est: bool = False         # disk_gb is derived, not read from the process
    vram_per_gpu: dict[int, float] = field(default_factory=dict)
    context_length: int = 0
    ctx_tag: str = ""
    ctx_native: int = 0
    total_slots: int = 0
    processing: int = 0            # busy generation slots, when reported
    processor: str = ""
    expires_at: str | None = None
    endpoint: str = ""
    pid: int | None = None
    pids: list[int] = field(default_factory=list)
    model_path: str = ""
    quant: str = ""
    param_size: str = ""
    arch: str = ""
    family: str = ""
    can_unload: bool = False
    detail: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def r(x: float | None, nd: int = 2) -> float | None:
            return round(x, nd) if x is not None else None
        return {
            "key": self.key,
            "provider": self.provider,
            "name": self.name,
            "status": self.status,
            "stopping": self.status == "stopping",
            "size_gb": r(self.size_gb),
            "vram_gb": r(self.vram_gb),
            "ram_gb": r(self.ram_gb),
            "ram_rss_gb": r(self.ram_rss_gb),
            "ram_alloc_gb": r(self.ram_alloc_gb),
            "vram_meas_gb": r(self.vram_meas_gb),
            "file_gb": r(self.file_gb),
            "disk_gb": r(self.disk_gb),
            "disk_parts": {k: round(v, 2) for k, v in self.disk_parts.items()},
            "disk_est": self.disk_est,
            "vram_per_gpu": {str(k): round(v, 3)
                             for k, v in self.vram_per_gpu.items()},
            "context_length": self.context_length,
            "ctx_tag": self.ctx_tag,
            "ctx_native": self.ctx_native,
            "total_slots": self.total_slots,
            "processing": self.processing,
            "processor": self.processor,
            "expires_at": self.expires_at,
            "endpoint": self.endpoint,
            "pid": self.pid,
            "pids": self.pids,
            "model_path": self.model_path,
            "quant": self.quant,
            "param_size": self.param_size,
            "arch": self.arch,
            "family": self.family,
            "can_unload": self.can_unload,
            "detail": self.detail,
            "meta": self.meta,
        }


@dataclass
class ProviderReport:
    name: str
    up: bool
    detail: str = ""
    instances: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "up": self.up, "detail": self.detail,
                "instances": self.instances, "error": self.error}


class RuntimeProvider(Protocol):
    """Observation-only runtime adapter interface."""

    name: str

    def instances(self) -> list[RuntimeInstance]:
        """Return currently visible model-server instances."""
        ...
