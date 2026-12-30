# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Runtime-provider registry — the extension point for non-ollama runtimes."""
from __future__ import annotations

import threading
import time

from .types import ProviderReport, RuntimeProvider


class RuntimeRegistry:
    """Fan out observation over independent providers and isolate failures."""

    def __init__(self, providers: list[RuntimeProvider], cache_ttl: float = 0.75):
        self.providers = providers
        self.cache_ttl = cache_ttl
        self._cache: tuple[float, dict] = (0.0, {})
        self._lock = threading.Lock()

    def snapshot(self, max_age: float | None = None) -> dict:
        ttl = self.cache_ttl if max_age is None else max_age
        now = time.monotonic()
        with self._lock:
            if self._cache[1] and now - self._cache[0] < ttl:
                return self._cache[1]
        instances = []
        reports = []
        for p in self.providers:
            try:
                rows = p.instances()
                instances.extend(rows)
                reports.append(ProviderReport(
                    name=p.name, up=True,
                    detail=f"{len(rows)} instance" + ("s" if len(rows) != 1 else ""),
                    instances=len(rows)))
            except Exception as e:
                reports.append(ProviderReport(
                    name=p.name, up=False, instances=0,
                    detail="unavailable", error=str(e)[:240]))
        snap = {
            "instances": [i.to_dict() for i in instances],
            "providers": [r.to_dict() for r in reports],
            "ts": time.time(),
        }
        with self._lock:
            self._cache = (time.monotonic(), snap)
        return snap
