# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tokens per second right now, from llama-server's /slots.

llama-server (ollama's runner is one too) reports how many tokens a slot has
read and written, not how fast. The difference between two looks is the speed.
"""
from __future__ import annotations

import threading
import time
from collections import deque

WINDOW_S = 8.0       # older looks say nothing about the present moment
MIN_SPAN_S = 0.4     # two looks closer than this are mostly noise


def _int(x) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return 0


class SpeedMeter:
    """Remembers the last looks at each slot of each server."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._seen: dict[tuple, deque] = {}
        self._lock = threading.Lock()

    def read(self, server, slots) -> dict:
        """{} when idle, else phase, tokens in context and, from the second
        look on, tok_s. `server` tells servers apart, e.g. a pid."""
        now = self._clock()
        rows, busy = [], [s for s in slots if isinstance(s, dict) and s.get("is_processing")] \
            if isinstance(slots, list) else []
        with self._lock:
            for s in busy:
                nxt = s.get("next_token")
                nxt = nxt[0] if isinstance(nxt, list) and nxt else nxt
                wrote = _int(nxt.get("n_decoded")) if isinstance(nxt, dict) else 0
                count = wrote or _int(s.get("n_prompt_tokens_processed"))
                key = (server, s.get("id"), s.get("id_task"), bool(wrote))
                looks = self._seen.setdefault(key, deque(maxlen=32))
                if looks and count < looks[-1][1]:
                    looks.clear()
                looks.append((now, count))
                while now - looks[0][0] > WINDOW_S:
                    looks.popleft()
                span = now - looks[0][0]
                rows.append((bool(wrote), (count - looks[0][1]) / span if span >= MIN_SPAN_S else None,
                             _int(s.get("n_prompt_tokens"))))
            for k in [k for k, v in self._seen.items() if now - v[-1][0] > WINDOW_S]:
                del self._seen[k]
        if not rows:
            return {}
        # one number for the server: what it writes, or reads when nobody writes yet
        writing = any(w for w, _, _ in rows)
        speeds = [v for w, v, _ in rows if w == writing and v is not None]
        out = {"phase": "writing" if writing else "reading the prompt"}
        if speeds:
            out["tok_s"] = round(sum(speeds), 1)
        if ctx := max(c for _, _, c in rows):
            out["ctx_used"] = ctx
        return out
