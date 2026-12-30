# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""QuantFit server — REST + SSE + static UI.

qfit serve → http://127.0.0.1:8401

Every endpoint needs the auth token (Bearer or qfit_token cookie) except
/api/health, /api/login, and static assets. `qfit token` prints it.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import threading
import time
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import (JSONResponse, RedirectResponse,
                               StreamingResponse)
from pydantic import BaseModel

from .webui import Assets, page
from . import __version__, ollama_config, registry, sizing
from .config import Config, ensure_token
from .db import DB
from .hw import Gpu, Hardware, detect, ollama_server_env, runner_vram
from .ollama import (OllamaClient, model_name_ok, registry_name, base_tag,
                     canon_name)
from .runtimes import (RuntimeRegistry, OllamaRuntimeProvider,
                       LlamaCppProvider, BasaltProvider)
from . import resolve, verify as verify_mod
from .verify import VerifyEvent



class PullBody(BaseModel):
    name: str


class ModelSpec(BaseModel):
    name: str
    ctx: int | None = None
    kv_type: str | None = None
    offload: float = 1.0
    parallel: int = 1
    iid: int | None = None          # loadout instance id (dup models allowed)
    size_gb: float | None = None
    size_gib: float | None = None


class PlanBody(BaseModel):
    models: list[ModelSpec]


class VerifyBody(BaseModel):
    models: list[ModelSpec]
    keep_loaded: bool = False
    pull_missing: bool = True


class LoadBody(BaseModel):
    ctx: int | None = None
    num_gpu: int | None = None
    num_parallel: int | None = None
    keep_alive: str | None = None     # None → ollama KEEP_ALIVE env


class LoadoutBody(BaseModel):
    spec: dict


class LoginBody(BaseModel):
    token: str


class Bus:
    """SSE fan-out — worker threads publish, async subscribers consume."""

    def __init__(self) -> None:
        self._subs: list[asyncio.Queue] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, ev: dict) -> None:
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._deliver, ev)

    def _deliver(self, ev: dict) -> None:
        for q in list(self._subs):
            if q.full():        # a stalled tab loses its oldest events, never
                q.get_nowait()  # memory and never the newest state
            q.put_nowait(ev)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self._subs:
            self._subs.remove(q)

    SHUTDOWN: dict = {"type": "__shutdown__"}

    def close(self) -> None:
        """Wake SSE subscribers so their request tasks end on shutdown."""
        for q in list(self._subs):
            if q.full():
                q.get_nowait()
            q.put_nowait(self.SHUTDOWN)


def _int(x: Any) -> int:
    try:
        return int(x or 0)
    except (TypeError, ValueError):
        return 0


class State:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.db = DB(cfg.db_path)
        self.ollama = OllamaClient(cfg.ollama_url)
        self.bus = Bus()
        self.pulls: dict[str, dict] = {}
        self.verify_job: dict = {"running": False}
        self._arch_cache: dict[str, tuple[float, dict]] = {}   # name → (ts, arch)
        self._tags_cache: tuple[float, list] = (0.0, [])
        self._hw: Hardware | None = None
        self._hw_ts = 0.0
        self._hw_lock = threading.Lock()
        self._occ: tuple[float, tuple[list, dict]] = (-1e9, ([], {}))
        self._occ_lock = threading.Lock()
        self.job_lock = threading.Lock()     # pulls + verify: check-then-start
        self.ollama_runtime = OllamaRuntimeProvider(
            self.ollama,
            models_dir=lambda: self.hw().ollama_models_dir,
            arch_lookup=lambda name: self.arch(name),
            env_lookup=lambda: ollama_server_env(self.cfg.ollama_conf))
        enabled = set(self.cfg.runtime_providers)
        providers = []
        if "ollama" in enabled:
            providers.append(self.ollama_runtime)
        if "llama.cpp" in enabled or "llamacpp" in enabled:
            providers.append(LlamaCppProvider())
        if "basalt" in enabled:
            providers.append(BasaltProvider())
        self.runtime_registry = RuntimeRegistry(providers)

    def hw(self, max_age: float = 10.0) -> Hardware:
        with self._hw_lock:
            if self._hw is None or time.monotonic() - self._hw_ts > max_age:
                self._hw = detect(self.cfg)
                self._hw_ts = time.monotonic()
            return self._hw

    def tags(self, max_age: float = 20.0) -> list[dict]:
        now = time.time()
        if now - self._tags_cache[0] > max_age:
            self._tags_cache = (now, self.ollama.list_models())
        return self._tags_cache[1]

    def tag_entry(self, name: str) -> dict | None:
        want = canon_name(name)
        try:
            tags = self.tags()
        except httpx.HTTPError:     # no ollama → still plan from the registry
            return None
        for m in tags:
            if (canon_name(m.get("name") or "") == want
                    or canon_name(m.get("model") or "") == want):
                return m
        return None

    def arch(self, name: str, tag_size_gib: float = 0.0,
             download_gb: float = 0.0, force: bool = False) -> dict:
        """Resolve arch info for a model — local via /api/show, remote via
        ranged GGUF fetch (cached on disk)."""
        now = time.time()
        hit = self._arch_cache.get(name)
        if hit and not force and now - hit[0] < 120:
            return hit[1]
        entry = self.tag_entry(name)
        if entry is not None:
            a = resolve.local_arch(entry.get("name") or name, self.ollama,
                                   entry,
                                   models_dir=self.hw().ollama_models_dir)
            a["downloaded"] = True
        else:
            base, tag = base_tag(name)
            a = resolve.remote_arch(base, tag, tag_size_gib)
            a["downloaded"] = False
            a["download_gb"] = download_gb or 1.073741824 * (
                tag_size_gib or a["weights_gb"] + (a.get("extra_gb") or 0))
        self._arch_cache[name] = (now, a)
        return a

    def reqs(self, specs: list[ModelSpec]) -> list[sizing.ModelReq]:
        env = ollama_server_env(self.cfg.ollama_conf)
        server_kv = env.get("OLLAMA_KV_CACHE_TYPE", "f16")
        server_ctx = _int(env.get("OLLAMA_CONTEXT_LENGTH"))
        reqs = []
        for s in specs:
            if not model_name_ok(s.name):
                raise ValueError(f"invalid model name: {s.name!r}")
            a = self.arch(s.name, s.size_gib or 0.0,
                          download_gb=s.size_gb or 0.0)
            reqs.append(resolve.to_req(s.model_dump(), a, server_kv=server_kv,
                                       server_ctx=server_ctx))
        # identical loads share one ollama runner — merge into a single req
        # with summed parallel slots (weights/KV-scaffold counted once)
        merged: dict[tuple, sizing.ModelReq] = {}
        for r in reqs:
            key = (r.name, r.ctx, r.kv_type, r.offload)
            if key in merged:
                m = merged[key]
                m.parallel += r.parallel
                m.count += 1
                m.iids += r.iids
            else:
                merged[key] = r
        return list(merged.values())

    def plan_for(self, specs: list[ModelSpec]) -> dict:
        reqs = self.reqs(specs)
        hw0 = self.hw()
        hw = Hardware(gpus=[Gpu(**{**g.__dict__}) for g in hw0.gpus],
                      **{k: v for k, v in hw0.__dict__.items()
                         if k != "gpus"})
        ps, by_model = self._occupancy()
        resident = self._resident(reqs, ps, by_model)
        self._release_resident(hw, {r.name for r in reqs
                                    if r.name not in resident}, ps, by_model)
        return sizing.plan(reqs, hw,
                           gpu_reserve_gb=self.cfg.gpu_reserve_gb,
                           ram_reserve_gb=self.cfg.ram_reserve_gb,
                           resident=resident)

    def _occupancy(self, max_age: float = 1.0) -> tuple[list[dict], dict]:
        """(ollama ps rows, canon_name → {gpu_idx: measured GiB}).

        Auto-fit asks for dozens of plans in a burst; they all see the same
        second of reality instead of forking nvidia-smi for each."""
        now = time.monotonic()
        with self._occ_lock:
            if now - self._occ[0] > max_age:
                try:
                    ps = self.ollama.ps()
                    self._occ = (time.monotonic(), (ps, self.ollama_runtime
                                                    .runner_by_model(ps)))
                except httpx.HTTPError:
                    self._occ = (time.monotonic(), ([], {}))
            return self._occ[1]

    def runtime_snapshot(self, max_age: float | None = None) -> dict:
        return self.runtime_registry.snapshot(max_age=max_age)

    def _resident(self, reqs: list[sizing.ModelReq], ps: list[dict],
                  by_model: dict) -> dict[str, dict]:
        """reqs whose spec exactly matches a running ollama instance →
        their real occupancy. A resident runner isn't re-placed by the
        scheduler; the plan just reports what's measured."""
        by_name = {canon_name(p.get("name") or ""): p for p in ps}
        out = {}
        for r in reqs:
            p = by_name.get(canon_name(r.name))
            if (p and r.offload >= 0.999 and r.parallel == 1
                    and (p.get("context_length") or 0) == r.ctx):
                ps_vram = p.get("size_vram") or 0
                # host share stays ps-derived (cpu-mapped tables etc.);
                # vram side prefers measured runner bytes — ps size_vram
                # under-reports multi-blob archs by GiBs
                res = {"ram_gb": max(0.0, ((p.get("size") or 0)
                                           - ps_vram) / 1024 ** 3)}
                per = by_model.get(canon_name(r.name))
                if per:
                    res["vram_gb"] = sum(per.values())
                    res["per_gpu"] = per
                else:
                    res["vram_gb"] = ps_vram / 1024 ** 3
                out[r.name] = res
        return out

    def _release_resident(self, hw: Hardware, names: set[str],
                          ps: list[dict], by_model: dict) -> None:
        """Simulation semantics: a model being (re)placed by the plan frees
        its currently-resident footprint first — otherwise nvidia-smi's
        used_gb double-counts it and the plan wrongly reports no room.
        measured per-GPU runner bytes (nvidia-smi compute-apps) release
        exactly; without them fall back to releasing ∝ current usage."""
        want = {canon_name(n) for n in names}
        used_tot = sum(g.used_gb for g in hw.gpus)
        if used_tot <= 0:
            return
        for p in ps:
            cn = canon_name(p.get("name") or "")
            if cn not in want:
                continue
            ps_vram = p.get("size_vram") or 0
            per = by_model.get(cn)
            ram_part = max(0.0, ((p.get("size") or 0) - ps_vram)
                           / (1024 ** 3))
            for g in hw.gpus:
                rel = (per.get(g.index, 0.0) if per
                       else ps_vram / (1024 ** 3) * g.used_gb / used_tot)
                g.used_gb = max(0.0, g.used_gb - rel)
            hw.ram_used_gb = max(0.0, hw.ram_used_gb - ram_part)

    def ollama_config(self) -> dict:
        """Every ollama setting with the file it comes from."""
        gpus = [g for g in self.hw().gpus if not g.virtual]
        return ollama_config.report(self.cfg.ollama_conf, self.cfg.ollama_url,
                                    n_gpus=len(gpus))

    def contexts(self) -> list[dict]:
        """The context each installed model opens with when a request names
        none, and what decides it: the model's own num_ctx beats the server."""
        server = _int(ollama_server_env(self.cfg.ollama_conf)
                      .get("OLLAMA_CONTEXT_LENGTH"))
        rows = []
        for m in self.tags():
            name = m.get("name") or ""
            try:
                a = self.arch(name)
            except Exception:       # one broken model must not hide the rest
                rows.append({"name": registry_name(name), "error": True})
                continue
            native, baked = _int(a.get("ctx_native")), _int(a.get("ctx_modelfile"))
            want = baked or server
            rows.append({
                "name": registry_name(name), "baked": baked or None,
                "native": native or None,
                "opens_at": min(want, native) if want and native else want or None,
                "from": "model" if baked else "server" if server else "default",
                "capped": bool(want and native and want > native)})
        return sorted(rows, key=lambda r: r["name"].lower())

    def predicted_vram(self, plan: dict) -> dict[str, dict]:
        """model name → predicted {vram_gb, ram_gb} from a plan result."""
        out: dict[str, dict] = {}
        per_model = {m["name"]: m for m in plan.get("models", [])}
        for m_name, m in per_model.items():
            vram = ram = 0.0
            for slot in plan.get("slots", []):
                for seg in slot.get("segments", []):
                    if seg["model"] != m_name:
                        continue
                    if slot["kind"] == "gpu":
                        vram += seg["gb"]
                    else:
                        ram += seg["gb"]
            out[m_name] = {"vram_gb": round(vram, 2), "ram_gb": round(ram, 2)}
        return out


# ------------------------------------------------------------ pull worker

def _pull_worker(state: State, name: str) -> None:
    layers: dict[str, tuple[int, int]] = {}
    sent = 0.0

    def prog(ev: dict) -> None:
        nonlocal sent
        st = state.pulls.setdefault(name, {})
        now = time.time()
        changed = ev.get("status") != st.get("status")
        st["ts"] = now
        st["status"] = ev.get("status", st.get("status", ""))
        if ev.get("total"):
            # a tag is several blobs — report the sum, or the bar runs to
            # 100% once per layer
            layers[ev.get("digest") or ""] = (ev.get("completed") or 0, ev["total"])
            done = sum(d for d, _ in layers.values())
            total = sum(t for _, t in layers.values())
            st["pct"] = round(100 * done / total, 1)
            st["done_gb"] = round(done / 1e9, 2)
            st["total_gb"] = round(total / 1e9, 2)
        if changed or now - sent > 0.25:      # ollama ticks far faster than eyes
            sent = now
            state.bus.publish({"kind": "pull", "name": name, **st})
    try:
        state.ollama.pull(name, prog)
        state.pulls[name].update({"status": "done", "pct": 100.0})
        state._tags_cache = (0.0, [])   # force refresh
        state.bus.publish({"kind": "pull", "name": name, "status": "done", "pct": 100.0})
    except Exception as e:
        state.pulls[name].update({"status": "error", "error": str(e)[:300]})
        state.bus.publish({"kind": "pull", "name": name,
                           "status": "error", "error": str(e)[:300]})


def _verify_worker(state: State, specs: list[ModelSpec], body: VerifyBody) -> None:
    job = state.verify_job
    try:
        reqs = state.reqs(specs)
        plan = state.plan_for(specs)
        job["plan"] = plan
        predicted = state.predicted_vram(plan)

        def on_ev(e: VerifyEvent) -> None:
            state.bus.publish({"kind": "verify", "ev": e.kind,
                               "model": e.model, "msg": e.msg, "data": e.data})
            if e.kind == "pull":
                st = state.pulls.setdefault(e.model, {})
                st["ts"] = time.time()
                st["status"] = e.data.get("status") or e.msg or "pulling"
                if e.data.get("pct") is not None:
                    st["pct"] = e.data["pct"]
                for k in ("done_gb", "total_gb"):
                    if e.data.get(k) is not None:
                        st[k] = e.data[k]
                # bridge into the pull channel so Fit-tab surfaces
                # (palette/card/disk) light up during verify pulls too
                state.bus.publish({"kind": "pull", "name": e.model, **st})

        results = verify_mod.verify(
            reqs, predicted, state.ollama, event=on_ev,
            keep_loaded=body.keep_loaded, pull_missing=body.pull_missing)
        vid = state.db.add_verification(
            {"specs": [s.model_dump() for s in specs], "plan": plan},
            results)
        results["id"] = vid
        job.update({"running": False, "last": results})
        state.bus.publish({"kind": "verify_done", "id": vid,
                           "results": results})
    except Exception as e:
        job.update({"running": False, "error": str(e)[:400]})
        state.bus.publish({"kind": "verify_done", "error": str(e)[:400]})


# ------------------------------------------------------------ app

def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config()
    state = State(cfg)
    token_file = cfg.conf_dir / "token"
    _token_cache = {"val": ensure_token(cfg.conf_dir), "mtime": -1}

    def current_token() -> str:
        # Re-read only when the file changed — `qfit token --rotate`
        # applies to a running daemon on the next request.
        try:
            mtime = token_file.stat().st_mtime_ns
        except FileNotFoundError:
            mtime = -1
        if mtime != _token_cache["mtime"]:
            _token_cache.update(val=ensure_token(cfg.conf_dir), mtime=mtime)
        return _token_cache["val"]

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.bus.bind(asyncio.get_running_loop())
        yield

    app = FastAPI(title="QuantFit", version=__version__, lifespan=lifespan)
    app.state.qf = state
    app.state.bus = state.bus

    # ------------------------------------------------------------ auth
    # Token auth + host/origin guards. Localhost-only doesn't stop drive-by
    # browser POSTs to 127.0.0.1 — the token does; the Host/Origin checks
    # stop DNS-rebinding and cross-site form posts before that.
    OPEN_PATHS = {"/login", "/api/login", "/api/health"}
    ASSETS = (".js", ".css", ".svg", ".png", ".ico")    # what the login page needs
    LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

    @app.middleware("http")
    async def auth(request: Request, call_next):
        p = request.url.path
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in LOCAL_HOSTS:
            return JSONResponse({"detail": "forbidden host"}, 403)
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            origin = request.headers.get("origin")
            if origin is not None:
                oh = (origin.split("://", 1)[-1]
                      .rsplit(":", 1)[0].strip("[]"))
                if oh not in LOCAL_HOSTS:
                    return JSONResponse({"detail": "forbidden origin"}, 403)
        if p in OPEN_PATHS or (p.endswith(ASSETS) and not p.startswith("/api/")):
            return await call_next(request)
        tok = ((request.headers.get("authorization") or "")
               .removeprefix("Bearer ").strip()
               or request.cookies.get("qfit_token")
               or request.query_params.get("token"))
        # bytes: compare_digest raises on non-ascii str, and a stray header
        # should be a 401, not a 500
        if not tok or not hmac.compare_digest(tok.encode(), current_token().encode()):
            if p.startswith("/api/") or request.method != "GET":
                return JSONResponse({"detail": "unauthorized — run "
                                            "`qfit token` for the API token"}, 401)
            # keep ?token= through the redirect — login.html trades it
            return RedirectResponse(
                "/login" + (f"?{request.url.query}" if request.url.query else ""))
        return await call_next(request)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        h = resp.headers
        h["X-Content-Type-Options"] = "nosniff"
        h["X-Frame-Options"] = "DENY"            # no clickjacking an unload button
        h["Referrer-Policy"] = "no-referrer"     # ?token= must not travel
        # always revalidate (cheap 304s) — an upgraded daemon must never be
        # driven by last week's cached JS
        h.setdefault("Cache-Control", "no-cache")
        return resp

    # ---------------- meta

    @app.get("/api/health")
    def health():
        v = state.ollama.version()
        return {"ok": True, "version": __version__, "ollama": None if v == "?" else v}

    @app.post("/api/login")
    def login(body: LoginBody):
        if hmac.compare_digest(body.token.strip().encode(), current_token().encode()):
            r = JSONResponse({"ok": True})
            r.set_cookie("qfit_token", current_token(), httponly=True,
                         samesite="strict", max_age=365 * 86400)
            return r
        return JSONResponse({"ok": False}, 401)

    @app.get("/login")
    def login_page():
        return page("login.html")

    @app.get("/api/agent")
    def agent_manifest():
        return {
            "app": "quantfit", "version": __version__,
            "motto": "Local Models Sizing",
            "concepts": {
                "plan": "predicted memory layout for a set of models "
                        "(weights + KV cache + compute reserve) across GPUs/RAM",
                "verify": "actually load the models, measure ollama ps + "
                          "nvidia-smi, compare with the plan",
                "loadout": "named saved set of models + knobs",
            },
            "endpoints": {
                "GET /api/hw": "detected hardware + ollama server env",
                "GET /api/ollama/config": "every ollama setting: value, the file and "
                                          "line it comes from, what it overrides, what "
                                          "the running server uses, plus checks[] with "
                                          "fix commands (read-only)",
                "GET /api/ollama/contexts": "default context per installed model and "
                                            "what decides it",
                "GET /api/models": "local models (size, quant, arch, ps state)",
                "GET /api/models/{name}/arch": "full arch detail incl. remote",
                "GET /api/registry/search?q=": "search ollama.com",
                "GET /api/registry/tags?name=": "tags/sizes for a model",
                "POST /api/models/pull": "{name} → pull job (see /api/pulls)",
                "GET /api/pulls": "pull job states",
                "POST /api/plan": "{models:[{name,ctx,kv_type,offload,parallel}]} → layout",
                "POST /api/verify": "{models:[...], keep_loaded} → real load test",
                "GET /api/verify/status": "verify job state",
                "GET|DELETE /api/verifications[/{id}]": "history",
                "POST /api/models/{name}/load": "real load into ollama (blocks until ready)",
                "POST /api/models/{name}/unload": "evict from VRAM",
                "GET /api/ps": "resident ollama models (raw)",
                "GET /api/runtime": "runtime-neutral resident model snapshot "
                                     "(ollama + discovered llama.cpp and Basalt servers)",
                "GET|PUT|DELETE /api/loadouts[/{name}]": "saved plans",
                "GET /api/events": "SSE: pull/verify progress",
            },
        }

    @app.get("/api/events")
    async def events(request: Request):
        q = state.bus.subscribe()

        async def gen():
            try:
                yield "retry: 2000\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15)
                        if ev is Bus.SHUTDOWN:
                            break
                        yield f"data: {json.dumps(ev)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                state.bus.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---------------- hardware

    @app.get("/api/hw")
    def hardware():
        hw = state.hw(max_age=1.0)      # several tabs, one nvidia-smi
        env = ollama_server_env(state.cfg.ollama_conf)
        version = state.ollama.version()
        return {**hw.to_dict(),
                "ollama_env": env,
                "runner_vram": runner_vram(),
                "ollama_version": version,
                "ollama_up": version != "?",
                "reserve": {"gpu_gb": state.cfg.gpu_reserve_gb,
                            "ram_gb": state.cfg.ram_reserve_gb}}

    @app.get("/api/ollama/config")
    def ollama_cfg():
        return state.ollama_config()

    @app.get("/api/ollama/contexts")
    def ollama_contexts():
        try:
            return {"models": state.contexts()}
        except httpx.HTTPError as e:
            return JSONResponse({"error": f"ollama unreachable: {e}"}, 502)

    # ---------------- models

    def _model_row(m: dict, ps_names: set[str]) -> dict:
        return {
            "name": registry_name(m.get("name") or ""),
            "raw_name": m.get("name"),
            "size_gb": round((m.get("size") or 0) / 1e9, 2),
            "size_gib": round((m.get("size") or 0) / 1024**3, 2),
            "quant": (m.get("details") or {}).get("quantization_level", ""),
            "param_size": (m.get("details") or {}).get("parameter_size", ""),
            "family": (m.get("details") or {}).get("family", ""),
            "modified_at": m.get("modified_at", ""),
            "loaded": (m.get("name") in ps_names
                       or registry_name(m.get("name") or "") in ps_names),
        }

    @app.get("/api/models")
    def models():
        try:
            tags = state.tags(max_age=0)
        except Exception as e:
            return JSONResponse({"error": f"ollama unreachable: {e}"}, 502)
        try:
            ps_rows = [i.to_dict() for i in state.ollama_runtime.instances()]
            ps_names = {p.get("name") for p in ps_rows} | \
                       {registry_name(p.get("name") or "") for p in ps_rows}
        except Exception:
            ps_rows, ps_names = [], set()     # list the store anyway
        rows = [_model_row(m, ps_names) for m in tags]
        return {"models": rows, "ps": ps_rows}

    @app.get("/api/models/{name:path}/arch")
    def model_arch(name: str, size_gb: float = 0.0,
                   size_gib: float = 0.0):
        if not model_name_ok(name):
            return JSONResponse({"error": "invalid name"}, 400)
        try:
            return state.arch(name, size_gib or size_gb / 1.073741824,
                              download_gb=size_gb)
        except httpx.HTTPStatusError as e:
            return JSONResponse({"error": f"registry HTTP {e.response.status_code}"}, 502)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, 502)

    @app.get("/api/ps")
    def ps():
        try:
            return {"models": state.ollama.ps()}
        except Exception as e:
            return JSONResponse({"error": str(e)}, 502)

    @app.get("/api/runtime")
    def runtime(refresh: bool = False):
        """Runtime-neutral residency snapshot (ollama + local llama.cpp and Basalt)."""
        return state.runtime_snapshot(max_age=0 if refresh else None)

    # ---------------- registry

    @app.get("/api/registry/search")
    def reg_search(q: str):
        q = q.strip()
        if not q or len(q) > 200:
            return JSONResponse({"error": "q required"}, 400)
        try:
            return {"models": registry.search(q)}
        except Exception as e:
            return JSONResponse({"error": f"registry unreachable: {e}"}, 502)

    @app.get("/api/registry/tags")
    def reg_tags(name: str):
        if not model_name_ok(name):
            return JSONResponse({"error": "invalid name"}, 400)
        try:
            return {"name": name, "tags": registry.tags(name)}
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return JSONResponse({"error": f"'{name}' not found"}, 404)
            return JSONResponse({"error": str(e)}, 502)
        except Exception as e:
            return JSONResponse({"error": str(e)}, 502)

    # ---------------- pulls / loads

    @app.post("/api/models/pull")
    def pull(body: PullBody):
        name = body.name.strip()
        if not model_name_ok(name):
            return JSONResponse({"error": "invalid name"}, 400)
        with state.job_lock:
            cur = state.pulls.get(name)
            if cur and cur.get("status") not in ("done", "error", "stale"):
                return {"ok": True, "already_pulling": True}
            state.pulls[name] = {"status": "starting", "pct": None, "ts": time.time()}
        threading.Thread(target=_pull_worker, args=(state, name),
                         daemon=True).start()
        return {"ok": True}

    @app.get("/api/pulls")
    def pulls():
        now = time.time()
        for v in state.pulls.values():
            if v.get("status") not in ("done", "error", "stale") \
                    and now - v.get("ts", now) > 600:
                v["status"] = "stale"      # pull died mid-flight — stop showing it
        return {"pulls": state.pulls}

    @app.post("/api/models/{name:path}/unload")
    def unload(name: str):
        if not model_name_ok(name):
            return JSONResponse({"error": "invalid name"}, 400)
        if not state.ollama.unload(name):
            return JSONResponse({"error": f"ollama refused to unload {name}"}, 502)
        return {"ok": True}

    @app.post("/api/models/{name:path}/load")
    def load_model(name: str, body: LoadBody | None = None):
        if not model_name_ok(name):
            return JSONResponse({"error": "invalid name"}, 400)
        b = body or LoadBody()
        try:
            state.ollama.load(name, num_ctx=b.ctx, num_gpu=b.num_gpu,
                              num_parallel=b.num_parallel,
                              keep_alive=b.keep_alive, timeout_s=600)
            return {"ok": True}
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, 502)

    @app.delete("/api/models/{name:path}")
    def delete_model(name: str):
        if not model_name_ok(name):
            return JSONResponse({"error": "invalid name"}, 400)
        try:
            state.ollama.delete(name)
            state._tags_cache = (0.0, [])
            return {"ok": True}
        except Exception as e:
            return JSONResponse({"error": str(e)}, 502)

    # ---------------- plan / verify

    @app.post("/api/plan")
    def plan(body: PlanBody):
        try:
            return state.plan_for(body.models)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, 400)
        except Exception as e:
            return JSONResponse({"error": str(e)[:300]}, 502)

    @app.post("/api/verify")
    def verify(body: VerifyBody):
        if not body.models:
            return JSONResponse({"error": "no models given"}, 400)
        with state.job_lock:
            if state.verify_job.get("running"):
                return JSONResponse({"error": "a verification is already running"},
                                    409)
            state.verify_job = {"running": True, "started": time.time()}
        threading.Thread(target=_verify_worker, args=(state, body.models, body),
                         daemon=True).start()
        return {"ok": True}

    @app.get("/api/verify/status")
    def verify_status():
        return state.verify_job

    @app.get("/api/verifications")
    def verifications():
        return {"items": state.db.verifications()}

    @app.get("/api/verifications/{vid}")
    def verification(vid: int):
        v = state.db.verification(vid)
        return v or JSONResponse({"error": "not found"}, 404)

    @app.delete("/api/verifications/{vid}")
    def del_verification(vid: int):
        return {"ok": state.db.delete_verification(vid)}

    # ---------------- loadouts

    @app.get("/api/loadouts")
    def loadouts():
        return {"loadouts": state.db.loadouts()}

    @app.put("/api/loadouts/{name}")
    def save_loadout(name: str, body: LoadoutBody):
        name = name.strip()
        if not name or len(name) > 80:
            return JSONResponse({"error": "name must be 1-80 characters"}, 400)
        state.db.save_loadout(name, body.spec)
        return {"ok": True}

    @app.delete("/api/loadouts/{name}")
    def del_loadout(name: str):
        return {"ok": state.db.delete_loadout(name)}

    # ---------------- static

    @app.get("/")
    def index():
        return page("index.html")

    app.mount("/", Assets(), name="static")
    return app


def port_busy(port: int) -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def serve(cfg: Config | None = None, open_browser: bool = False) -> None:
    cfg = cfg or Config()
    app = create_app(cfg)
    login = f"http://127.0.0.1:{cfg.port}/?token={ensure_token(cfg.conf_dir)}"
    print(f"QuantFit → http://127.0.0.1:{cfg.port}")
    print(f"login → {login}", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.8, webbrowser.open, (login,)).start()
    # open SSE connections hold the shutdown otherwise → zombie daemon;
    # closing the bus lets their tasks end before the graceful timeout
    class _Server(uvicorn.Server):
        async def shutdown(self, sockets=None) -> None:
            app.state.bus.close()
            await super().shutdown(sockets)

    _Server(uvicorn.Config(app, host="127.0.0.1", port=cfg.port,
                           log_level="warning",
                           timeout_graceful_shutdown=3)).run()
