"""QuantFit server — REST + SSE + static UI.

qfit serve → http://127.0.0.1:8401

Every endpoint needs the auth token (Bearer or qfit_token cookie) except
/api/health, /api/login, and static assets. `qfit token` prints it.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, registry, sizing
from .config import Config, ensure_token
from .db import DB
from .hw import (Gpu, Hardware, detect, ollama_server_env, runner_vram,
                 runner_procs)
from . import gguf
from .ollama import (OllamaClient, model_name_ok, registry_name, base_tag,
                     canon_name)
from . import resolve, verify as verify_mod
from .verify import VerifyEvent

WEB = Path(__file__).parent / "web"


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
        if self._loop:
            for q in list(self._subs):
                self._loop.call_soon_threadsafe(q.put_nowait, ev)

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
            try:
                q.put_nowait(self.SHUTDOWN)
            except asyncio.QueueFull:
                pass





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
        self._lock = threading.Lock()

    def hw(self, max_age: float = 10.0) -> Hardware:
        now = time.time()
        if self._hw is None or now - self._hw_ts > max_age:
            self._hw = detect(self.cfg)
            self._hw_ts = now
        return self._hw

    def tags(self, max_age: float = 20.0) -> list[dict]:
        now = time.time()
        if now - self._tags_cache[0] > max_age:
            self._tags_cache = (now, self.ollama.list_models())
        return self._tags_cache[1]

    def tag_entry(self, name: str) -> dict | None:
        want = canon_name(name)
        for m in self.tags():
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
            a["download_gb"] = download_gb or (
                (a.get("weights_gb") or tag_size_gib) * 1.073741824)
        self._arch_cache[name] = (now, a)
        return a

    def reqs(self, specs: list[ModelSpec]) -> list[sizing.ModelReq]:
        env = ollama_server_env(self.cfg.ollama_conf)
        server_kv = env.get("OLLAMA_KV_CACHE_TYPE", "f16")
        ctx_cap = int(env.get("OLLAMA_CONTEXT_LENGTH") or 0)
        reqs = []
        for s in specs:
            if not model_name_ok(s.name):
                raise ValueError(f"invalid model name: {s.name!r}")
            a = self.arch(s.name, s.size_gib or 0.0,
                          download_gb=s.size_gb or 0.0)
            spec = s.model_dump()
            if ctx_cap and spec.get("ctx") and spec["ctx"] > ctx_cap:
                spec["ctx"] = ctx_cap
            r = resolve.to_req(spec, a, server_kv=server_kv)
            reqs.append(r)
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
        env = ollama_server_env(self.cfg.ollama_conf)
        ctx_cap = int(env.get("OLLAMA_CONTEXT_LENGTH") or 0)
        hw0 = self.hw()
        hw = Hardware(gpus=[Gpu(**{**g.__dict__}) for g in hw0.gpus],
                      **{k: v for k, v in hw0.__dict__.items()
                         if k != "gpus"})
        resident = self._resident(reqs)
        self._release_resident(hw, {r.name for r in reqs
                                    if r.name not in resident})
        return sizing.plan(reqs, hw,
                           gpu_reserve_gb=self.cfg.gpu_reserve_gb,
                           ram_reserve_gb=self.cfg.ram_reserve_gb,
                           ctx_cap=ctx_cap, resident=resident)

    def _runner_by_model(self, ps: list[dict]) -> dict[str, dict[int, float]]:
        """canon_name → {gpu_idx: measured GiB}. Runner cmdline --model
        blobs map exactly to manifests; unmapped rows fall back to a
        ∝ size_vram split (foreign/unreadable manifests)."""
        rows = runner_procs()
        if not rows:
            return {}
        models_dir = self.hw().ollama_models_dir
        blob2name: dict[str, str] = {}
        for p in ps:
            name = p.get("name") or ""
            base, _, tag = name.partition(":")
            layers = gguf.local_manifest_layers(base, tag or "latest",
                                                models_dir)
            pick = ([l for l in layers
                     if "model" in l.get("mediaType", "")] or layers)
            if pick:
                dig = max(pick, key=lambda l: l.get("size", 0)) \
                    .get("digest", "")
                if dig:
                    blob2name[dig.replace(":", "-")] = canon_name(name)
        ps_tot = sum((p.get("size_vram") or 0) for p in ps) or 1
        shares = {canon_name(p.get("name") or ""):
                  (p.get("size_vram") or 0) / ps_tot for p in ps}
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
            # blob maps to a model not in ps — teardown / foreign → sys
        # unmapped rows (manifest unreadable, mid-load) → spread over the
        # models not already exactly mapped; none left → stay 'sys'
        rest = {n: w for n, w in shares.items() if n not in mapped}
        rest_tot = sum(rest.values())
        if rest_tot > 0:
            rest = {n: w / rest_tot for n, w in rest.items()}
        for r in pending:
            for tn, w in rest.items():
                out[tn][r["index"]] = out[tn].get(r["index"], 0) \
                    + r["gib"] * w
        return out

    def _resident(self, reqs: list[sizing.ModelReq]) -> dict[str, dict]:
        """reqs whose spec exactly matches a running ollama instance →
        their real occupancy. A resident runner isn't re-placed by the
        scheduler; the plan just reports what's measured."""
        try:
            ps = self.ollama.ps()
        except Exception:
            return {}
        by_name = {canon_name(p.get("name") or ""): p for p in ps}
        by_model = self._runner_by_model(ps)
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

    def _release_resident(self, hw: Hardware, names: set[str]) -> None:
        """Simulation semantics: a model being (re)placed by the plan frees
        its currently-resident footprint first — otherwise nvidia-smi's
        used_gb double-counts it and the plan wrongly reports no room.
        measured per-GPU runner bytes (nvidia-smi compute-apps) release
        exactly; without them fall back to releasing ∝ current usage."""
        try:
            ps = self.ollama.ps()
        except Exception:
            return
        want = {canon_name(n) for n in names}
        by_model = self._runner_by_model(ps)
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
    def prog(ev: dict) -> None:
        st = state.pulls.get(name, {})
        st["ts"] = time.time()
        st["status"] = ev.get("status", st.get("status", ""))
        if ev.get("total") and ev.get("completed") is not None:
            st["pct"] = round(100 * ev["completed"] / ev["total"], 1)
            st["done_gb"] = round(ev["completed"] / 1e9, 2)
            st["total_gb"] = round(ev["total"] / 1e9, 2)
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

    app = FastAPI(title="QuantFit", version=__version__)
    app.state.qf = state
    app.state.bus = state.bus

    # ------------------------------------------------------------ auth
    # Token auth + host/origin guards. Localhost-only doesn't stop drive-by
    # browser POSTs to 127.0.0.1 — the token does; the Host/Origin checks
    # stop DNS-rebinding and cross-site form posts before that.
    OPEN_PATHS = {"/login", "/api/login", "/api/health",
                  "/style.css", "/app.js", "/machine.js", "/logo.svg",
                  "/favicon.svg", "/favicon.ico", "/apple-touch-icon.png"}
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
        if p in OPEN_PATHS or p.startswith("/static/"):
            return await call_next(request)
        tok = ((request.headers.get("authorization") or "")
               .removeprefix("Bearer ").strip()
               or request.cookies.get("qfit_token")
               or request.query_params.get("token"))
        if not tok or not hmac.compare_digest(tok, current_token()):
            if p.startswith("/api/") or request.method != "GET":
                return JSONResponse({"detail": "unauthorized — run "
                                            "`qfit token` for the API token"}, 401)
            from fastapi.responses import RedirectResponse
            # keep ?token= through the redirect — login.html trades it
            return RedirectResponse(
                "/login" + (f"?{request.url.query}" if request.url.query else ""))
        return await call_next(request)

    @app.on_event("startup")
    async def _startup():
        state.bus.bind(asyncio.get_running_loop())

    # ---------------- meta

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__,
                "ollama": state.ollama.version() if state.ollama.up() else None}

    @app.post("/api/login")
    def login(body: LoginBody):
        if hmac.compare_digest(body.token.strip(), current_token()):
            r = JSONResponse({"ok": True})
            r.set_cookie("qfit_token", current_token(), httponly=True, samesite="strict")
            return r
        return JSONResponse({"ok": False}, 401)

    @app.get("/login")
    def login_page():
        return FileResponse(WEB / "login.html")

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
                "GET /api/ps": "resident models",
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
        hw = detect(state.cfg)
        env = ollama_server_env(state.cfg.ollama_conf)
        return {**hw.to_dict(),
                "ollama_env": env,
                "runner_vram": runner_vram(),
                "ollama_version": state.ollama.version(),
                "ollama_up": state.ollama.up(),
                "reserve": {"gpu_gb": state.cfg.gpu_reserve_gb,
                            "ram_gb": state.cfg.ram_reserve_gb}}

    # ---------------- models

    def _model_row(m: dict, ps_names: set[str]) -> dict:
        entry_ps = None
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
            ps = state.ollama.ps()
            ps_names = {p.get("name") for p in ps} | \
                       {registry_name(p.get("name") or "") for p in ps}
        except Exception:
            ps_names = set()
        rows = [_model_row(m, ps_names) for m in tags]
        env_cap = int((ollama_server_env(state.cfg.ollama_conf)
                       .get("OLLAMA_CONTEXT_LENGTH") or 0))
        by_model = state._runner_by_model(ps)
        def _ps_row(p):
            size, vram = p.get("size") or 0, p.get("size_vram") or 0
            proc = p.get("processor")
            if proc is None and size:
                frac = vram / size
                proc = "GPU" if frac >= 0.999 else "CPU" if frac <= 0.001 else \
                    f"{round(frac*100)}% GPU"
            # how the runner's allocated num_ctx was resolved:
            # explicit request > Modelfile param > env cap > 4096 default,
            # all clamped to the model's native context_length
            ps_ctx = p.get("context_length") or 0
            tag, native = "", 0
            if ps_ctx:
                try:
                    a = state.arch(p.get("name") or "")
                    native = a.get("ctx_native") or 0
                    mf = a.get("ctx_modelfile") or 0
                except Exception:
                    mf = 0
                if native and ps_ctx == native: tag = "native"
                elif env_cap and ps_ctx == env_cap: tag = "env"
                elif mf and ps_ctx == mf: tag = "modelfile"
                elif ps_ctx == 4096 and not env_cap and not mf: tag = "default"
                else: tag = "explicit"
            meas = by_model.get(canon_name(p.get("name") or ""))
            return {"name": p.get("name"), "size_gb": round(size/1024**3, 2),
                    "vram_gb": round(vram/1024**3, 2),
                    "vram_meas_gb": round(sum(meas.values()), 2) if meas
                                    else None,
                    "vram_per_gpu": meas or None,
                    "context_length": p.get("context_length"),
                    "ctx_tag": tag, "ctx_native": native,
                    "processor": proc, "expires_at": p.get("expires_at")}
        return {"models": rows, "ps": [_ps_row(p) for p in ps]}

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
        cur = state.pulls.get(name)
        if cur and cur["status"] not in ("done", "error"):
            return {"ok": True, "already_pulling": True}
        state.pulls[name] = {"status": "starting", "pct": None}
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
        state.ollama.unload(name)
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
        state.db.save_loadout(name, body.spec)
        return {"ok": True}

    @app.delete("/api/loadouts/{name}")
    def del_loadout(name: str):
        return {"ok": state.db.delete_loadout(name)}

    # ---------------- static

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/", StaticFiles(directory=str(WEB)), name="static")
    return app


def serve(cfg: Config | None = None) -> None:
    cfg = cfg or Config()
    app = create_app(cfg)
    tok = ensure_token(cfg.conf_dir)
    print(f"QuantFit → http://127.0.0.1:{cfg.port}", flush=True)
    print(f"login → http://127.0.0.1:{cfg.port}/?token={tok}", flush=True)
    # open SSE connections hold the shutdown otherwise → zombie daemon;
    # closing the bus lets their tasks end before the graceful timeout
    class _Server(uvicorn.Server):
        async def shutdown(self, sockets=None) -> None:
            app.state.bus.close()
            await super().shutdown(sockets)

    _Server(uvicorn.Config(app, host="127.0.0.1", port=cfg.port,
                           log_level="warning",
                           timeout_graceful_shutdown=3)).run()
