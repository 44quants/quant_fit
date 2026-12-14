"""qfit — Local Models Sizing. CLI for QuantFit."""
from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__, sizing, resolve, registry as regmod
from .config import Config, ensure_token, rotate_token
from .hw import detect, ollama_server_env
from .ollama import OllamaClient, registry_name, base_tag
from .server import serve as _serve, State
from .server import PlanBody, ModelSpec

app = typer.Typer(help="QuantFit — Local Models Sizing", no_args_is_help=True)
con = Console()


def _cfg() -> Config:
    from .config import load
    return load()


def _ollama() -> OllamaClient:
    return OllamaClient(_cfg().ollama_url)


def _gib(x: float) -> str:
    return f"{x:.1f}"


@app.command()
def serve():
    """Run the QuantFit daemon (UI + API on :8401)."""
    _serve(_cfg())


@app.command()
def token(rotate: bool = typer.Option(False, "--rotate", help="generate a NEW token, invalidating the old one")):
    """Print the daemon auth token + one-click login URL."""
    cfg = _cfg()
    t = rotate_token(cfg.conf_dir) if rotate else ensure_token(cfg.conf_dir)
    print(t)
    con.print(f"[dim]login: http://127.0.0.1:{cfg.port}/?token={t}")
    if rotate:
        con.print("[dim]old token invalidated — running daemons pick it up on the next request[/]")


@app.command()
def hw():
    """Show detected hardware."""
    cfg = _cfg()
    h = detect(cfg)
    t = Table(title="hardware")
    t.add_column("device"); t.add_column("name"); t.add_column("capacity", justify="right"); t.add_column("used", justify="right")
    for g in h.gpus:
        t.add_row(f"GPU {g.index}" + (" (virtual)" if g.virtual else ""),
                  g.name, f"{g.vram_gb:.1f} GiB", f"{g.used_gb:.1f} GiB")
    t.add_row("RAM", "system memory", f"{h.ram_total_gb:.1f} GiB", f"{h.ram_used_gb:.1f} GiB")
    t.add_row("CPU", h.cpu_name, f"{h.cpu_cores}c/{h.cpu_threads}t", "")
    t.add_row("disk", h.ollama_models_dir or "models dir",
              f"{h.disk_total_gb:.0f} GiB", f"{h.disk_free_gb:.0f} free")
    con.print(t)
    env = ollama_server_env(cfg.ollama_conf)
    if env:
        con.print("[dim]ollama env:[/] " + "  ".join(
            f"{k.replace('OLLAMA_','')}={v}" for k, v in env.items()
            if k in ("OLLAMA_KV_CACHE_TYPE", "OLLAMA_CONTEXT_LENGTH",
                     "OLLAMA_SCHED_SPREAD", "OLLAMA_NUM_PARALLEL",
                     "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION")))


@app.command()
def models():
    """List local models with arch + resident state."""
    st = State(_cfg())
    try:
        tags = st.tags(max_age=0)
    except Exception as e:
        con.print(f"[red]ollama unreachable: {e}")
        raise typer.Exit(1)
    ps = {p["name"] for p in st.ollama.ps()}
    t = Table(title="local models")
    for c in ("name", "size", "quant", "arch", "ctx native", "loaded"):
        t.add_column(c)
    for m in tags:
        name = m.get("name") or ""
        try:
            a = st.arch(name)
            attn = a.get("attn_layers") or a["layers"]
            hyb = f"·{attn}attn" if attn != a["layers"] else ""
            arch_s = (f"{a['arch']} · {a['layers']}L{hyb}"
                      f"·kv{a['kv_heads']}·d{a['head_dim']}")
            ctx_s = f"{a['ctx_native']:,}" if a.get('ctx_native') else "?"
        except Exception:
            arch_s, ctx_s = "?", "?"
        t.add_row(registry_name(name), f"{(m.get('size') or 0)/1e9:.1f} GB",
                  (m.get("details") or {}).get("quantization_level", ""),
                  arch_s, ctx_s, "●" if name in ps else "")
    con.print(t)


def _until(expires_at: str | None) -> str:
    if not expires_at:
        return "?"
    try:
        ms = (datetime.fromisoformat(expires_at).timestamp()
              - time.time()) * 1000
    except ValueError:
        return expires_at[:19]
    if ms > 30 * 864e5:
        return "∞ kept"
    if ms <= 0:
        return "expired"
    m = round(ms / 6e4)
    return f"in {m}m" if m < 90 else f"in {m // 60}h"


@app.command()
def ps():
    """What's resident in VRAM right now."""
    try:
        rows = _ollama().ps()
    except Exception as e:
        con.print(f"[red]ollama unreachable: {e}"); raise typer.Exit(1)
    t = Table(title="ollama ps")
    for c in ("name", "size", "vram", "ctx", "processor", "until"):
        t.add_column(c)
    partial = False
    for p in rows:
        size, vram = p.get("size") or 0, p.get("size_vram") or 0
        proc = p.get("processor")
        if proc is None and size:
            # ollama ≥0.40 dropped the field — derive from the vram share
            frac = vram / size
            proc = ("GPU" if frac >= 0.999 else "CPU" if frac <= 0.001
                    else f"{round(frac * 100)}% GPU")
            partial = partial or (0.001 < frac < 0.999)
        else:
            partial = partial or bool(proc and "%" in proc and not proc.startswith("100"))
        t.add_row(p["name"], f"{size/1e9:.1f} GB",
                  f"{vram/1e9:.1f} GB",
                  str(p.get("context_length") or "?"),
                  proc or "?", _until(p.get("expires_at")))
    con.print(t)
    if partial:
        con.print("[dim]'CPU' share counts host-mmap'd tensors (PLE/expert "
                  "tables) — check `qfit fit` for real placement, often "
                  "still all-GPU compute")


@app.command()
def search(q: str):
    """Search the ollama registry."""
    try:
        rows = regmod.search(q)
    except Exception as e:
        con.print(f"[red]registry unreachable: {e}"); raise typer.Exit(1)
    t = Table(title=f"registry: {q}")
    for c in ("name", "sizes", "ctx", "pulls", "description"):
        t.add_column(c)
    for r in rows:
        t.add_row(r["name"], " ".join(r["sizes"][:5]), r["ctx"],
                  r["downloads"], (r["description"] or "")[:60])
    con.print(t)


@app.command()
def tags(name: str):
    """List registry tags/sizes for a model."""
    try:
        rows = regmod.tags(name)
    except Exception as e:
        con.print(f"[red]registry unreachable: {e}"); raise typer.Exit(1)
    t = Table(title=f"{name} tags")
    for c in ("tag", "size", "ctx", "digest"):
        t.add_column(c)
    for r in rows:
        t.add_row(r["tag"], r["size"], r["ctx"], r["digest"][:12])
    con.print(t)


def _specs(names: list[str], ctx: Optional[int], kv: Optional[str],
           offload: float, parallel: int,
           ctxs: Optional[list[int]] = None) -> list[ModelSpec]:
    specs = []
    for i, n in enumerate(names):
        c = ctxs[i] if ctxs and i < len(ctxs) else ctx
        specs.append(ModelSpec(name=n, ctx=c, kv_type=kv,
                               offload=offload, parallel=parallel))
    return specs


def _print_plan(plan: dict) -> None:
    t = Table(title=f"plan — {plan['verdict']}")
    t.add_column("device"); t.add_column("used", justify="right")
    t.add_column("cap", justify="right"); t.add_column("fill", justify="right")
    t.add_column("segments")
    for s in plan["slots"]:
        segs = "  ".join(f"{x['model'].split(':')[0]}:{x['part']} {x['gb']:.1f}"
                         for x in s["segments"])
        t.add_row(s["name"] if s["kind"] == "ram" else f"GPU {s['index']}",
                  f"{s['used_gb']+s['system_gb']:.1f}",
                  f"{s['capacity_gb']:.1f}", f"{s['pct']:.0f}%", segs)
    con.print(t)
    mt = Table()
    for c in ("model", "ctx", "kv", "weights", "kv_gb", "compute", "total",
              "placement", "notes"):
        mt.add_column(c)
    for m in plan["models"]:
        notes = "; ".join(m["warnings"])
        if not m["downloaded"]:
            notes = (f"will download {m['download_gb']:.1f} GB; " + notes).rstrip("; ")
        mt.add_row(m["name"], f"{m['ctx']:,}", m["kv_type"],
                   f"{m['weights_gb']:.1f}", f"{m['kv_gb']:.2f}",
                   f"{m['compute_gb']:.2f}", f"{m['total_gb']:.1f}",
                   m["placement"], notes)
    con.print(mt)


@app.command()
def fit(names: list[str] = typer.Argument(..., help="model specs (name or name:tag)"),
        ctx: Optional[int] = typer.Option(None, "--ctx", "-c", help="context tokens"),
        ctxs: Optional[list[int]] = typer.Option(None, "--ctxs", help="per-model ctx"),
        kv: Optional[str] = typer.Option(None, "--kv", help="kv cache type"),
        offload: float = typer.Option(1.0, "--offload", "-o", help="GPU layer fraction"),
        parallel: int = typer.Option(1, "--parallel", "-p")):
    """Predict how models land on this hardware."""
    st = State(_cfg())
    specs = _specs(names, ctx, kv, offload, parallel, ctxs)
    try:
        plan = st.plan_for(specs)
    except Exception as e:
        con.print(f"[red]{e}"); raise typer.Exit(1)
    _print_plan(plan)


@app.command()
def verify(names: list[str] = typer.Argument(...),
           ctx: Optional[int] = typer.Option(None, "--ctx", "-c"),
           kv: Optional[str] = typer.Option(None, "--kv"),
           offload: float = typer.Option(1.0, "--offload", "-o"),
           keep: bool = typer.Option(False, "--keep", help="leave models loaded")):
    """Actually load the models and score the prediction."""
    st = State(_cfg())
    specs = _specs(names, ctx, kv, offload, 1)
    try:
        reqs = st.reqs(specs)
        plan = st.plan_for(specs)
    except Exception as e:
        con.print(f"[red]{e}"); raise typer.Exit(1)
    _print_plan(plan)
    con.print("[bold]verifying — loading for real…[/]")
    predicted = st.predicted_vram(plan)
    from .verify import verify as do_verify
    res = do_verify(reqs, predicted, st.ollama,
                    event=lambda e: con.print(f"  [dim]{e.kind}[/] {e.model} {e.msg}"),
                    keep_loaded=keep)
    t = Table(title="verification")
    for c in ("model", "pred vram", "actual", "err %",
              "pred ram", "actual", "err %", "processor", "note"):
        t.add_column(c)
    for r in res["models"]:
        a = r.get("actual") or {}
        p = r.get("predicted") or {}
        t.add_row(r["name"],
                  f"{p.get('vram_gb','?')}" if p else "?",
                  f"{a.get('vram_gb','?')}",
                  f"{r.get('error_pct','?')}",
                  f"{p.get('ram_gb','?')}" if p else "?",
                  f"{a.get('ram_gb','—')}",
                  f"{r.get('ram_error_pct','—')}",
                  str(a.get("processor") or r.get("error") or "?"),
                  r.get("note") or r.get("error") or "")
    con.print(t)
    if res.get("avg_abs_error_pct") is not None:
        con.print(f"avg |err| = {res['avg_abs_error_pct']}%")
    st.db.add_verification(
        {"specs": [s.model_dump() for s in specs], "plan": plan}, res)


@app.command()
def pull(name: str):
    """Pull a model from the registry."""
    cl = _ollama()
    con.print(f"pulling {name}…")
    last = [""]
    def prog(ev):
        st = ev.get("status", "")
        if st != last[0]:
            con.print(f"  {st} {ev.get('completed',0)/1e9:.1f}/{ev.get('total',0)/1e9:.1f} GB"
                      if ev.get("total") else f"  {st}")
            last[0] = st
    try:
        cl.pull(name, prog)
        con.print("[green]done")
    except Exception as e:
        con.print(f"[red]{e}"); raise typer.Exit(1)


@app.command()
def unload(name: str):
    """Evict a model from VRAM."""
    _ollama().unload(name)
    con.print(f"unloaded {name}")


@app.command()
def verifications():
    """Past verify runs."""
    st = State(_cfg())
    t = Table(title="verifications")
    for c in ("id", "when", "models", "avg |err| %"):
        t.add_column(c)
    for v in st.db.verifications():
        names = ", ".join(r["name"] for r in v["results"].get("models", []))
        t.add_row(str(v["id"]),
                  time.strftime("%m-%d %H:%M", time.localtime(v["ts"])),
                  names, str(v["results"].get("avg_abs_error_pct", "?")))
    con.print(t)


if __name__ == "__main__":
    app()
