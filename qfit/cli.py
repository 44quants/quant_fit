# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""qfit — Local Models Sizing. CLI for QuantFit."""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from . import __version__, registry as regmod
from .config import Config, ensure_token, rotate_token
from .hw import detect, ollama_server_env
from .ollama import OllamaClient, registry_name
from .server import ModelSpec, State, port_busy, serve as _serve

app = typer.Typer(help="QuantFit — Local Models Sizing", no_args_is_help=True)
con = Console()


def _cfg() -> Config:
    from .config import load
    return load()


def _ollama() -> OllamaClient:
    return OllamaClient(_cfg().ollama_url)


def _version(on: bool) -> None:
    if on:
        print(f"quantfit {__version__}")
        raise typer.Exit()


@app.callback()
def _main(_: bool = typer.Option(False, "--version", callback=_version,
                                 is_eager=True, help="show version and exit")) -> None:
    pass


@app.command()
def serve(port: int = typer.Option(0, help="override config port (default 8401)"),
          open_: bool = typer.Option(False, "--open", help="open the UI in a browser")):
    """Run the QuantFit daemon (UI + API on :8401)."""
    cfg = _cfg()
    if port:
        cfg.port = port
    if port_busy(cfg.port):
        con.print(f"[red]port {cfg.port} is taken[/] — a daemon already running? "
                  "try `systemctl --user status qfit`, or pick --port")
        raise typer.Exit(1)
    _serve(cfg, open_browser=open_)


@app.command()
def service(action: str = typer.Argument("show", help="show | install | uninstall")):
    """The daemon as a systemd user unit — survives crashes and reboots."""
    from . import service as svc
    if action == "show":
        print(svc.unit_text(), end="")
    elif action == "install":
        try:
            p = svc.install()
        except (OSError, subprocess.CalledProcessError) as e:
            con.print(f"[red]systemd refused[/] — {escape(str(e))}")
            raise typer.Exit(1)
        con.print(f"[green]✓[/] {p} — enabled and started")
        con.print("  one more step, or it stops when you log out:  "
                  "[bold]loginctl enable-linger[/]")
    elif action == "uninstall":
        con.print("[green]✓[/] removed" if svc.uninstall() else "[dim]not installed[/]")
    else:
        con.print("[red]show, install or uninstall[/]")
        raise typer.Exit(2)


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


_LEVEL = {"bad": ("red", "✗"), "warn": ("yellow", "!"), "info": ("blue", "i")}
_STATE = {"confirmed": "[green]in use[/]", "loaded": "[green]loaded[/]",
          "restart": "[yellow]restart needed[/]", "changed": "[yellow]file is newer[/]",
          "rejected": "[red]ignored by ollama[/]", "stopped": "[dim]not running[/]",
          "default": "[dim]default[/]"}


@app.command()
def config(name: Optional[str] = typer.Argument(None, help="one setting, e.g. keep_alive or CUDA_CACHE_PATH"),
           all_: bool = typer.Option(False, "--all", "-a", help="also list settings left at their default"),
           check: bool = typer.Option(False, "--check", help="exit 2 when a check needs attention"),
           as_json: bool = typer.Option(False, "--json", help="machine-readable report")):
    """Every ollama setting, the file it comes from, and what is wrong. Read-only."""
    r = State(_cfg()).ollama_config()
    label = {s["id"]: s["label"] for s in r["sources"]}
    trouble = any(c["level"] != "info" for c in r["checks"])
    rows = r["vars"]
    if name:
        want = name.upper().replace("-", "_")
        rows = ([v for v in rows if v["name"].upper() == want]
                or [v for v in rows if want in v["name"].upper()])
        if not rows:
            con.print(f"[red]no setting matches {escape(name)}[/] — `qfit config --all` lists them")
            raise typer.Exit(1)
    if as_json:
        print(json.dumps({**r, "vars": rows}, indent=2))
    elif name and len(rows) == 1:
        _print_setting(rows[0], label)
    else:
        _print_config(r, rows, label, all_ or bool(name), brief=bool(name))
    if check and trouble:
        raise typer.Exit(2)


def _print_setting(v: dict, label: dict[str, str]) -> None:
    con.print(f"[bold]{v['name']}[/] = " + (escape(v["value"]) if v["set"]
              else f"[dim]{escape(v['running'] or v['default'] or 'not set')} (default)[/]")
              + (f"  [dim]{v['human']}[/]" if v["human"] else ""), highlight=False)
    if v["what"]:
        con.print(f"  {escape(v['what'])}", highlight=False)
    con.print(f"  {_STATE[v['state']]}"
              + (f"  [dim]server reports {escape(v['running'])}[/]" if v["running"] and v["set"] else ""),
              highlight=False)
    for d in reversed(v["defs"]):
        where = (d["source"] if d["source"].startswith("/") else label[d["source"]]) + (
            f":{d['line']}" if d["line"] else "")
        con.print(f"  {'[green]wins[/]      ' if d['wins'] else '[dim]overridden[/]'}  "
                  f"{escape(where)}  {escape(d['value'])}", highlight=False, soft_wrap=True)
    if v["edit"]["cmds"]:
        con.print("  [dim]to change:[/] " + escape(" && ".join(v["edit"]["cmds"])),
                  highlight=False, soft_wrap=True)


def _print_config(r: dict, rows: list[dict], label: dict[str, str],
                  every: bool, brief: bool) -> None:
    s, c = r["service"], r["cuda_cache"]
    if not brief:
        up = (f"running since {datetime.fromtimestamp(s['since']):%Y-%m-%d %H:%M}"
              if s["since"] else "running") if s["running"] else "[red]not running[/]"
        con.print(f"[bold]{s['unit'] or 'ollama'}[/]  {up}"
                  + (f"  [dim]as {s['user']}, pid {s['pid']}[/]" if s["pid"] and s["user"] else "")
                  + ("" if s["network_open"] is None or not s["running"] else "  [yellow]open to the network[/]"
                     if s["network_open"] else "  [green]only this machine can reach it[/]"),
                  highlight=False)
        for x in r["checks"]:
            col, mark = _LEVEL[x["level"]]
            con.print(f"[{col}]{mark}[/] {escape(x['title'])}\n  [dim]{escape(x['detail'])}[/]", highlight=False)
            for cmd in x["cmds"]:
                con.print(f"    {escape(cmd)}", highlight=False, soft_wrap=True)
        con.print("\n[dim]read in this order, the last one wins:[/]")
        for i, x in enumerate(r["sources"]):
            n = f"{x['wins']} in effect" + (f", {x['sets'] - x['wins']} overridden" if x["sets"] > x["wins"] else "")
            n += "".join(f", adds {f}" for f in x["includes"])
            con.print(f"  {i}. {x['path'] or x['label']}  [dim]{n if x['exists'] else 'missing'}[/]",
                      highlight=False, soft_wrap=True)
        if c["path"]:
            used = f"{c['used_bytes'] / 1e6:.0f} MB used of {c['effective_limit_bytes'] / 1024**3:g} GiB" \
                if c["used_bytes"] is not None else "size unknown"
            con.print(f"\n[dim]CUDA kernel cache:[/] {escape(c['path'])}  "
                      + (used if c["exists"] else "[red]missing[/]" if c["exists"] is False else used), highlight=False)
        con.print()
    t = Table(box=None, padding=(0, 2, 0, 0), header_style="dim")
    t.add_column("setting", no_wrap=True)
    t.add_column("value", overflow="fold")
    t.add_column("from", no_wrap=True)
    t.add_column("status", no_wrap=True)
    for g in r["groups"]:
        mine = [v for v in rows if v["group"] == g["id"] and (v["set"] or every)]
        if mine:
            t.add_row(f"[magenta]{g['title']}[/]")
        for v in mine:
            line = next((d["line"] for d in v["defs"] if d["wins"]), None)
            shown = v["value"] if v["set"] else (v["running"] or v["default"] or "—")
            t.add_row(f"  {v['name']}", Text(shown + (f"  ({v['human']})" if v["human"] else ""),
                                             style="" if v["set"] else "dim", overflow="fold"),
                      label[v["source"]] + (f":{line}" if line else ""), _STATE[v["state"]])
    con.print(t)
    if not brief:
        con.print("[dim]qfit config NAME explains one setting · --all adds defaults · --json for scripts[/]")


@app.command()
def models():
    """List local models with arch + resident state."""
    st = State(_cfg())
    try:
        tags = st.tags(max_age=0)
    except Exception as e:
        con.print(f"[red]ollama unreachable: {escape(str(e))}")
        raise typer.Exit(1)
    ps = {p["name"] for p in st._occupancy()[0]}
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
    """What's loaded right now: ollama models, llama.cpp and Basalt servers."""
    from .runtimes import BasaltProvider, LlamaCppProvider
    enabled = set(_cfg().runtime_providers)
    servers = [i for p in (LlamaCppProvider(), BasaltProvider()) if p.name in enabled
               for i in p.instances()]
    try:
        rows = _ollama().ps()
    except Exception as e:
        con.print(f"[red]ollama unreachable: {escape(str(e))}")
        if not servers:
            raise typer.Exit(1)
        rows = []
    if not rows and not servers:
        con.print("[dim]nothing is loaded"); return
    t = Table()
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
    for s in servers:           # GiB measured, shown in GB like ollama's
        gb = 1024 ** 3 / 1e9
        t.add_row(escape(s.name), f"{s.size_gb * gb:.1f} GB", f"{s.vram_gb * gb:.1f} GB",
                  str(s.context_length or "?"), s.processor,
                  f"{s.provider}, {s.status}")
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
        con.print(f"[red]registry unreachable: {escape(str(e))}"); raise typer.Exit(1)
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
        con.print(f"[red]registry unreachable: {escape(str(e))}"); raise typer.Exit(1)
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


_HUES = ("cyan", "magenta", "bright_blue", "green", "yellow", "bright_red")
_BAR = 44


def _bar(slot: dict, hue: dict[str, str]) -> Text:
    """One memory device as a strip: dim = taken already, color = a model."""
    cap = slot["capacity_gb"] or 1
    t, at, filled = Text(), 0.0, 0
    for gb, style, ch in ([(slot["system_gb"], "bright_black", "▒")]
                          + [(x["gb"], hue[x["model"]], "█") for x in slot["segments"]]):
        at += gb
        cells = min(_BAR, round(_BAR * at / cap)) - filled
        if cells > 0:
            t.append(ch * cells, style=style)
            filled += cells
    t.append("·" * (_BAR - filled), style="bright_black")
    return t


def _print_plan(plan: dict) -> None:
    hue = {m["name"]: _HUES[i % len(_HUES)] for i, m in enumerate(plan["models"])}
    good = plan["verdict"] == "fits on GPU"
    con.print(Text(plan["verdict"], style="bold " + (
        "green" if good else "yellow" if plan["fits"] else "red")))
    con.print()
    for s in plan["slots"]:
        used = s["used_gb"] + s["system_gb"]
        label = "RAM  " if s["kind"] == "ram" else f"GPU {s['index']}"
        over = "  [red]over capacity[/]" if used > s["capacity_gb"] else ""
        con.print(Text(f"  {label} "), _bar(s, hue),
                  f" {used:5.1f} / {s['capacity_gb']:.1f} GiB{over}", sep="",
                  highlight=False)
    con.print()
    kvs = {m["kv_type"] for m in plan["models"]}
    t = Table(box=None, padding=(0, 1, 0, 1), header_style="dim")
    t.add_column("model", no_wrap=True, overflow="ellipsis", min_width=16)
    for c in ("ctx", "weights", f"kv {kvs.pop()}" if len(kvs) == 1 else "kv",
              "compute", "total"):
        t.add_column(c, justify="right", no_wrap=True)
    t.add_column("lands on", no_wrap=True)
    for m in plan["models"]:
        x = f" ×{m['count']}" if m["count"] > 1 else ""
        t.add_row(Text(f"█ {m['name']}{x}", style=hue[m["name"]]),
                  f"{m['ctx']:,}", f"{m['weights_gb']:.1f}",
                  f"{m['kv_gb']:.2f}" + (f" [dim]{m['kv_type']}[/]" if len(kvs) else ""),
                  f"{m['compute_gb']:.2f}", f"[bold]{m['total_gb']:.1f}[/]",
                  m["placement"])
    con.print(t)
    for m in plan["models"]:
        notes = list(m["warnings"])
        if not m["downloaded"]:
            notes.insert(0, f"not pulled yet, {m['download_gb']:.1f} GB to download")
        for n in notes:
            con.print(f"  [dim]{escape(m['name'])}: {escape(n)}[/]", highlight=False)


@app.command()
def fit(names: list[str] = typer.Argument(..., help="model specs (name or name:tag)"),
        ctx: Optional[int] = typer.Option(None, "--ctx", "-c", help="context tokens"),
        ctxs: Optional[list[int]] = typer.Option(None, "--ctxs", help="per-model ctx"),
        kv: Optional[str] = typer.Option(None, "--kv", help="kv cache type"),
        offload: float = typer.Option(1.0, "--offload", "-o", help="GPU layer fraction"),
        parallel: int = typer.Option(1, "--parallel", "-p"),
        as_json: bool = typer.Option(False, "--json", help="machine-readable plan")):
    """Predict how models land on this hardware. Exit code 2 when they don't fit."""
    st = State(_cfg())
    specs = _specs(names, ctx, kv, offload, parallel, ctxs)
    try:
        plan = st.plan_for(specs)
    except Exception as e:
        con.print(f"[red]{escape(str(e))}"); raise typer.Exit(1)
    if as_json:
        print(json.dumps(plan, indent=2))
    else:
        _print_plan(plan)
    if not plan["fits"]:
        raise typer.Exit(2)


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
        con.print(f"[red]{escape(str(e))}"); raise typer.Exit(1)
    _print_plan(plan)
    con.print("[bold]verifying — loading for real…[/]")
    predicted = st.predicted_vram(plan)
    from .verify import verify as do_verify
    res = do_verify(reqs, predicted, st.ollama,
                    event=lambda e: con.print(f"  [dim]{e.kind}[/] {e.model} {e.msg}"),
                    keep_loaded=keep)
    t = Table(box=None, padding=(0, 1, 0, 1), header_style="dim")
    t.add_column("model", no_wrap=True, overflow="ellipsis", min_width=16)
    for c in ("vram plan", "real", "err", "ram plan", "real"):
        t.add_column(c, justify="right", no_wrap=True)
    t.add_column("ran on", no_wrap=True)
    num = lambda x: "—" if x is None else f"{x:.1f}"
    for r in res["models"]:
        a, p = r.get("actual") or {}, r.get("predicted") or {}
        e = r.get("error_pct")
        hue = "dim" if e is None else "green" if abs(e) < 8 else "yellow" if abs(e) < 20 else "red"
        t.add_row(r["name"], num(p.get("vram_gb")), num(a.get("vram_gb")),
                  f"[{hue}]{'—' if e is None else f'{e:+.0f}%'}[/]",
                  num(p.get("ram_gb")), num(a.get("ram_gb")),
                  str(a.get("processor") or "—"))
    con.print(t)
    for r in res["models"]:
        for n in filter(None, (r.get("error"), r.get("note"))):
            con.print(f"  [dim]{escape(r['name'])}: {escape(n)}[/]", highlight=False)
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
        con.print(f"[red]{escape(str(e))}"); raise typer.Exit(1)


@app.command()
def unload(name: str):
    """Evict a model from VRAM."""
    if not _ollama().unload(name):
        con.print(f"[red]ollama refused to unload {escape(name)}[/] — is it running?")
        raise typer.Exit(1)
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
