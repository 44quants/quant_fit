# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where does each ollama setting come from? Read-only.

ollama has no config file. Its settings are environment variables, and on a
systemd machine they are spread over the unit, its drop-ins and any number of
EnvironmentFiles. This module reads them all, keeps file and line for every
definition, applies systemd's precedence and compares the outcome with what
the running server says it uses.

systemd's order, weakest first:
  built-in default < Environment= (unit, then drop-ins) < EnvironmentFile=
(in the order listed). An EnvironmentFile beats every Environment= line, also
one in a drop-in that was read later.

The server's side comes from /proc/<pid>/environ when readable, else from the
"server config" line ollama logs at startup. That line holds *parsed* values,
so it also exposes settings ollama rejected.
"""
from __future__ import annotations

import difflib
import grp
import ipaddress
import os
import pwd
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

from .hw import _cached, _run

UNIT = "ollama"
DEFAULT_CONF = "/etc/ollama.conf"
GIB = 1024 ** 3
CUDA_CACHE_CAP = 4 * GIB        # NVIDIA: "4294967296 (4 GiB) is the maximum size"
CUDA_CACHE_DEFAULT = GIB

GROUPS = [("storage", "Storage"), ("network", "Network"),
          ("memory", "Memory & context"), ("sched", "Loading & scheduling"),
          ("cache", "CUDA kernel cache"), ("gpu", "GPU runtime"),
          ("log", "Logging & misc"), ("other", "Other")]

# name: (group, kind, default, what it does)
KNOWN: dict[str, tuple[str, str, str, str]] = {
    "OLLAMA_MODELS": ("storage", "str", "~/.ollama/models", "Folder that holds the model files."),
    "HOME": ("storage", "str", "", "The server's home folder. ollama keeps its keys in .ollama below it."),
    "OLLAMA_NOPRUNE": ("storage", "bool", "false", "Skip the automatic clean-up of unused model files."),
    "OLLAMA_MAX_TRANSFER_STREAMS": ("storage", "int", "4", "Parallel streams when pulling safetensors models."),
    "OLLAMA_HOST": ("network", "host", "127.0.0.1:11434", "Address and port the server listens on. The API has no password."),
    "OLLAMA_ORIGINS": ("network", "list", "", "Extra web origins allowed to call the API."),
    "OLLAMA_REMOTES": ("network", "list", "ollama.com", "Hosts that remote models may come from."),
    "OLLAMA_NO_CLOUD": ("network", "bool", "false", "Turn off cloud models and web search."),
    "OLLAMA_API_KEY": ("network", "str", "", "Key for ollama.com. The server never logs it."),
    "OLLAMA_CONTEXT_LENGTH": ("memory", "int", "by VRAM", "Context for requests that don't ask for one. A default, not a limit."),
    "OLLAMA_KV_CACHE_TYPE": ("memory", "str", "f16", "Precision of the KV cache: f16, q8_0 or q4_0. Lower saves VRAM."),
    "OLLAMA_FLASH_ATTENTION": ("memory", "bool", "auto", "Faster attention. Needed for a quantized KV cache."),
    "OLLAMA_GPU_OVERHEAD": ("memory", "int", "0", "Bytes of VRAM per GPU that ollama leaves free."),
    "LLAMA_ARG_FIT": ("memory", "str", "on", "llama.cpp's own fitting of unset memory options."),
    "LLAMA_ARG_FIT_TARGET": ("memory", "int", "", "MiB of VRAM llama.cpp's fit keeps free per GPU."),
    "OLLAMA_KEEP_ALIVE": ("sched", "duration", "5m", "How long an idle model stays loaded. -1 = forever, 0 = unload at once."),
    "OLLAMA_LOAD_TIMEOUT": ("sched", "duration", "5m", "Give up on a load that stalls this long."),
    "OLLAMA_MAX_LOADED_MODELS": ("sched", "int", "3 per GPU", "Models kept in memory at the same time."),
    "OLLAMA_NUM_PARALLEL": ("sched", "int", "1", "Requests one model serves at once. Each gets its own context."),
    "OLLAMA_MAX_QUEUE": ("sched", "int", "512", "Waiting requests before ollama answers 503."),
    "OLLAMA_SCHED_SPREAD": ("sched", "bool", "false", "Always spread a model over all GPUs."),
    "OLLAMA_LLM_LIBRARY": ("gpu", "str", "", "Force one backend library instead of detecting it."),
    "OLLAMA_IGPU_ENABLE": ("gpu", "bool", "", "Use integrated GPUs too."),
    "OLLAMA_VULKAN": ("gpu", "bool", "true", "Allow the Vulkan backend."),
    "CUDA_CACHE_PATH": ("cache", "str", "~/.nv/ComputeCache", "Folder for compiled GPU kernels. If it is missing or not writable, every load recompiles them (~50 s)."),
    "CUDA_CACHE_MAXSIZE": ("cache", "bytes", "1 GiB", "Size limit of that folder. NVIDIA's maximum is 4 GiB."),
    "CUDA_CACHE_DISABLE": ("cache", "bool", "0", "1 turns the kernel cache off."),
    "CUDA_VISIBLE_DEVICES": ("gpu", "str", "all", "GPUs the server may use, in this order."),
    "CUDA_DEVICE_ORDER": ("gpu", "str", "FASTEST_FIRST", "How GPUs are numbered. PCI_BUS_ID matches nvidia-smi."),
    "CUDA_LAUNCH_BLOCKING": ("gpu", "bool", "0", "1 waits for each kernel. Debugging only, slow."),
    "CUDA_MODULE_LOADING": ("gpu", "str", "LAZY", "Load GPU code on first use (LAZY) or at start (EAGER)."),
    "CUDA_MODULE_DATA_LOADING": ("gpu", "str", "as CUDA_MODULE_LOADING", "The same choice for the data of GPU modules."),
    "NVIDIA_VISIBLE_DEVICES": ("gpu", "str", "", "Read by the NVIDIA container toolkit only."),
    "NVIDIA_DRIVER_CAPABILITIES": ("gpu", "str", "", "Read by the NVIDIA container toolkit only."),
    "OLLAMA_DEBUG": ("log", "debug", "0", "Extra log output: 1 = debug, 2 = trace."),
    "OLLAMA_NOHISTORY": ("log", "bool", "false", "Don't keep the history of the `ollama run` prompt."),
    "CUDA_LOG_FILE": ("log", "str", "", "File for CUDA's error messages."),
}
_OURS = re.compile(r"^(OLLAMA_|CUDA_|NVIDIA_|LLAMA_ARG_|GGML_|HSA_|HIP_|ROCR_|GPU_DEVICE_|"
                   r"(HTTPS?|NO)_PROXY$|(https?|no)_proxy$|HOME$)")
_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSW", re.I)


# ------------------------------------------------------------------ parsing

def _logical_lines(text: str):
    """(line number, text) with backslash continuations joined."""
    buf, start = "", 0
    for n, raw in enumerate(text.splitlines(), 1):
        if not buf:
            start = n
            if raw.lstrip().startswith(("#", ";")):
                continue
        if raw.endswith("\\"):
            buf += raw[:-1] + " "
            continue
        yield start, (buf + raw).strip()
        buf = ""
    if buf:
        yield start, buf.strip()


def parse_env_file(text: str) -> list[tuple[str, str, int]]:
    """systemd's EnvironmentFile format → [(name, value, line)]."""
    out = []
    for n, line in _logical_lines(text):
        k, eq, v = line.partition("=")
        k, v = k.strip(), v.strip()
        if not eq or not re.fullmatch(r"[A-Za-z_]\w*", k):
            continue
        if len(v) > 1 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out.append((k, v, n))
    return out


def parse_unit(text: str) -> list[tuple[str, str, int]]:
    """[Service] directives of a unit or drop-in → [(directive, value, line)]."""
    out, section = [], ""
    for n, line in _logical_lines(text):
        if line.startswith("["):
            section = line
        elif section == "[Service]" and "=" in line:
            k, _, v = line.partition("=")
            out.append((k.strip(), v.strip(), n))
    return out


def _words(s: str) -> list[str]:
    try:
        return shlex.split(s)
    except ValueError:
        return s.split()


def parse_go_map(line: str) -> dict[str, str]:
    """env="map[A:1 B:[x y] C:]" from ollama's startup line."""
    m = re.search(r'env="?map\[(.*)\]"?\s*$', line.strip())
    if not m:
        return {}
    out: dict[str, str] = {}
    key, depth = None, 0
    for tok in m.group(1).split(" "):
        k = re.match(r"([A-Za-z_]\w*):(.*)$", tok) if depth == 0 else None
        if k:
            key, val = k.groups()
            out[key] = val
        elif key:
            val = tok
            out[key] += " " + tok
        else:
            continue
        depth += val.count("[") - val.count("]")
    return out


# ------------------------------------------------------------------ values

def seconds(v: str) -> float | None:
    """Go duration or plain seconds; negative = forever; None = not valid."""
    v = v.strip()
    if re.fullmatch(r"[+-]?\d+", v):
        n = float(v)
    else:
        if not re.fullmatch(r"[+-]?(\d+(\.\d+)?(ns|us|µs|ms|s|m|h))+", v):
            return None
        unit = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1, "m": 60, "h": 3600}
        n = sum(float(a) * unit[u] for a, _, u in
                re.findall(r"(\d+(\.\d+)?)(ns|us|µs|ms|s|m|h)", v))
        n = -n if v.startswith("-") else n
    return float("inf") if n < 0 or n > 1e9 else n


def truthy(v: str) -> bool:
    """Go's ParseBool; ollama reads anything it can't parse as true."""
    return v.strip() not in ("0", "f", "F", "false", "FALSE", "False", "")


def _host(v: str) -> str:
    v = v.strip()
    scheme, sep, rest = v.partition("://")
    if not sep:
        scheme, rest = "http", v
    rest = rest.split("/")[0]
    h, colon, p = rest.rpartition(":")
    if not colon or p.endswith("]") or not p.isdigit():
        h, p = rest, {"http": "80", "https": "443"}.get(scheme, "11434") if sep else "11434"
    return f"{scheme}://{h or '0.0.0.0'}:{p}"


def _norm(kind: str, v: str) -> Any:
    if kind == "duration":
        return seconds(v)
    if kind == "bool":
        return truthy(v)
    if kind in ("int", "bytes"):
        return int(v) if re.fullmatch(r"\d+", v.strip()) else None
    if kind == "host":
        return _host(v)
    if kind == "debug":
        return {"1": "DEBUG", "true": "DEBUG", "2": "TRACE", "DEBUG": "DEBUG",
                "TRACE": "TRACE", "DEBUG-4": "TRACE"}.get(v, "INFO")
    return v


def _same(kind: str, conf: str, running: str) -> bool:
    if kind == "list":          # the server adds its own defaults
        have = running.strip("[]").split()
        return all(x.strip() in have for x in conf.split(",") if x.strip())
    a = _norm(kind, conf)
    return a is not None and a == _norm(kind, running)


def _mask(name: str, v: str) -> str:
    if _SECRET.search(name) and v:
        return "•••"
    return re.sub(r"(://)[^/@\s]+@", r"\1•••@", v)


def human(name: str, v: str) -> str:
    """The value as an admin would say it; '' when that adds nothing."""
    kind = KNOWN.get(name, ("", "str"))[1]
    if kind == "bool":
        return "" if v.lower() in ("true", "false") else "on" if truthy(v) else "off"
    n = _norm(kind, v)
    if kind == "duration" and n == float("inf"):
        return "forever"
    if kind == "bytes" and n is not None:
        return f"{n / GIB:g} GiB" if n >= GIB else f"{n / 1024**2:g} MiB"
    if name == "OLLAMA_GPU_OVERHEAD" and n:
        return f"{n / GIB:.2g} GiB"
    if name == "OLLAMA_CONTEXT_LENGTH" and n:
        return f"{n / 2**20:g}M tokens" if n >= 2**20 else f"{n / 1024:g}k tokens"
    return ""


# ------------------------------------------------------------------ system

def _read(p: str) -> tuple[str | None, float]:
    try:
        return Path(p).read_text(errors="replace"), os.stat(p).st_mtime
    except OSError:
        try:
            return None, os.stat(p).st_mtime
        except OSError:
            return None, 0.0


_PROPS = ("LoadState,ActiveState,UnitFileState,NeedDaemonReload,FragmentPath,DropInPaths,"
          "MainPID,User,ExecMainStartTimestamp,InvocationID,Environment,RequiresMountsFor")


def _show() -> dict[str, str]:
    out = _run(["systemctl", "show", UNIT, "--timestamp=unix", "-p", _PROPS], 5) or ""
    return dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)


def _serve_pid() -> int:
    """An `ollama serve` that systemd doesn't manage (macOS app, tmux, …)."""
    try:
        for p in Path("/proc").iterdir():
            if p.name.isdigit():
                try:
                    a = (p / "cmdline").read_bytes().split(b"\0")
                except OSError:
                    continue
                if len(a) > 1 and a[0].rsplit(b"/", 1)[-1] == b"ollama" and a[1] in (b"serve", b"start"):
                    return int(p.name)
    except OSError:
        pass
    return 0


def _proc_env(pid: int) -> dict[str, str] | None:
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    return dict(x.split("=", 1) for x in raw.decode("utf-8", "replace").split("\0") if "=" in x)


def _logged_env(invocation: str) -> dict[str, str]:
    """What the running server printed about itself when it started."""
    if not re.fullmatch(r"[0-9a-f]{32}", invocation):
        return {}
    out = _run(["journalctl", f"_SYSTEMD_INVOCATION_ID={invocation}", "-o", "cat", "--no-pager",
                "-q", "-n", "1", "-g", 'msg="server config"'], 5)
    return parse_go_map(out or "")


def listeners(port: int, root: str = "/proc/net") -> list[str] | None:
    """Local addresses with a listening socket on `port`, from the kernel.
    None = can't tell (not Linux)."""
    out, seen = set(), False
    for name, width in (("tcp", 4), ("tcp6", 16)):
        try:
            lines = Path(root, name).read_text().splitlines()[1:]
        except OSError:
            continue
        seen = True
        for ln in lines:
            f = ln.split()
            addr, _, p = f[1].partition(":")
            if f[3] == "0A" and int(p, 16) == port:
                raw = bytes.fromhex(addr)       # 32-bit words, little endian
                raw = b"".join(raw[i:i + 4][::-1] for i in range(0, width, 4))
                out.add(str(ipaddress.ip_address(raw)))
    return sorted(out) if seen else None


def _loopback(host: str) -> bool:
    """Is an OLLAMA_HOST value or address reachable from this machine only?"""
    h = _host(host).split("://", 1)[1].rsplit(":", 1)[0].strip("[]") if "::" not in host or "//" in host else host.strip("[]")
    if h == "localhost":
        return True
    try:
        a = ipaddress.ip_address(h)
    except ValueError:
        return False
    return (getattr(a, "ipv4_mapped", None) or a).is_loopback


def _mount(path: str) -> dict[str, str]:
    """Filesystem holding `path`: {mount, device, fstype}."""
    best = {"mount": "/", "device": "", "fstype": ""}
    try:
        for ln in Path("/proc/mounts").read_text().splitlines():
            dev, mnt, typ = ln.split()[:3]
            mnt = mnt.replace("\\040", " ")
            if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(best["mount"]):
                best = {"mount": mnt, "device": dev, "fstype": typ}
    except (OSError, ValueError):
        pass
    return best


def _can_write(st: os.stat_result, user: str) -> bool | None:
    """May `user` create files in that folder? None = no such user here."""
    try:
        u = pwd.getpwnam(user) if user else pwd.getpwuid(os.getuid())
        gids = os.getgrouplist(u.pw_name, u.pw_gid)
    except (KeyError, OSError):
        return None
    if u.pw_uid == 0:
        return True
    need = 0o300 if st.st_uid == u.pw_uid else 0o030 if st.st_gid in gids else 0o003
    return st.st_mode & need == need


def _owner(st: os.stat_result) -> str:
    try:
        return f"{pwd.getpwuid(st.st_uid).pw_name}:{grp.getgrgid(st.st_gid).gr_name}"
    except KeyError:
        return f"{st.st_uid}:{st.st_gid}"


def _cuda_used(p: Path) -> int | None:
    """Bytes in the kernel cache. CUDA keeps the total in .metadata (u64),
    readable even though the entries belong to the ollama user."""
    try:
        raw = (p / ".metadata").read_bytes()
        if len(raw) >= 8:
            return int.from_bytes(raw[:8], "little")
    except OSError:
        pass
    try:
        return 0 if not any(p.iterdir()) else None
    except OSError:
        return None


def cuda_cache(env: dict[str, str], user: str = "") -> dict[str, Any]:
    path = env.get("CUDA_CACHE_PATH") or (
        env["HOME"].rstrip("/") + "/.nv/ComputeCache" if env.get("HOME") else "")
    limit = _norm("bytes", env.get("CUDA_CACHE_MAXSIZE", "")) or CUDA_CACHE_DEFAULT
    out: dict[str, Any] = {
        "path": path, "explicit": bool(env.get("CUDA_CACHE_PATH")),
        "enabled": not truthy(env.get("CUDA_CACHE_DISABLE", "0")),
        "limit_bytes": limit, "effective_limit_bytes": min(limit, CUDA_CACHE_CAP),
        "exists": None, "writable": None, "owner": "", "used_bytes": None, "last_write": None}
    if not path:
        return out
    p = Path(path)
    try:
        st = p.stat()
        out.update(exists=p.is_dir(), owner=_owner(st), writable=_can_write(st, user),
                   used_bytes=_cuda_used(p))
        with_meta = p / ".metadata"
        out["last_write"] = with_meta.stat().st_mtime
    except FileNotFoundError:
        out["exists"] = out["exists"] or False
    except OSError:             # a parent folder is private: can't tell
        pass
    out.update(_mount(path))
    out["system_disk"] = out["device"] == _mount("/")["device"]
    for at in (p, *p.parents):
        try:
            out["disk_free_bytes"] = shutil.disk_usage(at).free
            break
        except OSError:
            continue
    return out


# ------------------------------------------------------------------ sources

def _source(kind: str, path: str, label: str = "") -> dict[str, Any]:
    text, mtime = _read(path) if path else (None, 0.0)
    return {"id": path or kind, "kind": kind, "path": path,
            "label": label or Path(path).name, "exists": bool(mtime),
            "readable": text is not None, "mtime": mtime or None,
            "vendor": path.startswith(("/usr/", "/lib/")), "includes": [], "_text": text or ""}


def _collect(conf_path: str) -> tuple[dict, list[dict], dict[str, list[dict]]]:
    """(systemd properties, sources weakest first, name → definitions in the
    order they apply). The last active definition wins."""
    show = _cached("ollama_show", 5, _show)
    loaded = show.get("LoadState", "loaded" if show.get("Environment") else "") == "loaded"
    units = []
    if loaded:
        if show.get("FragmentPath"):
            units.append(_source("unit", show["FragmentPath"]))
        units += [_source("dropin", p) for p in _words(show.get("DropInPaths", ""))]
    defs: dict[str, list[dict]] = {}
    files: list[str] = []

    def add(name: str, value: str, src: str, line: int | None) -> None:
        defs.setdefault(name, []).append(
            {"source": src, "line": line, "value": value, "active": True})

    for u in units:
        for key, val, line in parse_unit(u["_text"]):
            if key == "Environment" and not val:            # empty = start over
                for ds in defs.values():
                    for d in ds:
                        d["active"] = False
            elif key == "Environment":
                for w in _words(val):
                    k, eq, v = w.partition("=")
                    if eq:
                        add(k, v, u["id"], line)
            elif key == "EnvironmentFile":
                files = [*files, val.lstrip("-")] if val else []
                if val:
                    u["includes"].append(val.lstrip("-"))
    # systemd's own view fills in what we couldn't read, and %-specifiers
    for w in _words(show.get("Environment", "")) if loaded else []:
        k, eq, v = w.partition("=")
        live = [d for d in defs.get(k, []) if d["active"]]
        if eq and not live:
            if not any(s["id"] == "systemd" for s in units):
                units.append({**_source("dropin", "", "systemd"), "id": "systemd"})
            add(k, v, "systemd", None)
        elif eq and "%" in live[-1]["value"]:
            live[-1]["value"] = v
    # qfit's own ollama_conf only counts when the unit doesn't settle it
    if conf_path not in files and (not loaded or conf_path != DEFAULT_CONF):
        files.append(conf_path)
    envs = [_source("envfile", p) for p in files]
    for e in envs:
        for k, v, line in parse_env_file(e["_text"]):
            add(k, v, e["id"], line)
    return show if loaded else {}, units + envs, defs


def _winner(ds: list[dict]) -> dict | None:
    return next((d for d in reversed(ds) if d["active"]), None)


def server_env(conf_path: str = DEFAULT_CONF) -> dict[str, str]:
    """OLLAMA_* as configured. Cheap: the UI polls it."""
    _, _, defs = _collect(conf_path)
    if not defs:
        pid = _cached("ollama_pid", 30, _serve_pid)
        env = (_proc_env(pid) if pid else None) or {}
        return {k: v for k, v in env.items() if k.startswith("OLLAMA_")}
    return {k: w["value"] for k, ds in defs.items()
            if k.startswith("OLLAMA_") and (w := _winner(ds))}


# ------------------------------------------------------------------ report

def report(conf_path: str = DEFAULT_CONF, ollama_url: str = "",
           n_gpus: int | None = None) -> dict[str, Any]:
    show, sources, defs = _collect(conf_path)
    pid = int(show.get("MainPID") or 0) or _cached("ollama_pid", 30, _serve_pid)
    ts = show.get("ExecMainStartTimestamp", "").lstrip("@")
    since = float(ts) if ts.isdigit() and int(ts) else None
    if not since and pid:
        try:
            since = os.stat(f"/proc/{pid}").st_mtime
        except OSError:
            pass
    raw = _proc_env(pid) if pid else None
    logged = _cached(f"ollama_log:{show.get('InvocationID')}", 600 if pid else 5,
                     lambda: _logged_env(show.get("InvocationID", ""))) if pid else {}
    if raw:                     # started by hand: the process is the source
        extra = {k: v for k, v in raw.items() if _OURS.match(k) and k != "HOME" and not _winner(defs.get(k, []))}
        if extra:
            sources.append({**_source("process", "", "process env"), "id": "process", "exists": True, "readable": True})
            for k, v in extra.items():
                defs.setdefault(k, []).append({"source": "process", "line": None, "value": v, "active": True})
    by_id = {s["id"]: s for s in sources}
    if since:
        for s in sources:
            s["changed_since_start"] = bool(s["mtime"] and s["mtime"] > since + 1)

    rows = []
    for name in [*KNOWN, *sorted(k for k in {*defs, *logged} if k not in KNOWN and _OURS.match(k))]:
        group, kind, default, what = KNOWN.get(name, ("other", "str", "", ""))
        ds = defs.get(name, [])
        w = _winner(ds)
        run = raw.get(name) if raw is not None else logged.get(name)
        state = "default"
        if w:
            newer = by_id[w["source"]].get("changed_since_start")
            if not pid:
                state = "stopped"
            elif run is None:
                state = "changed" if newer else "loaded"
            elif _same(kind, w["value"], run):
                state = "confirmed"
            else:
                state = "restart" if newer else "rejected"
        elif not run and name not in KNOWN:
            continue
        rows.append({
            "name": name, "group": group, "kind": kind, "what": what, "default": default,
            "set": bool(w), "value": _mask(name, w["value"]) if w else None,
            "human": human(name, w["value"]) if w else "",
            "source": w["source"] if w else "default",
            "running": _mask(name, run) if run else None, "state": state,
            "defs": [{**d, "value": _mask(name, d["value"]), "wins": d is w} for d in ds],
            "edit": _edit(name, w, sources, defs)})
    env = {k: w["value"] for k, ds in defs.items() if (w := _winner(ds))}
    user = show.get("User", "")
    cache = cuda_cache(env, user)
    for s in sources:
        s["sets"] = sum(any(d["source"] == s["id"] for d in r["defs"]) for r in rows)
        s["wins"] = sum(r["source"] == s["id"] for r in rows)
        s.pop("_text", None)
    port = _host(env.get("OLLAMA_HOST") or "127.0.0.1").rsplit(":", 1)[-1]
    listen = listeners(int(port)) if pid else []
    service = {
        "unit": f"{UNIT}.service" if show else "", "running": bool(pid), "pid": pid or None,
        "active": show.get("ActiveState", ""), "enabled": show.get("UnitFileState", ""),
        "user": user, "since": since, "need_reload": show.get("NeedDaemonReload") == "yes",
        "listen": listen, "network_open": None if listen is None else any(not _loopback(a) for a in listen),
        "evidence": "process" if raw is not None else "log" if logged else ""}
    return {
        "ts": time.time(), "service": service,
        "sources": [{"id": "default", "kind": "default", "label": "built-in", "path": "", "exists": True,
                     "readable": True, "mtime": None, "vendor": True, "includes": [], "sets": 0,
                     "wins": sum(not r["set"] for r in rows)}, *sources],
        "groups": [{"id": g, "title": t} for g, t in GROUPS], "vars": rows, "cuda_cache": cache,
        "checks": _checks(rows, by_id, env, service, cache, show, logged or raw or {}, ollama_url, n_gpus)}


RESTART = f"sudo systemctl restart {UNIT}"


def _open(s: dict) -> list[str]:
    return [f"sudo systemctl edit {UNIT}" if s["kind"] == "dropin" else f"sudoedit {shlex.quote(s['path'])}"]


def _edit(name: str, w: dict | None, sources: list[dict], defs: dict) -> dict[str, Any]:
    """The file to change so that the change actually wins."""
    files = [s for s in sources if s["kind"] == "envfile" and s["exists"]]
    src = next((s for s in sources if w and s["id"] == w["source"]), None)
    dropin = src and src["kind"] == "dropin" and not src["vendor"]
    if src in files:
        path = src["id"]
    elif files and not dropin and name != "HOME":   # join the variables it belongs with
        pre = name.split("_")[0] + "_"
        path = max(files, key=lambda s: sum(d["source"] == s["id"] for k, ds in defs.items()
                                            if k.startswith(pre) for d in ds))["id"]
    elif any(s["kind"] in ("unit", "dropin") for s in sources):
        return {"path": (src["path"] if dropin else "")
                or f"/etc/systemd/system/{UNIT}.service.d/override.conf",
                "cmds": [f"sudo systemctl edit {UNIT}", RESTART]}
    else:
        return {"path": "", "cmds": []}
    return {"path": path, "cmds": [f"sudoedit {shlex.quote(path)}", RESTART]}


def _checks(rows, by_id, env, service, cache, show, running, url, n_gpus) -> list[dict]:
    out: list[dict] = []

    def add(level: str, id_: str, title: str, detail: str, cmds=(), names=()) -> None:
        out.append({"level": level, "id": id_, "title": title, "detail": detail,
                    "cmds": list(cmds), "vars": list(names)})

    lab = lambda i: by_id[i]["label"] if i in by_id else "built-in"
    if not service["running"]:
        add("bad", "down", "ollama is not running",
            "These are the settings it will start with.",
            [f"sudo systemctl start {UNIT}"] if service["unit"] else [])
    if service["need_reload"]:
        add("warn", "reload", "systemd has not read your latest edit",
            "The unit or a drop-in changed on disk after systemd loaded it.",
            ["sudo systemctl daemon-reload", RESTART])
    stale = [r for r in rows if r["state"] == "restart"]
    maybe = [r for r in rows if r["state"] == "changed"]
    if stale:
        add("warn", "restart", "Restart needed",
            "Changed in the files, but the running server still uses the old value: "
            + ", ".join(f"{r['name']} ({r['running']} → {r['value']})" for r in stale) + ".",
            [RESTART], [r["name"] for r in stale])
    elif maybe:
        files = sorted({lab(r["source"]) for r in maybe})
        add("info", "maybe-restart", f"{', '.join(files)} changed after ollama started",
            "ollama reads it only at startup and does not log these variables. "
            "Restart if you changed a value.", [RESTART], [r["name"] for r in maybe])
    for r in rows:
        if r["state"] == "rejected":
            add("bad", f"rejected:{r['name']}", f"ollama ignores {r['name']}={r['value']}",
                f"The server started with this setting but runs with “{r['running']}”. "
                "The value is probably misspelled: ollama falls back without an error.",
                r["edit"]["cmds"], [r["name"]])
        over = [d for d in r["defs"] if not d["wins"] and not by_id[d["source"]]["vendor"]
                and d["value"] != r["value"]]
        if r["name"] == "OLLAMA_HOST" and over and _loopback(r["value"]) and not _loopback(over[-1]["value"]):
            src = lab(over[-1]["source"])
            add("warn", "hidden-open", "A hidden setting would open ollama to the network",
                f"{src} says OLLAMA_HOST={over[-1]['value']}. {lab(r['source'])} keeps ollama local, but if "
                f"that line ever goes, {src} takes over. Delete the line there; nothing changes today.",
                _open(by_id[over[-1]["source"]]), ["OLLAMA_HOST"])
        elif r["set"] and over:
            add("warn", f"shadowed:{r['name']}", f"{r['name']} is set twice",
                f"{lab(over[-1]['source'])} says “{over[-1]['value']}”, but {lab(r['source'])} "
                f"says “{r['value']}” and wins. Deleting the line in {lab(over[-1]['source'])} "
                "changes nothing today and avoids surprises later.",
                _open(by_id[over[-1]["source"]]), [r["name"]])
        if (r["set"] and running and service["evidence"] == "log" and r["name"].startswith("OLLAMA_")
                and r["name"] not in running and r["name"] not in KNOWN):
            near = difflib.get_close_matches(r["name"], [*running, *KNOWN], 1, 0.8)
            add("warn", f"unknown:{r['name']}", f"ollama does not know {r['name']}",
                (f"Did you mean {near[0]}? " if near else "") + "The server doesn't list it among its settings, so it probably has no effect.",
                r["edit"]["cmds"], [r["name"]])
    host = env.get("OLLAMA_HOST")
    if service["network_open"] or (host and not _loopback(host)):
        now = f"It listens on {', '.join(service['listen'])}. " if service["network_open"] else ""
        add("warn", "open", "ollama accepts connections from the network",
            now + "Its API has no password. Only a firewall limits who can use or delete your models. "
            "Set OLLAMA_HOST to 127.0.0.1:11434 to keep it on this machine.",
            next(r["edit"]["cmds"] for r in rows if r["name"] == "OLLAMA_HOST"), ["OLLAMA_HOST"])
    if host and url and _host(host).rsplit(":", 1)[-1] != _host(url).rsplit(":", 1)[-1]:
        add("warn", "url", "QuantFit talks to a different port",
            f"ollama is set to {host}, QuantFit uses {url} (ollama_url in config.toml).", [], ["OLLAMA_HOST"])
    kv = env.get("OLLAMA_KV_CACHE_TYPE", "f16")
    if kv not in ("", "f16") and "OLLAMA_FLASH_ATTENTION" in env and not truthy(env["OLLAMA_FLASH_ATTENTION"]):
        add("warn", "kv-fa", f"KV cache type {kv} needs flash attention",
            "OLLAMA_FLASH_ATTENTION is off, so the cache stays at f16 and takes more VRAM.",
            [], ["OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION"])

    own = f"{service['user'] or 'ollama'}"
    names = ["CUDA_CACHE_PATH"]
    q = shlex.quote(cache["path"])
    # without NVIDIA hardware or CUDA settings none of this matters
    if n_gpus != 0 or cache["explicit"]:
        if not cache["enabled"]:
            add("warn", "cache-off", "The CUDA kernel cache is turned off",
                "Every model load compiles its GPU code again, about 50 seconds.", [], ["CUDA_CACHE_DISABLE"])
        elif cache["explicit"] and cache["exists"] is False:
            add("bad", "cache-missing", "The CUDA cache folder does not exist",
                f"{cache['path']} is missing, so every model load compiles its GPU code again, about 50 seconds.",
                [f"sudo install -d -o {own} -g {own} -m 755 {q}"], names)
        elif cache["exists"] and cache["writable"] is False:
            add("bad", "cache-readonly", "ollama can't write its CUDA cache",
                f"{cache['path']} belongs to {cache['owner']}, the server runs as {own}. "
                "Every load compiles its GPU code again, about 50 seconds.",
                [f"sudo chown -R {own}: {q}"], names)
        if cache["limit_bytes"] > CUDA_CACHE_CAP:
            add("info", "cache-cap", "The CUDA cache can't be larger than 4 GiB",
                f"CUDA_CACHE_MAXSIZE asks for {human('CUDA_CACHE_MAXSIZE', str(cache['limit_bytes']))}. "
                "NVIDIA documents 4 GiB as the maximum.", [], ["CUDA_CACHE_MAXSIZE"])
        if (cache["used_bytes"] or 0) > 0.85 * cache["effective_limit_bytes"]:
            add("warn", "cache-full", "The CUDA cache is almost full",
                "CUDA drops the oldest kernels to make room; the models that used them load slowly again. "
                "Raise CUDA_CACHE_MAXSIZE (maximum 4294967296).", [], ["CUDA_CACHE_MAXSIZE"])
    if show:                    # storage on another drive must be mounted first
        need = {_mount(p)["mount"] for p in _words(show.get("RequiresMountsFor", ""))}
        for what, p in (("model folder", env.get("OLLAMA_MODELS", "")),
                        ("CUDA cache", cache["path"] if cache["exists"] else "")):
            m = _mount(p)["mount"] if p else "/"
            if m != "/" and m not in need and _mount(p)["device"] != _mount("/")["device"]:
                add("warn", f"mount:{what}", f"ollama may start before {m} is mounted",
                    f"The {what} is on that drive, but the unit doesn't wait for it. Add "
                    f"RequiresMountsFor={m} to the [Unit] section.",
                    [f"sudo systemctl edit {UNIT}"])
        key = "ollama_lint:" + ":".join(str(s["mtime"]) for s in by_id.values())
        for ln in _cached(key, 600, _lint):
            add("warn", f"lint:{ln[:40]}", "systemd skips a line in the unit files", ln,
                [f"sudo systemctl edit {UNIT}", RESTART])
    lf = env.get("CUDA_LOG_FILE", "")
    if lf.startswith("/") and not os.path.exists(lf):
        try:
            ok = _can_write(os.stat(os.path.dirname(lf)), service["user"])
        except OSError:
            ok = False
        if ok is False:
            add("info", "cuda-log", "CUDA errors are not logged to a file",
                f"{own} can't create {lf}. This is harmless; ollama's own log is in the journal.",
                [], ["CUDA_LOG_FILE"])
    ids = env.get("CUDA_VISIBLE_DEVICES", "")
    extra = [i for i in ids.split(",") if i.strip().isdigit() and n_gpus and int(i) >= n_gpus]
    if extra:
        add("info", "gpus", f"CUDA_VISIBLE_DEVICES lists GPUs that don't exist ({', '.join(extra)})",
            f"This machine has {n_gpus}. Harmless as long as the real ones come first.", [], ["CUDA_VISIBLE_DEVICES"])
    nv = [r["name"] for r in rows if r["set"] and r["name"].startswith("NVIDIA_") and r["name"] in KNOWN]
    if nv:
        add("info", "nvidia", f"{' and '.join(nv)} {'has' if len(nv) == 1 else 'have'} no effect here",
            "Only the NVIDIA container toolkit reads them. ollama runs directly on this machine.", [], nv)
    rank = {"bad": 0, "warn": 1, "info": 2}
    return sorted(out, key=lambda c: rank[c["level"]])


def _lint() -> list[str]:
    """Lines systemd ignores, e.g. a quoted WorkingDirectory."""
    import subprocess
    try:
        r = subprocess.run(["systemd-analyze", "verify", f"{UNIT}.service"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ln.strip()[:300] for ln in r.stderr.splitlines() if f"{UNIT}.service" in ln][:5]
