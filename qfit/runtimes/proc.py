# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small /proc helpers shared by runtime providers.

Linux is the only platform where process discovery is implemented for now;
on other platforms these functions degrade to empty results instead of
making the monitor fail.
"""
from __future__ import annotations

import os
from pathlib import Path

PROC = Path("/proc")


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def cmdline(pid: int) -> list[str]:
    raw = _read_bytes(PROC / str(pid) / "cmdline")
    if not raw:
        return []
    return [a.decode("utf-8", "replace") for a in raw.rstrip(b"\0").split(b"\0") if a]


def comm(pid: int) -> str:
    try:
        return (PROC / str(pid) / "comm").read_text().strip()
    except OSError:
        return ""


def exe(pid: int) -> str:
    try:
        return os.readlink(PROC / str(pid) / "exe")
    except OSError:
        return ""


def stat_info(pid: int) -> dict:
    """state/ppid from /proc/pid/stat, robust against spaces in comm."""
    try:
        raw = (PROC / str(pid) / "stat").read_text()
        close = raw.rfind(")")
        rest = raw[close + 2:].split()
        return {"state": rest[0], "ppid": int(rest[1])}
    except (OSError, ValueError, IndexError):
        return {"state": "", "ppid": 0}


def process(pid: int) -> dict | None:
    c = comm(pid)
    args = cmdline(pid)
    if not c and not args:
        return None
    st = stat_info(pid)
    return {"pid": pid, "comm": c, "cmdline": args, "exe": exe(pid),
            "state": st["state"], "ppid": st["ppid"]}


def scan_processes() -> list[dict]:
    if not PROC.exists():
        return []
    out = []
    for ent in PROC.iterdir():
        if not ent.name.isdigit():
            continue
        p = process(int(ent.name))
        if p is not None:
            out.append(p)
    return out


def ancestor_comms(pid: int, max_depth: int = 32) -> list[str]:
    """comm names of the parent chain, nearest parent first."""
    out = []
    seen = {pid}
    cur = stat_info(pid)["ppid"]
    for _ in range(max_depth):
        if cur <= 1 or cur in seen:
            break
        seen.add(cur)
        c = comm(cur)
        if c:
            out.append(c)
        cur = stat_info(cur)["ppid"]
    return out


def has_ancestor_comm(pid: int, names: set[str]) -> bool:
    return any(c in names for c in ancestor_comms(pid))


def is_ollama_runner(pid: int) -> bool:
    """True when this llama-server process belongs to the ollama daemon.

    Parentage is the primary signal; the executable path is a fallback for
    the short teardown window where reparenting can hide the chain.
    """
    if has_ancestor_comm(pid, {"ollama"}):
        return True
    p = process(pid)
    if not p:
        return False
    exe_path = (p.get("exe") or (p.get("cmdline") or [""])[0]).replace("\\", "/")
    return "/ollama/" in exe_path or exe_path.startswith("/usr/lib/ollama")


def memory_info(pid: int) -> dict:
    """RSS/PSS/VM size in KiB for one process (zeros when unreadable)."""
    out = {"rss_kib": 0.0, "pss_kib": 0.0, "vmsize_kib": 0.0,
           "anon_kib": 0.0, "file_kib": 0.0, "shmem_kib": 0.0}
    try:
        for line in (PROC / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss_kib"] = float(line.split()[1])
            elif line.startswith("VmSize:"):
                out["vmsize_kib"] = float(line.split()[1])
            elif line.startswith("RssAnon:"):
                out["anon_kib"] = float(line.split()[1])
            elif line.startswith("RssFile:"):
                out["file_kib"] = float(line.split()[1])
            elif line.startswith("RssShmem:"):
                out["shmem_kib"] = float(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in (PROC / str(pid) / "smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                out["pss_kib"] = float(line.split()[1])
                break
    except (OSError, ValueError, IndexError):
        pass
    return out


def mapped_files(pid: int, paths: set[str]) -> dict | None:
    """KiB of these files mapped by a process, and how much of that is in RAM.

    llama.cpp unmaps what it copied to a GPU, so mapped - resident is what
    only the disk holds. None when the maps are not ours to read (another
    user's process); zeros when the files are not mapped, i.e. were read whole.
    """
    want = {os.path.realpath(p) for p in paths}
    size = rss = 0.0
    mine = False
    try:
        with open(PROC / str(pid) / "smaps") as f:
            for line in f:
                head, _, rest = line.partition(" ")
                if not head.endswith(":"):           # address range: a new mapping
                    mine = "".join(line.rstrip("\n").split(None, 5)[5:]) in want
                elif mine and head == "Size:":
                    size += float(rest.split()[0])
                elif mine and head == "Rss:":
                    rss += float(rest.split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return {"size_kib": size, "rss_kib": rss}


def kib_to_gib(x: float) -> float:
    return x / 1024 ** 2
