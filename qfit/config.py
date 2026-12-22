"""Config — ~/.config/quantfit/config.toml + shared dirs."""
from __future__ import annotations

import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path("~/.local/share/quantfit").expanduser()
CONF_DIR = Path("~/.config/quantfit").expanduser()
DB_PATH = DATA_DIR / "qfit.db"


@dataclass
class GpuOverride:
    name: str
    vram_gb: float
    reserve_gb: float = 0.0   # memory the planner must leave free


@dataclass
class Config:
    home: Path = DATA_DIR
    conf_dir: Path = CONF_DIR
    db_path: Path = DB_PATH
    ollama_url: str = "http://127.0.0.1:11434"
    port: int = 8401
    # extra GPUs that detection can't see (e.g. remote rigs the user plans for)
    extra_gpus: list[GpuOverride] = field(default_factory=list)
    gpu_reserve_gb: float = 0.4      # per-GPU safety headroom inside predictions
    ram_reserve_gb: float = 4.0      # keep the OS breathing
    ollama_conf: str = "/etc/ollama.conf"
    # observation providers enabled for LIVE/runtime monitoring
    runtime_providers: list[str] = field(default_factory=lambda: ["ollama", "llama.cpp"])


def load() -> Config:
    cfg = Config()
    f = CONF_DIR / "config.toml"
    if f.exists():
        try:
            raw = tomllib.loads(f.read_text())
        except tomllib.TOMLDecodeError:
            return cfg
        cfg.ollama_url = raw.get("ollama_url", cfg.ollama_url)
        cfg.port = int(raw.get("port", cfg.port))
        if "data_dir" in raw:
            cfg.home = Path(raw["data_dir"]).expanduser()
        cfg.db_path = (Path(raw["db_path"]).expanduser() if "db_path" in raw
                       else cfg.home / "qfit.db")
        cfg.gpu_reserve_gb = float(raw.get("gpu_reserve_gb", cfg.gpu_reserve_gb))
        cfg.ram_reserve_gb = float(raw.get("ram_reserve_gb", cfg.ram_reserve_gb))
        cfg.ollama_conf = raw.get("ollama_conf", cfg.ollama_conf)
        if isinstance(raw.get("runtime_providers"), list):
            cfg.runtime_providers = [str(x) for x in raw["runtime_providers"]]
        for g in raw.get("extra_gpus", []):
            try:
                cfg.extra_gpus.append(GpuOverride(
                    name=str(g["name"]), vram_gb=float(g["vram_gb"]),
                    reserve_gb=float(g.get("reserve_gb", 0.0))))
            except (KeyError, TypeError, ValueError):
                continue
    return cfg


def ensure_token(conf_dir: Path = CONF_DIR) -> str:
    """Daemon auth token — generated once, lives in conf dir (mode 600).

    `qfit token` prints it; API clients send `Authorization: Bearer <token>`
    or the qfit_token cookie.
    """
    f = conf_dir / "token"
    try:
        t = f.read_text().strip()
        if t:
            if f.stat().st_mode & 0o077:
                f.chmod(0o600)
            return t
    except FileNotFoundError:
        pass
    conf_dir.mkdir(parents=True, exist_ok=True)
    t = secrets.token_hex(24)
    f.write_text(t + "\n")
    f.chmod(0o600)
    return t


def rotate_token(conf_dir: Path = CONF_DIR) -> str:
    """Generate a NEW token, replacing the old one (mode 600).

    Every session/cookie minted under the old token dies; a running
    daemon re-reads the file when it changes, so rotation applies on the
    next request — no restart needed.
    """
    conf_dir.mkdir(parents=True, exist_ok=True)
    f = conf_dir / "token"
    t = secrets.token_hex(24)
    f.write_text(t + "\n")
    f.chmod(0o600)
    return t
