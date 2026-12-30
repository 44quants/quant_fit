# QuantFit

**Will this model fit my graphics card, and with how much context?** QuantFit
answers before you download or load anything: it shows how ollama models will
fit your GPUs, RAM and CPU.

![The live view: models on two graphics cards](docs/img/live.png)

*Four models writing at the same time on two RTX 3090 cards.*

Drag models from the palette (locally installed, or straight from the
ollama.com registry) onto a drawn machine — QuantFit predicts the real
memory anatomy per device: weights, KV cache, compute reserve, host-side
buffers, and CPU-mapped weight tensors. Then press **test on hardware**
to actually load them and score the prediction against `ollama ps` +
nvidia-smi. A **LIVE** mode renders the board from the *real* machine
state, read-only — resident ollama models plus standalone llama.cpp
servers discovered on the host.

Sibling of [QuantFlow](https://github.com/44quants/quant_flow) (agent flows) and
[QuantSieve](https://github.com/44quants/quant_sieve) (benchmarks) — same stack, same look.

## Requirements

| Component | Required? | Used for |
|---|---|---|
| **Python ≥ 3.11 + `uv`** | yes | runtime (`uv run` resolves deps) |
| **ollama** (running server) | yes | all model data comes from its REST API (`:11434`). Server down → the UI still loads and can plan *remote-registry* models, but nothing installed/resident shows |
| `nvidia-smi` | optional | NVIDIA GPU names, total/used VRAM, live view, verify scoring |
| `rocm-smi` | optional | AMD GPU detection fallback |
| `lspci` | optional | last-ditch GPU *names* (VRAM shows as unknown) |
| `/etc/ollama.conf` (world-readable) | optional | ollama server env: KV type, default context (`OLLAMA_CONTEXT_LENGTH`), sched-spread, `OLLAMA_MODELS` |
| `deploy/60-cpu-power.rules` | optional | the processor's power draw, see [Processor power](#processor-power) |
| `systemctl`, `journalctl` | optional | the ollama unit, its drop-ins and env files; the server's startup log confirms what is really in use |
| local `llama-server` processes | optional | standalone llama.cpp instances in LIVE — process memory, per-GPU VRAM, health, slots, endpoint, current speed |
| local Basalt servers | optional | the same for Basalt |
| `/proc/{meminfo,cpuinfo}`, `lscpu`, `sysctl` | fallback chain | RAM + CPU (works on Linux and macOS) |

Everything degrades gracefully — a field that can't be probed shows as
"unknown" rather than hiding the component. CPU-only machines work:
the board just draws no GPU blocks and every plan offloads to RAM.

Python deps (resolved by `uv`): fastapi, uvicorn, httpx, typer, rich.
Dev-only extras: pytest + selenium (needs **chromium** +
**chromedriver** for the screenshot/e2e harness).

### Processor power

The processor counts its own energy, but the kernel shows that to root only.
This opens it to the `wheel` group, once and for good:

```bash
sudo cp deploy/60-cpu-power.rules /etc/udev/rules.d/
sudo udevadm control --reload
sudo udevadm trigger --action=change --subsystem-match=powercap
```

Once is enough for QuantFlow, QuantFit and QuantSieve, and you must be in `wheel`
(`id` shows it). It asks for your password to copy the file; the password isn't
stored, and the apps never run as root. The counter is locked by default because
precise power readings can give away secrets of other programs (CVE-2020-8694);
members of `wheel` can become root anyway. To undo it:
`sudo rm /etc/udev/rules.d/60-cpu-power.rules`, then reboot.

## Install & run

```bash
git clone https://github.com/44quants/quant_fit.git && cd quant_fit
uv run qfit serve          # UI + API on http://127.0.0.1:8401
uv run qfit token          # prints the auth token + a ready ?token= URL
```

First run auto-generates `~/.config/quantfit/token` (mode 600). Auth is
`Authorization: Bearer <token>` or the `qfit_token` cookie.

**Daemon** — a systemd user unit, generated with the right paths:

```bash
uv run qfit service            # print it
uv run qfit service install    # write, enable, start
loginctl enable-linger         # keep it alive after logout
```

## Config

`~/.config/quantfit/config.toml`, or under `$XDG_CONFIG_HOME` (all keys optional):

```toml
ollama_url     = "http://127.0.0.1:11434"
port           = 8401
gpu_reserve_gb = 0.4    # per-GPU safety headroom inside predictions
ram_reserve_gb = 4.0    # keep the OS breathing
ollama_conf    = "/etc/ollama.conf"

# observation providers for the LIVE/runtime monitor; planning, pulling
# and verification remain ollama-specific
runtime_providers = ["ollama", "llama.cpp", "basalt"]

# GPUs the probe can't see (remote rigs, what-if planning) — drawn on the
# board, counted by the planner, never "measured" in verify/live
[[extra_gpus]]
name = "H100 80GB"
vram_gb = 80.0
```

Data lives at `~/.local/share/quantfit/` by default (`data_dir` in config.toml relocates it): `qfit.db` (verifications +
saved loadouts), `gguf-cache/` (range-fetched remote headers).

## Web UI

- **Machine board** — CPU, RAM DIMMs, disk, GPUs as an SVG "computer";
  every component is **clickable** → a btop-style inspector (per-model
  segment bars, engine env, planned-vs-live numbers). Hover any segment
  or model chip to highlight its footprint across the board.
- **PSU box** — what the power supply feeds right now, as far as it can be
  measured: the graphics cards (nvidia-smi) plus the processor. Click it for
  each one against its limit. The cards' limit is a driver setting, not your
  power supply's rating. Board, memory, drives, fans and the supply's own
  losses are missing: nothing inside a PC measures them, only a socket meter.
  The processor needs a one-time setup, see
  [Processor power](#processor-power); without it the box says "gpus only".
- **Palette** — installed models, search + tags from ollama.com for
  not-yet-pulled models (arch resolved from a range-fetched GGUF header,
  no download needed). Sort by name/size, asc/desc — persisted.
- **Loadout** — ctx slider, KV type, GPU-offload fraction, parallel
  slots per card. Same model can be added **multiple times** (parallel
  agents share one ollama runner — weights counted once, slots summed).
- **Auto-fit** — dropping a model walks a ctx ladder to the largest
  all-GPU window (⚡ marks tuned ctx); **optimize** runs the global
  fixpoint across all cards.
- **Digest** — per-model placement rows with ctx, VRAM/RAM pressure
  bars, headroom, `✓ tested on hardware` when the exact loadout+ctx was
  verified before, and collapsed warnings when many models offload.
- **LIVE** — nav toggle that renders the board from real runtime state
  (2.5 s poll, paused in a hidden tab): ollama through `/api/ps`, standalone llama.cpp and Basalt servers via
  `/proc` + their HTTP endpoints, all measured per-process with
  nvidia-smi. While a model reads or writes, its card shows how many tokens
  per second it does at that moment. Ollama cards can be unloaded with `×`; while the runner is
  exiting the button is disabled and the card says **Stopping…**.
  Cards of those servers are monitor-only (endpoint, pid, slots, ctx,
  VRAM/RAM) because their lifecycle belongs to the launching process.
  **simulate this state** captures the ollama-managed set as an editable
  loadout; external servers stay outside the simulation as fixed system
  occupancy.
- **test on hardware** — runs the verify; unpulled models show an armed
  `↓ pull ≈N MiB` confirmation first, with live pull progress on the
  card, disk tile and machine disk.

- **Keys** — `ctrl k` adds a model, opens a loadout or a view · `l` live or
  simulate · `/` registry · `f` fit · `v` verify · `c` config · `o` optimize · `?` all.

## ollama settings

ollama has no config file: its settings are environment variables, spread over
the systemd unit, drop-ins and `EnvironmentFile`s. **Config** (`c`) and
`qfit config` put them in one place:

- every setting with its value, the **file and line** it comes from, and what
  it overrides
- whether the **running server** really uses it (compared with its startup
  log), needs a restart, or ignored it because of a typo
- **checks** with the command that fixes them: shadowed settings, unknown
  names, an open network address, a missing CUDA cache folder, a drive that may
  not be mounted yet, lines systemd skips
- the CUDA kernel cache, and the context each model opens with

The MODEL STORE popup on the board shows the same origins next to each value.
QuantFit only reads; it never changes your ollama setup. Values that look like
secrets are masked.

`scripts/move-cuda-cache.sh <folder>` moves the CUDA kernel cache to another
drive (needs sudo, restarts ollama, undoes itself when a step fails).

## Runtime monitoring

Runtime observation is isolated behind `qfit/runtimes/` providers. The
normalized object is a `RuntimeInstance`: identity, status, endpoint,
context/slots, host RAM (PSS/RSS), measured VRAM per GPU, and whether
the runtime supports unload. Providers are observation-only by design —
ollama planning/pull/verify code does not need to know how llama.cpp was
launched, and a future runtime can join the registry without changing
the sizing model. Ollama rows also augment the `/api/ps` host share with
measured runner RSS, because ps reports model/KV placement but not the
runner's host-side runtime overhead.

The llama.cpp provider scans `/proc` for `llama-server`, excludes
ollama's private runners by parentage/executable path (even when both
point at the same GGUF blob), measures CUDA bytes per pid, reads RSS/PSS
from `/proc`, and enriches the row through `/health`, `/props`,
`/v1/models`, and `/slots`. A `--api-key` present on the server command
line is used for these local probes but never copied into the API
payload. Health `503` is shown as **loading**; a zombie is **stopping**.
llama.cpp has no model-unload API, so instances are intentionally
monitor-only.

The Basalt provider works the same way, because Basalt answers on the same
endpoints. A Basalt server is two processes: a Python front end that owns the
address and a `basalt --serve` child that owns the video memory and the locked
RAM. Both show as one card, with the speed and phase of the answer being written.

## CLI

```bash
uv run qfit hw                        # detected GPUs/RAM/CPU/disk + ollama env
uv run qfit config                    # ollama settings, their files, checks
uv run qfit config keep_alive         # one setting: value, origin, how to change it
uv run qfit config --check --json     # for scripts; exit 2 = needs attention
uv run qfit models                    # installed models + resolved arch
uv run qfit search qwen3              # registry search
uv run qfit tags qwen3.5              # registry tag listing
uv run qfit fit llama3.1:8b qwen3.5:4b --ctx 16384
uv run qfit fit gemma4:e2b-it-q4_K_M --kv q4_0 --offload 0.5
uv run qfit verify llama3.1:8b --ctx 8192 [--keep]  # load for real, score the plan
uv run qfit verify smollm2:135m       # pulls it first if missing
uv run qfit pull <model> ; qfit ps ; qfit unload <model>
uv run qfit verifications             # scored verify history
uv run qfit token [--rotate]          # login URL; --rotate ends old sessions
uv run qfit serve [--port N] [--open]
```

`qfit fit` exits with **2** when the set does not fit and takes `--json`, so it
works as a guard in scripts: `qfit fit big:70b --ctx 32768 && ollama run big:70b`.

`verify` loads the models in ollama for real (pulls if missing),
measures `size_vram` + runner RSS, and unloads them afterwards unless
`--keep`. It does not evict other resident models — they shrink the
free VRAM the measurement lands in (that's the point of `used_gb` in
the plan math), but ollama may push them to RAM on contention.

## API

Everything the UI uses: `GET /api/hw` (detected hardware + ollama env),
`GET /api/ollama/config` (settings, origins, checks), `GET /api/ollama/contexts`,
`GET /api/models` (installed + `ps` state), `POST /api/plan`,
`POST /api/verify`, `GET /api/verifications`, `GET|PUT|DELETE
/api/loadouts`, `GET /api/registry/search|tags`, `POST /api/models/pull`,
`GET /api/pulls`, `GET /api/runtime` (runtime-neutral resident model
snapshot), `GET /api/events` (SSE: pull/verify progress), `GET
/api/agent` (machine-readable manifest). All Bearer-authed — full
reference in `AGENTS.md`.

## How the sizing works

Calibrated on ollama 0.40.21 and 0.40.25 (2× RTX 3090) against
`journalctl -u ollama` buffer lines + `/api/ps` measurements:

- **weights** — GGUF tensor bytes (exact when the tensor table is known,
  else blob/tag size).
- **KV cache** — `ctx × attn_layers × kv_heads × head_dim × 2(K+V) ×
  elem_bytes`; `q8_0=1.0625`, `f16=2`, `q4_0=0.5625` B/element.
  Hybrid SSM archs (qwen35, qwen4exp): only non-recurrent layers scale
  with ctx; recurrent layers hold a fixed state buffer. Sliding-window
  layers (gemma4) cap at their window.
- **compute reserve**: masks and activations, all proportional to the
  *ubatch* ollama picks from the context (512 up to 4k, 1024 below 64k, 2048
  from there; less for speculative models). On one GPU:
  `mask + max(3E + 3F, K + 5E)`, with E and F the embedding and feed-forward
  activations and K one layer's keys. Across GPUs the pipeline keeps **four**
  copies of the mask on *each* card, which is why a long context suddenly
  costs gigabytes once a model splits. Host RAM holds the staged masks plus
  ~1.1 GiB of runner and CUDA runtime. Fifteen measured configurations are
  pinned in `tests/test_core.py`, all within 1 %.
- **CPU-mapped weights** — some tensors never touch VRAM even at "100%
  GPU" (observed: qwen4exp's `per_layer_token_embd` — 13.1 GiB PLE
  table; gemma4 also CPU-maps `token_embd` — full-PLE arch detected by
  `per_layer_model_proj`). Detected via the GGUF tensor table.
- **auxiliary blobs** — multimodal mmproj (`projector` layer) and
  speculative `draft` models in the same manifest load eagerly on GPU
  (~+0.2 GiB buffers each); counted as a separate `aux` segment.
- **placement** — mimics the scheduler (`OLLAMA_SCHED_SPREAD=false`):
  single GPU if its *pessimistic* need fits (ollama prices KV at f16
  and counts CPU-mapped bytes for the decision); else layers spread
  ∝ free VRAM over GPUs that can hold a compute copy + the 0.45 GiB
  scheduler margin (aux blobs reserve room on the roomiest GPU);
  else the remainder offloads to RAM.
- **duplicate instances** — identical specs merge into one ModelReq
  with summed `parallel` slots, matching real ollama (one runner,
  weights once, KV per slot). Different ctx = genuinely separate loads.

Plan vs `ollama ps` on 2× RTX 3090, ollama 0.40.25, 2026-12-25:

| model | ctx | plan | real | |
|---|---:|---:|---:|---:|
| llama3.1:8b | 4k | 4.68 | 4.68 GiB | +0.0 % |
| llama3.1:8b | 64k | 9.22 | 9.22 GiB | +0.0 % |
| llama3.1:8b (split) | 128k | 18.42 | 18.43 GiB | +0.1 % |
| bielik-11b | 8k | 7.25 | 7.25 GiB | +0.0 % |
| smollm2:360m | 2k | 0.73 | 0.74 GiB | +1.4 % |
| qwen3.8:27b (vision, MTP) | 64k | 19.45 | 18.69 GiB | −3.9 % |
| qwen4:35b-a3b (MoE, split) | 8k | 21.83 | 20.90 GiB | −4.3 % |
| qwen4:35b-a3b (MoE, split) | 64k | 23.95 | 21.35 GiB | −10.9 % |
| qwen3.5:4b (vision, hybrid) | 128k | 6.68 | 6.07 GiB | −9.1 % |
| qwen3.5:4b (vision, hybrid) | 8k | 3.63 | 3.01 GiB | −17.1 % |

Multimodal models plan higher on purpose: the vision projector really sits on
the GPU, but `ollama ps` leaves it out. On gemma4 `ps` misses most of the model,
so `verify` scores against nvidia-smi there. Known miss: close to the edge the
single-or-split call can differ from ollama's (qwen3.8:27b at 64k was split, the
plan says one card).

When a set does not fit together, ollama unloads the earlier model instead of
offloading layers. The plan says so (`too big together: ollama evicts`). The
threshold is an estimate, checked against one measured pair.


Verify also scores **RAM**: `pred ram` (CPU-mapped reservations +
host buffers) vs actual runner RSS. CPU-mapped weights are lazily-
faulted mmap — RSS is a lower bound that grows with real inference
(qwen4exp: 13.5 GiB reserved → ~1.8 GiB resident after warmup).

## Layout

```
qfit/hw.py       hardware detect (nvidia-smi → rocm-smi → lspci, /proc, sysctl)
qfit/ollama_config.py  ollama settings: files, precedence, checks (read-only)
qfit/runtimes/   observation providers: normalized ollama, llama.cpp and Basalt residency
qfit/ollama.py   ollama REST client (tags/show/ps/load/pull)
qfit/registry.py ollama.com scrape (search + tags + detail)
qfit/gguf.py     GGUF header + tensor-table parser, local & ranged remote
qfit/resolve.py  name → ModelReq (local /api/show or remote header)
qfit/sizing.py   the calibrated memory model + scheduler emulation
qfit/verify.py   real-load scoring loop
qfit/db.py       sqlite: verifications + saved loadouts
qfit/server.py   FastAPI REST + SSE, token auth, port 8401
qfit/web/        vanilla JS/SVG UI (machine.js draws the computer,
                 app.js the palette/loadout/LIVE/inspectors)
tests/test_core.py  sizing, config, auth, API (no ollama needed)
tests/shot.py    selenium screenshot harness (uv run python tests/shot.py)
tests/test_runtimes.py  runtime-provider unit tests (uv run python -m unittest tests/test_runtimes.py)
tests/test_ollama_config.py  settings resolver tests (fake systemd install)
deploy/60-cpu-power.rules    udev rule: lets `wheel` read the processor's power
scripts/move-cuda-cache.sh   move the CUDA kernel cache to another drive
qfit/service.py  generated systemd user unit
skills/quantfit/     agent playbook (SKILL.md)
```

## Support

This is a personal project, and **support is best effort**: I read issues when I
have time, and can't promise answers, fixes or dates. If a prediction is wrong on
your computer, a report with the output of `qfit hw` and `qfit verify`, the
model and the ollama version helps most. Remove your token and private paths first.

The numbers were calibrated on NVIDIA cards. AMD cards are detected, but the
predictions weren't checked on one.

## License

Copyright (C) 2026 Krzysztof Suchcicki. QuantFit is free software under the
[GNU AGPL, version 3 or later](LICENSE): you may use, change and share it. If you
pass on a modified version, or let others use one over a network, offer them its
source code under the same license. It comes without any warranty. QuantFit isn't
affiliated with Ollama or NVIDIA.

Part of [44quants](https://github.com/44quants).
