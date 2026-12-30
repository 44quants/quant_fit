# AGENTS.md — driving QuantFit

QuantFit predicts how ollama models fit GPU VRAM / system RAM / CPU
*before* loading them — and can verify the prediction by actually
loading. Motto: "Local Models Sizing."

## Stack

`uv` + Python 3.12, typer CLI `qfit`, FastAPI + uvicorn (port **8401**),
stdlib sqlite3, dependency-free vanilla JS + SVG. Same conventions as
quant_flow/quant_sieve — keep it dependency-free; new JS libs need a
reason.

## Orientation

- **Server**: `uv run qfit serve` → `http://127.0.0.1:8401`.
- **Auth**: Bearer or `qfit_token` cookie; token at
  `~/.config/quantfit/token` (`qfit token` prints it + login URL;
  `qfit token --rotate` invalidates it and mints a new one — applies to
  running daemons on the next request, no restart).
- **Config**: `~/.config/quantfit/config.toml`. ollama's own settings come
  from `qfit/ollama_config.py` (see "ollama settings" below).
  `OLLAMA_CONTEXT_LENGTH` is a default, not a cap: an explicit num_ctx beats it.
- **DB**: `~/.local/share/quantfit/qfit.db` — verifications + saved
  loadouts. GGUF-header cache: `<data_dir>/gguf-cache/`. Data dir is
  relocatable via `data_dir` in config.toml (this machine:
  `/mnt/data/quant_fit`); `db_path` can be overridden separately.

## CLI

```bash
uv run qfit hw | models | search <q> | tags <name>
uv run qfit fit <model...> [--ctx N] [--kv q8_0] [--offload f] [--parallel n]
uv run qfit verify <model...> [--ctx N] [--keep]   # loads for real!
uv run qfit pull <name> ; qfit ps ; qfit unload <name>
uv run qfit config [NAME] [--all] [--check] [--json]   # ollama settings + origin
uv run qfit token ; qfit serve [--port N] [--open]
uv run qfit service [show|install|uninstall]   # systemd user unit
```
`fit --json` prints the plan; exit code 2 = does not fit.
`config --check` exits 2 when a check needs attention.

`verify` LOADS the models in ollama (pulls them if missing) and scores
predicted `size_vram` vs `/api/ps`. It unloads afterwards unless --keep.

## API essentials

```bash
TOKEN=$(cat ~/.config/quantfit/token); H="Authorization: Bearer $TOKEN"
curl -H "$H" localhost:8401/api/hw            # detected hardware + ollama env
curl -H "$H" localhost:8401/api/ollama/config    # every setting: value, file:line, overrides, checks
curl -H "$H" localhost:8401/api/ollama/contexts  # default ctx per model and what decides it
curl -H "$H" localhost:8401/api/models        # palette: installed + normalized ollama ps rows
curl -H "$H" localhost:8401/api/runtime       # runtime-neutral live instances (ollama + llama.cpp + Basalt)
curl -H "$H" -X POST localhost:8401/api/plan --json '{"models":[{"name":"llama3.1:8b","ctx":8192}]}'
curl -H "$H" 'localhost:8401/api/resolve?name=smollm2:135m'   # remote GGUF probe
curl -H "$H" 'localhost:8401/api/registry/search?q=qwen3'
curl -H "$H" -X POST localhost:8401/api/models/pull --json '{"name":"smollm2:135m"}'
curl -H "$H" -X POST localhost:8401/api/verify --json '{"models":[...],"keep_loaded":false}'
curl -H "$H" localhost:8401/api/verifications | localhost:8401/api/loadouts
curl -N -H "$H" localhost:8401/api/events     # SSE: pull/verify progress
```

## ollama settings (ollama_config.py) — where does a value come from?

Read-only by design: QuantFit shows commands, the admin runs them.

- **Precedence** (weakest first): built-in < `Environment=` in the unit, then
  drop-ins < each `EnvironmentFile=` in order. An EnvironmentFile beats EVERY
  `Environment=` line, also one in `override.conf`. For example,
  `/etc/ollama-cuda.conf` > `/etc/ollama.conf` > `override.conf`.
- **Proof from the running server**: `/proc/<pid>/environ` if readable, else the
  `server config` line in the journal of the current InvocationID. That line
  holds parsed values, hence the states `confirmed`, `restart` (file newer than
  the process), `rejected` (file older, value differs: a typo such as `-1:`),
  `loaded`/`changed` (ollama doesn't log it, judged by mtime).
- `config.toml: ollama_conf` counts only without a systemd unit, or when set to
  something other than the default.
- **Network**: `service.listen`/`network_open` come from the kernel
  (`/proc/net/tcp`), not from the files. Keep OLLAMA_HOST in `/etc/ollama.conf` only.
- New variable → add a row to `KNOWN` (group, kind, default, text). `kind`
  decides how file and server values are compared.
- **CUDA kernel cache**: `.metadata` in the folder is a u64 with the total size,
  readable although the entries are ollama's. NVIDIA's maximum is 4 GiB; the
  cache for six models was ~75 MB, so bigger never helps.
  `scripts/move-cuda-cache.sh` moves it (sudo, restarts ollama).
- `OLLAMA_KV_CACHE_DIR/_DISK_SIZE` are for MLX (Apple) only.
- Values of `*KEY|TOKEN|SECRET|PASSW*` and URL credentials are masked in the
  report; keep it that way, it is copied into chats.
- UI: `web/config.js` (`#/config[/NAME]`); popup rows with `data-var` link to it.
- Test: `tests/test_ollama_config.py` (fake systemd install).

## The sizing model (sizing.py) — calibrated, don't fiddle blindly

Verified against `journalctl -u ollama` + `/api/ps` on 2× RTX 3090,
ollama 0.40.21:

- **KV** formula is exact: `ctx·attn_layers·kv_heads·head_dim·2·elem_b`
  (q8_0=1.0625, f16=2, q4_0=0.5625). Hybrid archs: only non-recurrent
  layers (`attention.recurrent_layers` bool list) scale with ctx; SSM
  layers hold fixed `inner_size·state_size·4B` state. gemma4 sliding
  layers cap at `sliding_window` with `key_length_swa`.
- **compute** per device follows llama.cpp's graph, in units of the ubatch
  (`ubatch()`: 512 ≤4k ctx, 1024 <64k, 2048 above; MTP/draft: 1024 ≤64k, then
  512):
  `mask + max(3E+3F, K+5E)` on one GPU, `4·mask + max(3E+3F, K+10E)` on each
  GPU of a split (pipeline copies), hybrids 11E/14E. It is LINEAR in ctx; the
  old ctx² fit was three regimes seen through one curve and missed
  qwen3.5:4b@256k by 86 %. `tests/test_core.py::Compute` pins 15 measured
  `sched_reserve` lines; add a row when a new arch disagrees, don't bend the
  constants. Known unknown: llama3.1@100000 once ran with ubatch 1024.
- **eviction**: with other models loaded, ollama unloads them instead of
  offloading layers (`plan()`: `evicts`, verdict "too big together", fits=False).
  Measured on one pair only; the threshold is our estimate.
- **host**: the same masks staged in RAM + ~1.1 GiB runner/CUDA RSS.
- **token_embd** stays in RAM whenever the model has its own `output.weight`
  (llama3.1: 0.28 GiB); tied models keep it on the GPU as the output matrix.
- **CPU-mapped weights**: ollama keeps `per_layer_token_embd` tensors
  (PLE tables, e.g. qwen4exp's 13.1 GiB) in host RAM even at "100% GPU"
  — NOT MoE experts (those all go to VRAM; measured). Full-PLE archs
  (gemma4, detected via `per_layer_model_proj` tensor) also CPU-map
  `token_embd`. Needs the GGUF tensor table —
  `gguf.parse_header(want_tensors=True)`; fetch is gated on
  `expert_count`/`per_layer` keys so normal models stay at ~2MB.
- **auxiliary blobs**: manifests can carry `projector` (mmproj
  vision/audio, e.g. gemma4 0.92 GiB, qwen4-256k 0.84 GiB) and `draft`
  (speculative MTP) layers — they load eagerly on GPU at startup and
  get their own compute buffers (~0.2 GiB → `AUX_BUFFER_GIB`). Counted
  as the `aux` segment; NOT layer-split (rides the freest GPU).
- **`/api/ps` lies on multi-blob archs**: gemma4 reports size_vram ≈
  only the draft model (~0.3 GiB) while real use is ~3.2 GiB; qwen4-1m
  reported 23.1 GiB while the runner held 41.1 GiB. Ground truth =
  `nvidia-smi --query-compute-apps` per-process rows for llama-server:
  `hw.runner_procs()` → `[{index, pid, gib, blob}]` where blob = the
  runner's `--model` cmdline arg; `runner_vram()` aggregates per GPU
  (→ `runner_vram` in /api/hw). `qfit/runtimes/ollama.py` filters rows
  to ollama-owned processes BEFORE blob mapping — standalone llama.cpp
  can point at the exact same GGUF blob, so blob alone is not ownership
  proof — then maps blob→manifest model layer digest →
  `canon_name → {gpu: GiB}` (unmapped rows spread ∝ ps shares over
  not-yet-mapped models, teardown → 'sys'). /api/models ps
  rows carry `vram_meas_gb` + `vram_per_gpu`; live bars/tiles/palette/
  unload dlg/GPU popup + plan_for's resident carve & release all use
  them (`psMeasuredVram` client-side). "sys" = non-runner bytes only.
  verify compares against the nvidia-smi delta and falls back to it
  when ps under-reports >40% — the delta includes some desktop noise.
- **split decision**: ollama predicts pessimistically — full weight
  bytes (CPU-mapped included) + KV at **f16** + the *split* compute cost; single GPU if
  that + 0.45 GiB ≤ free, else spread ∝ free VRAM, else CPU-offload the
  remainder. (`decision_need` in plan().)

Verified: llama3.1:8b −4.6%@8k / −1.5%@128k-split, qwen4exp −2.7%,
gemma4 +22% (multi-blob), multi-model −4/−12%, smollm2 −0.11 GiB abs,
CPU offload path ok.

## Conventions / gotchas

- **Git**: run all tests before a commit. One change per commit, and say why in the
  message.
- `_num()` in meta_to_arch takes **max of list values** — qwen4exp and
  gemma4 have per-layer metadata arrays.
- GGUF BOOL arrays (etype 7) — `recurrent_layers`/`sliding_window_pattern`
  are bool lists; the parser handles them (was a silent-bail bug).
- ollama has TWO manifest stores: `manifests/registry.ollama.ai/...`
  (v1) and `manifests-v2/ollama.com/...` (v2) — `gguf.local_blob_path`
  checks both.
- `/api/tags` `size` includes mmproj/tokenizer blobs — for models with a
  tensor table we use Σ tensor bytes instead (more accurate).
- Verify hardware etiquette: `qfit verify` queues loads serially and
  unloads after — but it still owns the GPUs while running; don't run
  quant_sieve/quant_flow jobs concurrently.
- Runtime providers: `qfit/runtimes/` is observation-only. Normalized
  `RuntimeInstance`s power `GET /api/runtime` + LIVE. `llamacpp.py`
  scans /proc for standalone llama-server, probes /health + /props +
  /v1/models + /slots (using a visible --api-key for auth, never copying
  it into payloads), measures nvidia-smi VRAM per pid and RSS/PSS
  from /proc; no unload control (process-owned lifecycle). The ollama
  provider also measures runner RSS per pid (deduped across per-GPU
  nvidia-smi rows); LIVE adds RSS beyond the ps host share as a `host`
  segment, never as CPU-offload `weights`. Providers enabled by
  config.toml `runtime_providers` (default ollama + llama.cpp + basalt).
  `basalt.py` reuses the llama.cpp probes; it pairs the `serve.server`
  front end (address) with its `basalt --serve` child (memory).
  Unit tests: `uv run python -m unittest -v tests/test_runtimes.py`.
- **Live speed** (`meta.tok_s`, `phase`, `ctx_used`; the "now" row): Basalt
  reports it. llama-server only counts tokens in `/slots`, so `speed.py` takes
  the difference between two looks (needs two polls, forgets after 8 s).
  ollama's API has neither, but its runner IS a llama-server on a local port:
  the provider reads the port from the runner's cmdline and asks it directly.
- **PSU box** (`machine.js`, popup kind `psu`): GPU draw + `cpu_power_w` from
  `hw._cpu_power()`, the RAPL counter in `/sys/class/powercap/intel-rapl:N`
  between two looks. Root-only until `deploy/60-cpu-power.rules` is installed;
  then None and the box says "gpus only". The user wants it called PSU; keep
  saying what isn't in it. QuantFlow and QuantSieve use the same rule.
- **File size / only on disk** (`file_gb`, `disk_gb`, `disk_parts`, `disk_est`
  on `RuntimeInstance`; LIVE rows + footer): weights in neither VRAM nor RAM.
  llama.cpp: mapped minus resident bytes of the model files in
  `/proc/<pid>/smaps` (exact; it unmaps what went to the GPU). ollama: the
  runner's maps are not readable, so `weights_on_disk()` = CPU-side tables +
  offloaded layers − (`RssFile` − 0.23 GiB libraries); qwen4 13.35 vs 13.38 GiB
  measured. Its 13 GiB table is in NO ollama number (`ps` size == size_vram).
  Basalt reads with O_DIRECT, so /proc shows nothing: n-gram table from the
  `.basalt` section table (unless `--ple-io ram`) + experts section × spilled
  share from `/metrics`. Don't use its `experts_spilled_bytes`: it takes every
  expert at the largest slot size (33-87 % too much; ours is within 10 %).
- Unload UX: ollama marks stopping by leaving ps `expires_at` in the
  past (often while a generation is still in flight). The ollama
  provider normalizes that as `status="stopping"`, `can_unload=false`;
  app.js also keeps `S.busy[key]="stopping"` after a successful unload
  call until the row disappears. The × is a disabled button in that
  state and the chip reads `Stopping…` — preserve this behavior.
- Selenium harness: `uv run python tests/shot.py [WxH] [scenario...]`
  → `tests/shots/*.png` (chromium + chromedriver at /usr/bin).
  `WxH` sets the window size (e.g. `840x650`); scenarios incl.
  simulate/simcard/live/tucked/verifytab/config/configvar/one/multi/bigctx/overload/empty.
  `QFIT_BASE=http://127.0.0.1:8402` shoots a dev daemon (`qfit serve --port 8402`).
- **Live is the DEFAULT mode** — `boot()` calls `enterLive()` after
  `route()`, so the board opens on the real ollama state; clicking a
  palette card offers a REAL load (confirm dialog), not a sim add.
  Sim-mode shot.py scenarios call `sim_mode(d)` first (clicks
  `#btn-live` off via the `QFIT.live` flag); `simulate` just hits
  `#btn-capture`.
- Responsive layout: ≤1120px = palette strip on top + stage/loadout
  side-by-side (`▾` shrink button tucks the palette); ≤720px = single
  scroll column. Base `.pal-shrink{display:none}` must stay BEFORE the
  media queries (source-order override). Palette cap uses
  `min(px, Nvh)` so short windows don't get squeezed.
- `node --check` each `qfit/web/*.js`; `uv run python -m unittest
  tests/test_core.py tests/test_runtimes.py tests/test_ollama_config.py` needs
  neither ollama nor a GPU.
- `ui.js` (palette, shortcut sheet) is shared with quant_lab; its classes are
  `kpal-*` because `.pal-*` belongs to the model palette.
- `qfit/web/apple-touch-icon.png` is GENERATED from `logo.svg` (Omarchy
  webapp icon auto-detect) — after changing the logo, regenerate:
  `rsvg-convert -w 512 -h 512 qfit/web/logo.svg | magick png:- -trim
  +repage -resize 240x240 -gravity center -background none -extent
  256x256 qfit/web/apple-touch-icon.png`
- ollama `processor` "NN% GPU" counts host-RAM bytes as CPU — for PLE
  archs (qwen4exp, gemma4) that's mmap'd tables, NOT offloaded compute.
  Live mode calls /api/plan on liveSpecs to split host share into
  'cpu-map' (mmap'd) vs 'weights' (real offload → CPU badge).
  Never surface "→ CPU" warnings from raw `size−vram` alone.
- Split packing keeps `SCHED_MIN_HEADROOM_GIB` (0.45) per GPU and only
  spreads over slots that can hold a compute copy (`_spread_usable`) —
  a too-full GPU doesn't join a split. Aux (mmproj/draft) reserves room
  on the roomiest GPU *before* weight shares are computed.
- Auto-fit (app.js): `CTX_LADDER` is DESCENDING — `find(c=>c<cur)` steps
  one rung; `.reverse()` would jump to 2048 (was a bug). `autoFitAll`
  = shrink-hog fixpoint + add-order restore pass.
- Restart pattern: `pkill -f 'qfit [s]erve'` — a plain `qfit serve`
  pattern self-matches the invoking shell's cmdline and kills it. Do
  not put `uv run qfit serve` in the SAME shell command as the pkill;
  that also self-matches. Kill exact pids or restart in separate calls.
- Palette groups ctx variants by family stem (strip `-Nk` suffix);
  identical-weights variants (same size_gb+quant, e.g. qwen4-256k ≡
  qwen4-1m) collapse to ONE card — rep = largest ctx suffix, siblings
  noted in the tooltip. Different-size siblings (smollm2 135m/360m)
  stay separate.
- tooltips are `data-tip` + `#tip` delegation (sieve-style), SVG
  segments keep the mouse-follow `tip()`.
- Node-inspector RICH tooltips: rows carry `data-tipid` (+ optional
  `data-tipc` = live "model · part — GiB" title); `tipRich()` renders
  `NP_TIPS[id]` = `{t,b,s}` (title/body-html/`▸ sizing` footer) into
  `#tip.rich` (tt-t/tt-b/tt-s styling). `npRow`/`npMeter` take a tipid
  as 4th/5th arg, `npRow` a variable name as 5th (adds the file chip); `npSeg` auto-tips per `part` (`seg.*`); `.np-sec`
  headers can carry tipids too. `ollama.*` texts mirror
  `ollama serve --help` (0.40.21) — keep them sizing-framed, not
  encyclopedic. tip() and tipAnchor() must clear the `rich` class.
  shot.py: `tipstore/tipgpu/tipseg/tipcpu/tipram/tippsu/tipsim`.
- verify RAM measurement: ollama runners run as comm `llama-server`
  (NOT "ollama") — `_RUNNER_COMMS` covers both. CPU-mapped weights are
  lazily-faulted mmap: predicted ram_gb = buffer reservation (upper
  bound), actual RSS = resident pages (lower bound, ~1.8 GiB for the
  13 GiB PLE after warmup) — the run notes say so.
- Hw simulation: `sizing.plan()` is pure — feed a synthetic `Hardware`
  (Gpu n/vram/used, ram_*) to test 1/4-GPU/8GB rigs; verified sane
  placements + honest over-capacity verdicts.
- Simulate vs resident: `plan_for` matches each spec against `/api/ps`
  via `canon_name` (bare names get `:latest`). Same ctx + offload=1 +
  parallel=1 → the model keeps its MEASURED footprint (ps size_vram
  carved out of `system_gb` into 'resident' segments, ∝ GPU usage);
  different ctx → `_release_resident` frees its bytes ∝ used, then the
  packer re-places it. Names never in ps stay inside `system_gb`.
- Hybrid/interval archs (qwen35 w/o recurrent_layers list): detected
  via `full_attention_interval` + `ssm.*` keys → `kv_attn_layers`;
  ctx² compute scaled by the attn-layer share; MTP draft KV is f16
  regardless of KV_CACHE_TYPE (lands in `aux_gb`).
- ollama ≥0.40 dropped `processor` from /api/ps — derive it from the
  size_vram/size fraction (cli.py `ps`, verify `actual.processor`).
