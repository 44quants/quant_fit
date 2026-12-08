# QuantFit

**Local Models Sizing** — see how ollama models will fit your GPUs, RAM
and CPU *before* you load them.

Drag models from the palette (locally installed, or straight from the
ollama.com registry) onto a drawn machine — QuantFit predicts the real
memory anatomy per device: weights, KV cache, compute reserve, host-side
buffers, and CPU-mapped weight tensors. Then press **test on hardware**
to actually load them and score the prediction against `ollama ps` +
nvidia-smi.

Sibling of [QuantFlow](../quant_flow) (agent flows) and
[QuantSieve](../quant_sieve) (benchmarks) — same stack, same look.

## Stack

`uv` + Python 3.12, typer CLI (`qfit`), FastAPI + uvicorn, stdlib
sqlite3, dependency-free vanilla JS + SVG. Port **8401**.

## Run

```bash
uv run qfit serve          # UI + API on http://127.0.0.1:8401
uv run qfit token          # prints the auth token + login URL
```

Auth: `Authorization: Bearer <token>` or the `qfit_token` cookie —
token lives at `~/.config/quantfit/token` (auto-generated).

## CLI

```bash
uv run qfit hw                        # detected GPUs/RAM/CPU/disk + ollama env
uv run qfit models                    # installed models + resolved arch
uv run qfit search qwen3              # registry search
uv run qfit tags qwen3.5              # registry tag listing
uv run qfit fit llama3.1:8b qwen3.5:4b --ctx 16384
uv run qfit fit gemma4:e2b-it-q4_K_M --kv q4_0 --offload 0.5
uv run qfit verify llama3.1:8b --ctx 8192   # load for real, score the plan
uv run qfit verify smollm2:135m       # pulls it first if missing
uv run qfit pull <model> ; qfit ps ; qfit unload <model>
```

## How the sizing works

Calibrated on ollama 0.40.21 (2× RTX 3090) against
`journalctl -u ollama` buffer lines + `/api/ps` measurements:

- **weights** — GGUF tensor bytes (exact when the tensor table is known,
  else blob/tag size).
- **KV cache** — `ctx × attn_layers × kv_heads × head_dim × 2(K+V) ×
  elem_bytes`; `q8_0=1.0625`, `f16=2`, `q4_0=0.5625` B/element.
  Hybrid SSM archs (qwen35, qwen4exp): only non-recurrent layers scale
  with ctx; recurrent layers hold a fixed state buffer. Sliding-window
  layers (gemma4) cap at their window.
- **compute reserve** — per participating device:
  `max(~200 + 2.4·ctx_k, 1.72e-7·emb_scale·ctx²)` MiB. Grows
  superlinearly; ~0.38× the device total lands in host RAM plus a
  ~0.28 GiB `CPU_Mapped` stub.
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
  ∝ free VRAM; else the remainder offloads to RAM.

Verified errors on this machine: llama3.1:8b −4.6% @8k, −1.5% @128k
(split), qwen4-256k:35b-a3b −2.7% (split, 13 GiB PLE in RAM),
gemma4:e2b +22% (multimodal + draft-MTP — note `/api/ps` under-reports
its `size_vram` ~10×, so verify falls back to the nvidia-smi delta),
qwen3.5:4b −12% (hybrid), smollm2:135m −0.11 GiB abs.

## Not-downloaded models

Registry tags resolve real architecture without pulling weights: the
GGUF header (and the tensor table, when the model has MoE/PLE tensors)
is range-fetched from `registry.ollama.ai` — a few MB — and cached at
`~/.local/share/quantfit/gguf-cache/`. Loading them on a test pulls for
real, with progress in the UI.

## Layout

```
qfit/hw.py       hardware detect (nvidia-smi/rocm-smi fallback, /proc)
qfit/ollama.py   ollama REST client (tags/show/ps/load/pull)
qfit/registry.py ollama.com scrape (search + tags + detail)
qfit/gguf.py     GGUF header + tensor-table parser, local & ranged remote
qfit/resolve.py  name → ModelReq (local /api/show or remote header)
qfit/sizing.py   the calibrated memory model + scheduler emulation
qfit/verify.py   real-load scoring loop
qfit/db.py       sqlite: verifications + saved loadouts
qfit/server.py   FastAPI REST + SSE, token auth, port 8401
qfit/web/        vanilla JS/SVG UI (machine.js draws the computer)
tests/shot.py    selenium screenshot harness (uv run python tests/shot.py)
```
