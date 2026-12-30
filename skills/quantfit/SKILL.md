---
name: quantfit
description: Drive QuantFit — predict how ollama models fit GPU VRAM/RAM/CPU before loading, and verify by loading for real. Use when asked to size local models, check if a model or loadout fits the hardware, plan GPU/RAM distribution, compare quants/ctx sizes, or verify predictions against real ollama loads. Triggers: "will X fit", "size this model", "how much VRAM does X need", quantfit, qfit, "fit these models", model sizing, KV cache size, CPU offload. Also for ollama configuration questions: "where is OLLAMA_X set", "why does my ollama setting not work", "ollama config", keep-alive, slow model loads, CUDA cache.
---

# QuantFit — agent playbook

QuantFit answers "will these models fit?" for a local ollama box. It
predicts the memory anatomy per device (weights / KV / compute /
CPU-mapped tensors), packs a multi-model loadout the way the ollama
scheduler would, then — on request — loads the models for real and
scores the prediction (`ollama ps` + nvidia-smi). LIVE monitoring also
normalizes standalone llama.cpp and Basalt servers through the provider layer in
`qfit/runtimes/` (read-only — their lifecycle belongs to the process
that launched them).

Server `qfit serve` → :8401. Token at `~/.config/quantfit/token`.
Full ops reference: repo `AGENTS.md`.

## Workflows

### Quick sizing (no load)

```bash
qfit fit llama3.1:8b qwen3.5:4b --ctx 16384          # table: slots+per-model
qfit fit gemma4:e2b-it-q4_K_M --kv q4_0 --offload 0.5
# API: POST /api/plan {"models":[{"name":..,"ctx":..,"kv_type":..,"offload":..}]}
```

Reads: `fits` verdict, per-slot `segments` (gpu0/gpu1/ram, part =
weights|kv|state|compute|host|experts), per-model `warnings`
(clamps, CPU offload, CPU-mapped side-tables, will-download).

### ollama configuration

```bash
qfit config                     # all settings, file:line, checks with fix commands
qfit config OLLAMA_HOST         # one setting: value, what it overrides, how to change it
qfit config --check --json      # exit 2 = something needs attention
```

Start here before editing any ollama file: the settings are spread over a unit,
drop-ins and env files, and an env file beats `override.conf`. Change the file
that `edit.path` names. `state`: `confirmed` = the running server reports it ·
`loaded` = file unchanged since start · `restart`/`changed` = edited since, restart ·
`rejected` = ollama ignored the value (typo). Edits need sudo and a restart that
cuts off running requests, so give the user the commands.

### Verify against hardware

```bash
qfit verify llama3.1:8b --ctx 8192          # loads it, scores pred vs ps
qfit verify smollm2:135m                    # not downloaded → pulls first
```

WARNING: `verify` really loads models — takes tens of seconds (more for
pulls/36GB weights) and owns the GPUs while running. Do NOT fire it when
quant_sieve/quant_flow GPU jobs are active. Unloads afterwards unless
`--keep` / `keep_loaded`.

### Registry (not-downloaded) models

```bash
qfit search qwen3 ; qfit tags qwen3.5
curl -H "$H" 'localhost:8401/api/resolve?name=smollm2:135m'   # ranged GGUF probe
```

Remote arch comes from the GGUF header range-fetch (~2MB; more when the
model has MoE/PLE tensors), cached in `~/.local/share/quantfit/gguf-cache/`.
Stale caches predate fields — delete the dir if results look off.

## Runtime monitor

```bash
curl -H "$H" localhost:8401/api/runtime            # providers + normalized instances
curl -H "$H" 'localhost:8401/api/runtime?refresh=1' # bypass the sub-second cache
```

Rows carry `provider`, `key`, `status` (ready/loading/stopping), VRAM
per GPU, host PSS/RSS, endpoint/pid, slots, ctx, and `can_unload`.
ollama rows are actionable; llama.cpp and basalt rows are monitor-only. ollama uses
past `expires_at` to mean stopping — keep the UI's disabled × +
`Stopping…` behavior intact.

## Interpreting results

- `size_vram` ≈ weights + KV + compute reserve + rotation — that is what
  verification scores against.
- Hybrid SSM archs (qwen35/qwen4exp): KV scales only over non-recurrent
  layers — small KV is correct, not a bug.
- qwen4exp-type models: a multi-GiB `per_layer_token_embd` table sits in
  RAM by design ("experts"/cpu-mapped segment) — VRAM ≪ blob size is
  correct. gemma4 (full PLE) additionally CPU-maps `token_embd`.
- Multimodal/speculative tags carry `projector`/`draft` manifest layers
  that load eagerly on GPU (`aux` segment, ~+0.2 GiB buffers).
- `/api/ps` can under-report `size_vram` badly on multi-blob archs
  (gemma4 shows ~0.3 GiB vs ~3.2 GiB real) — verify detects the
  divergence and scores against the nvidia-smi delta instead; look for
  the "scored vs nvidia-smi" note.
- Ollama splits across GPUs on a pessimistic estimate (f16-priced KV,
  CPU-mapped bytes included) — a "split gpu0+gpu1" plan for a model that
  looks like it fits one card is the scheduler's real behaviour.
- Tiny models show big %-errors because fixed buffers dominate — check
  absolute GiB.

## House rules

- Verify hardware etiquette: serial loads, unload after; still — treat
  the GPUs as owned during a run.
- KV type default = server's `OLLAMA_KV_CACHE_TYPE` (`/etc/ollama.conf`);
  ctx default = model native capped by `OLLAMA_CONTEXT_LENGTH`.
- UI work: `node --check qfit/web/*.js`; screenshots via
  `uv run python tests/shot.py [scenario]` (chromium+chromedriver).
- Runtime provider work: `uv run python -m unittest -v tests/test_runtimes.py`.
