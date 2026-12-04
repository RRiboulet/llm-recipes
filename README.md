# Local LLM Recipes

Tuned llama.cpp recipes for running frontier open-weight LLMs on a modest Windows box:

> **Rig**: Intel i5-12400F (6C/12T) · 32 GB DDR4-3000 dual channel (~48 GB/s) · Intel Arc A750 8 GB (Vulkan) · Windows 11

| Recipe | Model | Quant | Active params | Measured decode | Context |
|---|---|---|---|---|---|
| [Inkling 2 Mini](#inkling-2-mini-recipe) | thinkingmachines/Inkling-2-Mini (26.4B MoE) | unsloth UD-Q3_K_XL | 5.4B eff. | **~9.1 t/s** (empty to 8k-filled ctx) | 131 072 |
| [Qwen 3.6 35B A3B](#qwen-36-35b-a3b-recipe) | Qwen3.6-35B-A3B | unsloth UD-Q3_K_XL | ~3B | **~21 t/s** (MTP on; 19.3 at 6.4k fill) | 131 072 |
| [Qwen 4 35B A3B](#qwen-4-35b-a3b-recipe) | Qwen4-35B-A3B | unsloth UD-Q3_K_XL | ~3B (+20.5B engram) | **~16.5 t/s** (MTP d1; 13.7 at 6.4k fill) · PP ~147 | 131 072 (1M native) |
| [Gemma 4 26B A4B](#gemma-4-26b-a4b-recipe) | google/gemma-4-26B-A4B (25.2B MoE) | unsloth UD-Q3_K_XL | 3.8B | **~15–17 t/s** (empty ctx; 5–13 at 6.4k fill) | 262 144 |

All of them use the same trick that makes MoE models viable on an 8 GB GPU + slow DDR4:
**attention, KV cache, dense layers and the draft model live in VRAM (512 GB/s); the expert weights live in system RAM (~48 GB/s)**, split with `--n-cpu-moe`. With only 3-5B active parameters per token, the RAM traffic per token stays small enough for usable speeds.

## Inkling 2 Mini recipe

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is Thinking Machines Lab's "small" multimodal model: 26.4B total parameters, **5.4B effective active**, Apache 2.0, 1M native context, image input, adjustable reasoning depth. Its party trick is a **looped transformer**: the 24-layer model runs layers 6-17 three times per token (48 layer applications from 24 layers of weights), each pass keeping its own KV and conv cache.

### The command

```powershell
# Recommended: just run scripts\start-inkling.bat
# Or copy-paste — note the FULL PATH to the Unsloth build:
& "C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe" `
  --model   "C:\Users\Ronan\LLM\models\inkling\inkling2-mini\Inkling-2-Mini-UD-Q3_K_XL.gguf" `
  --mmproj  "C:\Users\Ronan\LLM\models\inkling\inkling2-mini\mmproj-F16.gguf" `
  --host 0.0.0.0 --port 8080 --alias inkling2-mini-local `
  --ctx-size 131072 --parallel 1 `
  --n-gpu-layers 99 --n-cpu-moe 16 `
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 `
  --threads 8 --threads-batch 8 --ubatch-size 256 `
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 `
  --jinja
```

> If you get `error loading model: unknown model architecture: 'inkling2_loop'`, you ran an old
> `llama-server` (e.g. the winget b11433 on PATH) instead of the Unsloth b12649 binary — use the
> full path above or the start script.

⚠️ **Use `llama-server.exe` from the Unsloth prebuilt (`llama.cpp-unsloth/`), not the winget build.** Inkling needs llama.cpp ≥ b12611 with the per-expert NVFP4 scale fix (#32704) — older builds run but produce garbage (perplexity ~130 instead of 7.65). Unsloth's b12649-mix-c7059d6 Vulkan build also decodes Inkling ~1.2-1.9× faster than mainline llama.cpp on non-CUDA GPUs and supports the DSpark drafter.

### Why each flag

| Flag | Value | Why |
|---|---|---|
| `--model` UD-Q3_K_XL | 13.6 GB | Unsloth Dynamic 3.1 quant, 96.3% top-token agreement vs the lossless Q8_K_XL; experts land at 2-3 bit, attention/dense at 6-8 bit. Same tier as the Qwen recipe. |
| `--mmproj mmproj-F16` | 0.64 GB | Vision encoder (image input). Drop it for text-only to save VRAM. |
| `--model-draft` + `--spec-type draft-dspark` | off | **Benchmarked and disabled**: the DSpark drafter taps the looped decode path, and on this hybrid GPU/RAM split the device ping-pong makes it 35-60% *slower* (see `benchmarks/sweep2-results.csv`). Great on full-GPU setups, not here. |
| `--n-gpu-layers 99` | | Put everything possible on the GPU. |
| `--n-cpu-moe 16` | tuned | Experts of layers 0-15 stay in RAM; layers 16-23's experts (≈2.9 GB) fit in VRAM. 16 was the fastest split that still fits alongside the 131k KV cache (12 and 14 OOM at this ctx). |
| `--flash-attn on` | | Required for the banded/quantized-KV attention path (20 of 24 layers are sliding-window 1024). |
| `--cache-type-k/v q8_0` | | KV cache at 8 bit. The looped layers keep 3 KV copies each, so 131k ctx costs ~2.2 GB of KV in q8_0 vs ~4.4 GB in F16. Unsloth's build fixed the old "q8_0 KV uses more VRAM than F16" bug. |
| `--threads 8` | | Beats 6 by ~25% and destroys 12 by ~60% on the 6C/12T i5-12400F (both CPU-expert GEMMs and queue sync benefit from 6P+2HT). |
| `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0` | | **Official Inkling recommendation: no truncation.** Do not copy Qwen-style 0.6/0.95/20 sampling here. |
| `--jinja` | | Applies the model's chat template, incl. `reasoning_effort` (default `high`; the server also accepts per-request `reasoning_effort`: none/minimal/low/medium/high/xhigh/max). |
| `--ctx-size 131072` | | 128k fits VRAM thanks to the hybrid attention design (only 4 global layers scale with context). Native max is 1M. |

### Sampling differences vs Qwen

Inkling 2 Mini was trained to be sampled at **temperature 1.0 with no truncation** (top-p 1.0, top-k 0, min-p 0), per the model card, generation config and Unsloth's guide. The Qwen recipe's 0.6/0.95/20 settings will noticeably degrade Inkling's output.

### Files

```
models/inkling/inkling2-mini/
├── Inkling-2-Mini-UD-Q3_K_XL.gguf    13.6 GB   main model (unsloth/Inkling-2-Mini-GGUF)
├── dspark-Inkling-2-Mini-Q8_0.gguf    0.5 GB   DSpark drafter (same repo)
└── mmproj-F16.gguf                    0.6 GB   vision projector (same repo)
```

Download:
```bash
pip install -U huggingface_hub
hf download unsloth/Inkling-2-Mini-GGUF `
  Inkling-2-Mini-UD-Q3_K_XL.gguf mmproj-F16.gguf dspark-Inkling-2-Mini-Q8_0.gguf `
  --local-dir C:\Users\Ronan\LLM\models\inkling\inkling2-mini
```

Engine (portable, no install): `app-b12649-mix-c7059d6-windows-x64-vulkan.zip` from
[unslothai/llama.cpp releases](https://github.com/unslothai/llama.cpp/releases/tag/b12649-mix-c7059d6), extracted to `C:\Users\Ronan\LLM\llama.cpp-unsloth\`.

## Qwen 3.6 35B A3B recipe

Qwen3.6-35B-A3B-UD-Q3_K_XL (17.2 GB) on the **winget llama.cpp b11433 (Vulkan)** — the engine already on PATH; the newer builds measured *slower* for this model (Unsloth b12649: ~11 vs ~12.5 t/s no-MTP; its optimizations are Inkling-specific). The measured-best config below updates the original script: `--no-mmap` removed (b11433 rejects it), `--n-cpu-moe 36` instead of 32, threads 8 instead of 6, ctx 131072, and **draft-mtp ON at depth 2 — validated stable** (50-95% acceptance, no invalid tokens; the old "unstable on Vulkan" note predates this build).

```powershell
# scripts/start-qwen.ps1
llama-server `
  --model "C:\Users\Ronan\LLM\models\qwen\qwen3.6\Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf" `
  --host 0.0.0.0 --port 8080 --alias qwen3.6-35b-a3b-local `
  --ctx-size 131072 --parallel 1 `
  --n-gpu-layers 99 --n-cpu-moe 36 `
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 `
  --threads 8 --threads-batch 8 --ubatch-size 256 `
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 `
  --repeat-penalty 1.00 --presence-penalty 0.00 `
  --spec-type draft-mtp --spec-draft-n-max 2 `
  --jinja
```

The GGUF contains embedded MTP head tensors — `draft-mtp` needs no separate draft model. Set `$EnableMTP = $false` in the script if you ever see invalid-token errors on a future build (costs ~30% decode speed).

### Measured (winget b11433, ctx 131072, q8_0 KV, threads 8)

| Config | Decode t/s |
|---|---|
| no MTP | 9.9–12.6 |
| draft-mtp depth 2, n-cpu-moe 32 (old recipe) | 13.6–18.5 |
| **draft-mtp depth 2, n-cpu-moe 36** | **20.3–21.3** |
| draft-mtp depth 2, n-cpu-moe 48 (all experts CPU) | 15.9–18.4 |
| draft-mtp depth 2, n-cpu-moe 40 / 44 / 28 / 24 | 11.1–14.6 / 12.2–13.9 |
| draft-mtp depth 4 | 9.1–13.4 (rejected drafts waste compute) |
| threads 6 vs 8 (ncmoe 32 + mtp2) | 16.1–16.9 vs 17.3–18.5 |
| Unsloth b12649 + mtp2 (engine comparison) | 13.4–14.8 |
| **6.4k context filled, ncmoe 36 + mtp2** | **19.3** (decode barely drops) |
| 6.4k context filled, ncmoe 32 + mtp2 (old recipe) | 13.8 |

Prompt processing: **75.8 t/s** at n-cpu-moe 36 vs 40 t/s at 32 (6.4k tokens). The split profile is non-monotonic — 36 experts-on-CPU is the sweet spot on every dimension (empty-ctx decode, filled-ctx decode, PP); 40/44 fall off a cliff. See `benchmarks/qwen-phase*.csv`.

### Notes

- The old `start-qwen.ps1` (Sep 2026) referenced `--no-mmap`, which winget b11433 rejects (`error: invalid argument: --no-mmap`) — the updated script drops it (it only affected load behavior, not steady-state speed).
- The SYCL build in `C:\Users\Ronan\LLM\llama.cpp\` (b8759) predates the Qwen3.6 architecture and cannot load this model.
- Thinking model: responses come back with `reasoning_content` first; give it enough `max_tokens` or the answer stays inside the reasoning block.

## Qwen 4 35B A3B recipe

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (launched 2026-12-04, Apache-2.0) is Qwen's new 35B MoE: **3B active parameters**, plus a **20.5B n-gram ("engram") embedding table** at layer 2 and a **2B MTP head**. 40 layers in a 3+1 pattern (3× Gated DeltaNet → MoE, then 1× sparse attention → MoE), hidden 2048, 256 experts with 8 active, **1M native context**, vision input. Same trick as the other recipes — attention, KV cache, dense layers in VRAM; **experts in RAM via `--n-cpu-moe`; the engram table demand-paged from disk** so it never eats VRAM.

**Engine: Unsloth prebuilt `b12966-mix-e49c75f` (Vulkan)** — the day-zero build released 2026-12-04, merging upstream b12966 with `model: qwen4` (ggml-org/llama.cpp#33626, merged 2026-12-03) and the qwen4exp MTP heads (unslothai/llama.cpp#240). Use the FULL PATH (`C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe`). The winget b11433 on PATH and the older Unsloth b12649 **predate Qwen4 support and cannot load this model** (`unknown model architecture`). Full sweep in `benchmarks/qwen4-phase*.csv`: **`--n-cpu-moe 36` is the best-median split** (38/40 land within run noise of it; 28/32 clearly behind — the profile is non-monotonic like Qwen3.6's), threads 8, ubatch 256 — and **draft-mtp at depth 1**: d1 beat the default depth 2 by ~1.2 t/s on empty context in all three test groups, and the two depths tie at filled context (9 interleaved samples per side).

```powershell
# Recommended: just run scripts\start-qwen4.bat
# Or copy-paste — note the FULL PATH to the Unsloth build:
& "C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe" `
  --model   "C:\Users\Ronan\LLM\models\qwen\qwen4\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" `
  --mmproj  "C:\Users\Ronan\LLM\models\qwen\qwen4\mmproj-F16.gguf" `
  --host 0.0.0.0 --port 8080 --alias qwen4-35b-a3b-local `
  --ctx-size 131072 --parallel 1 `
  --n-gpu-layers 99 --n-cpu-moe 36 `
  --load-mode mmap --lazy-mode on --override-tensor "per_layer_token_embd=CPU" `
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 `
  --threads 8 --threads-batch 8 --ubatch-size 256 `
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 `
  --repeat-penalty 1.00 --presence-penalty 0.00 `
  --spec-type draft-mtp --spec-draft-n-max 1 `
  --jinja
```

Point `--model` at the `00001-of-00002` file; llama.cpp picks up the second shard (the engram table) automatically.

### Measured (Unsloth b12966, ctx 131072, q8_0 KV, threads 8, warm cache)

| Config | Decode t/s |
|---|---|
| no MTP | 14.2–14.9 |
| **draft-mtp depth 1 (recipe), 5-run validation** | **16.4–17.4** (median 16.5; best warm runs 18.3–18.7) |
| draft-mtp depth 2 (Unsloth default) | 14.4–18.8, warm median 15.8–16.2 (d1 wins empty ctx by ~1.2 in all 3 groups) |
| draft-mtp depth 1 vs 2 **at 6.4k fill** (9 samples/side, interleaved) | tie: d1 14.1–19.3 med 17.4, d2 11.9–23.2 med 16.5 — spread is draft-acceptance variance (0.31–0.91 at temp 1.0), not depth |
| draft-mtp depth 4 | 9.4–14.4 (rejected drafts waste compute) |
| **6.4k context filled, fresh ingest, d1, ubatch 256** | **13.7 decode / 146.6 PP** (first ingest after load; warm filled-ctx decode 14.1–19.3) |
| 6.4k fill, ubatch 512 / 1024 | 10.5 / 10.7 decode, 163.5 / 174.5 PP (PP up, decode down) |
| ctx 262144, d1 | 11.3 empty / 12.8 at 6.4k fill, PP 108.8 — fits the 8 GB A750, ~30% slower; draft acceptance collapses to 0.21–0.38 there, so MTP is nearly dead at 262k |
| n-cpu-moe 28 / 32 (phase A, partly cold) / 38 / 40 / 42 / 44 (phase B, warm interleaved) | 14.0 / 13.3 / 15.3 / 15.4 / 13.9 / 14.9 medians |
| threads 6 / 10 / 12 (d2) | 16.1 / 15.1 / 6.8 (12 collapses as always) |
| `--load-mode none` (no mmap) | 15.2 — slower, keep mmap + lazy |
| `--moe-cache-mib auto` | no gain (medians 15.7–17.4 ≈ baseline) |

The n-cpu-moe profile is non-monotonic like Qwen3.6's and lands on the same 36 (38/40 within noise of it, 28/32 clearly behind, 42 the worst of the top half). MTP draft acceptance spans 0.31–0.91 at the official temp 1.0 — that variance, not any flag, drives most of the run-to-run spread. The first generation after a fresh load pays soft-page-fault costs — a long-running server sits at the top of the range.

**vs Qwen 3.6 35B-A3B:** decode ~16.5 vs ~21 t/s (the per-token engram lookup + DeltaNet conv add work), but prompt processing is **~2×** (146.6 vs 75.8 t/s on the same 6.4k fill) and 262k context actually fits. For coding-agent workloads (long prompts, shorter replies) that is usually the better trade.

### Why each flag

| Flag | Value | Why |
|---|---|---|
| `--model` UD-Q3_K_XL | 19.4 GB + 11.5 GB engram shard | Same Unsloth Dynamic 3.1 tier as the other recipes. Every quant in `unsloth/Qwen4-35B-A3B-GGUF` is **two files** — the second holds only the 20.5B `per_layer_token_embd` n-gram table (see `engram/README.md` there for swapping the table at other precisions). |
| `--mmproj mmproj-F16` | 0.9 GB | Vision encoder (image-text-to-text). Drop it (`$EnableVision = $false` in the script) for text-only. |
| `--load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU` | | Unsloth's recommended engram handling: the n-gram table is demand-paged from SSD/RAM instead of being GPU-offloaded, where it would thrash the 8 GB VRAM. |
| `--n-gpu-layers 99` | | Put everything possible on the GPU. |
| `--n-cpu-moe 36` | measured | Experts of layers 0-35 in RAM, 36-39 in VRAM — **best median of the sweep, same split as Qwen3.6**. 38/40 land within run noise (15.3/15.4 vs 16.05); 28/32 are clearly behind; 42 is the worst of the top half (see `benchmarks/qwen4-phase{A,B}-results.csv`). |
| `--flash-attn on` + `--cache-type-k/v q8_0` | | 10 of 40 layers are full attention (every 4th); flash-attn + q8_0 KV keeps 131k context in VRAM (~1.7 GB). |
| `--threads 8 --ubatch-size 256` | measured | Threads: 6 ties (16.1 vs 16.0), 10 loses, 12 collapses (6.8). Ubatch 256 keeps decode at fill highest (13.7 vs ~10.7 at 1024); PP still rises to 174.5 at ub 1024 if you prefer PP over decode. |
| `--spec-type draft-mtp --spec-draft-n-max 1` | embedded MTP | The MTP head is embedded in every Unsloth quant — no separate draft file. **d1 wins empty context by ~1.2 t/s over the d2 default in all three test groups** (each extra draft step ping-pongs across the CPU/GPU expert boundary); at 6.4k fill the two depths tie (9 interleaved samples/side, spread is acceptance noise). Acceptance 0.31–0.91 at temp 1.0, no invalid tokens. Toggle `$EnableMTP` in the script (off costs ~12%). |
| `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | | **Qwen4's official thinking-mode sampling — different from Qwen3.6's 0.6/0.95/20.** Non-thinking mode: `--reasoning off` + `temp 0.7, top-p 0.8, presence-penalty 1.5` (model card / Unsloth guide). |
| `--ctx-size 131072` | | 128k fits VRAM at q8_0 KV with the 10 full-attention layers. Native max is 1M — anything above ~131k needs a VRAM budget check first. |
| `--jinja` | | Chat template; reasoning effort via `reasoning_effort` (default `high`; also `xhigh`/`low`/`off`). |

### Files

```
models/qwen/qwen4/
├── UD-Q3_K_XL/
│   ├── Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf   19.4 GB   weights + embedded MTP
│   └── Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf   11.5 GB   engram (n-gram) table only
└── mmproj-F16.gguf                                    0.9 GB    vision projector
```

Download:

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF `
  --include "UD-Q3_K_XL/*" "mmproj-F16.gguf" `
  --local-dir C:\Users\Ronan\LLM\models\qwen\qwen4
```

Engine: `app-b12966-mix-e49c75f-windows-x64-vulkan.zip` from [unslothai/llama.cpp releases](https://github.com/unslothai/llama.cpp/releases/tag/b12966-mix-e49c75f), extracted to `C:\Users\Ronan\LLM\llama.cpp-unsloth\`.

### Notes

- Full sweep 2026-12-04 on the A750 rig (`benchmarks/bench-qwen4{,-b,-c,-d,-e,-f,-f2}.sh` → `qwen4-phase{A,B,C,D,E,F,F2}-results.csv`): A/B sweep the split, C the knobs, D the d1/d2 empty-ctx head-to-head, E the final validation, F/F2 the d1-vs-d2 filled-context head-to-head (a reviewer flagged that D was empty-ctx only). `--load-mode none` and `--moe-cache-mib auto` were benchmarked and rejected.
- Thinking model: responses come back with `reasoning_content` first; give it enough `max_tokens` or the answer stays inside the reasoning block. The b12966 server enables "preserve thinking" (carries reasoning across turns) by default.
- 262k context fits the 8 GB A750 (~11–13 t/s, PP 108.8) if you need it — raise `--ctx-size` and accept the decode cost (MTP draft acceptance also collapses to 0.21–0.38 at that size); native max is 1M.
- Unsloth's hardware table: the 3-bit quant needs ~17-19 GB RAM+VRAM with the engram on SSD — fits this 32 GB RAM + 8 GB VRAM box once the experts are split with `--n-cpu-moe`.

## Gemma 4 26B A4B recipe

**Why this one is the best Gemma for this box:** the dense 31B (30.7B active) would stream ~17 GB of weights over DDR4 every token (~1-2 t/s, unusable), and the 12B is weaker on every benchmark (MMLU Pro 77.2 vs 82.6, AIME 88.3 vs 77.5). Gemma-4-26B-A4B is a MoE with **3.8B active parameters** — the same trick as the Qwen/Inkling recipes: experts in RAM, attention + KV + dense in VRAM.

Gemma-4-26B-A4B-UD-Q3_K_XL (12.9 GB) on the **Unsloth prebuilt b12649-mix-c7059d6 (Vulkan)** — use the FULL PATH (`C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe`). The winget b11433 on PATH also loads `gemma4` but measured ~5-8% slower at the winning split. 256k native context fits in VRAM at q8_0 KV.

```powershell
# Recommended: just run scripts\start-gemma.bat
# Or copy-paste — note the FULL PATH to the Unsloth build:
& "C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe" `
  --model   "C:\Users\Ronan\LLM\models\gemma\gemma4-26b-a4b\gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf" `
  --mmproj  "C:\Users\Ronan\LLM\models\gemma\gemma4-26b-a4b\mmproj-F16.gguf" `
  --host 0.0.0.0 --port 8080 --alias gemma4-26b-a4b-local `
  --ctx-size 262144 --parallel 1 `
  --n-gpu-layers 99 --n-cpu-moe 22 `
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 `
  --threads 8 --threads-batch 8 --ubatch-size 1024 `
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 `
  --jinja
```

### Why each flag

| Flag | Value | Why |
|---|---|---|
| `--model` UD-Q3_K_XL | 12.9 GB | Unsloth Dynamic quant, same tier as the other recipes; experts land at 2-3 bit. Fits 32 GB RAM with room for the 256k KV cache. |
| `--mmproj mmproj-F16` | 1.2 GB | Vision encoder (image input). Drop it for text-only to save VRAM. |
| `--model-draft` + `--spec-type draft-mtp` | off | **Benchmarked and disabled**: the MTP drafter (Q8_0, downloaded alongside) ping-pongs across the CPU/GPU expert split — mtp depth 2 ≈ 12 t/s, depth 4 ≈ 8 vs ~16 without (phase B). Same lesson as Inkling's DSpark: speculative decoding loses on hybrid splits. |
| `--n-gpu-layers 99` | | Put everything possible on the GPU. |
| `--n-cpu-moe 22` | tuned | Experts of layers 0-21 stay in RAM; layers 22-29's experts fit in VRAM alongside the 256k q8_0 KV. The split profile is non-monotonic again: 22 → 16.8-17.3 t/s, 24 → 16.1, 20 → 14.1, 30 (all CPU) → 14.5, 0 (all GPU) → 6.4. |
| `--flash-attn on` | | Required for the banded/quantized-KV sliding-window attention (25 of 30 layers use window 1024). |
| `--cache-type-k/v q8_0` | | 8-bit KV keeps the 256k context in VRAM. |
| `--threads 8` | | 6 and 10 tie (~15-16 t/s), 12 collapses (4.9-12.5) on the 6C/12T i5-12400F. |
| `--ubatch-size 1024` | | Opposite of the Inkling recipe: bigger ubatches are free for decode (~15 t/s at 256/512/1024) and PP scales up — 43.5 t/s @ 256 → 60 @ 512 → **70.6 @ 1024** on a 6k-token prompt. |
| `--temp 1.0 --top-p 0.95 --top-k 64` | | **Google's official Gemma 4 sampling config** (model card + Unsloth docs). Do not copy the Qwen 0.6/0.95/20 or Inkling 1.0/1.0/0 settings here. |
| `--jinja` | | Applies Gemma 4's chat template; thinking is on by default (`<|think|>` in the system prompt). Disable per server with `--chat-template-kwargs '{"enable_thinking":false}'`. |
| `--ctx-size 262144` | | Full 256k native context — verified loading and decoding at this size on the 8 GB A750. |

### Measured (Unsloth b12649, q8_0 KV, threads 8, empty context)

| Config | Decode t/s |
|---|---|
| **ncmoe 22, ctx 131072 (ub 256)** | **16.8–17.3** |
| ncmoe 22, ctx 262144 | 12.4–15.7 |
| ncmoe 24 / 23 / 21 / 20 | 15.8–16.2 / 14.8–15.0 / 13.5–13.9 / 13.8–14.2 |
| ncmoe 30 (all experts CPU) / ncmoe 0 (all GPU) | 14.3–14.6 / 6.3–6.4 |
| winget b11433 @ ncmoe 22 / 24 | 15.1–16.2 / 15.0–16.5 (engine slightly behind) |
| threads 6 / 10 / 12 @ ncmoe 22 | 14.5–16.6 / 15.4–17.0 / 4.9–12.5 |
| MTP depth 2 / 4 @ ncmoe 22 (rejected) | 11.3–12.5 / 5.3–8.7 |
| **6k-token fill, ctx 262144, ub 1024** | **decode 6.7–11.7, PP 70.6 t/s** |

Unlike Inkling, decode **does** drop with context fill (5–13 t/s at 6k filled vs ~15–17 empty) — the 5 full-attention layers with 512-dim global heads scale with context on the A750. PP is the strong suit (~44-71 t/s). See `benchmarks/gemma-phase{A,B,C,D}-results.csv`.

### Files

```
models/gemma/gemma4-26b-a4b/
├── gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf   12.9 GB   main model (unsloth/gemma-4-26B-A4B-it-GGUF)
├── mmproj-F16.gguf                       1.2 GB   vision projector (same repo)
└── mtp-gemma-4-26B-A4B-it-Q8_0.gguf    0.46 GB   MTP drafter (same repo, MTP/ — disabled in the recipe)
```

Download:

```bash
pip install -U huggingface_hub
hf download unsloth/gemma-4-26B-A4B-it-GGUF \
  gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf mmproj-F16.gguf MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --local-dir C:\Users\Ronan\LLM\models\gemma\gemma4-26b-a4b
```

### Notes

- Thinking model: responses come back with `reasoning_content` first; give it enough `max_tokens` or the answer stays inside the reasoning block (same as Qwen).
- Both the winget b11433 and the Unsloth b12649 builds load the `gemma4` architecture fine and produce correct output via `/v1/chat/completions`; raw `/completion` prompts bypass the chat template and can look degenerate on this tokenizer — use the chat endpoint.
- Model card: 30 layers, hidden 2816, 128 experts (8 active + 1 shared), sliding window 1024 with full attention every 6th layer, p-RoPE + unified KV on global layers, vocab 262k, Apache 2.0.

## Benchmarks

Measured on this machine (Unsloth b12649-mix-c7059d6 Vulkan, Arc A750 8 GB, i5-12400F, 32 GB DDR4-3000). Decode = tok/s during generation; PP = prompt-processing tok/s. Reproduction scripts in `benchmarks/`.

### Decode: threads (ctx 8192, all experts on CPU)

| threads | 6 | **8** | 10 | 12 |
|---|---|---|---|---|
| t/s | 6.1–7.2 | **7.7–8.1** | 5.8 | 3.0–3.2 |

### Decode: `--n-cpu-moe` split (threads 8, ctx 131072, `--parallel 1`, q8_0 KV, no draft)

| n-cpu-moe | 24 (all CPU) | 20 | 18 | **16** | 12 (needs ≤ 32k ctx) |
|---|---|---|---|---|---|
| t/s | 7.7–8.1 | 8.0–8.5 | 8.3–8.5 | **8.5–8.7** | 8.7–8.9 (measured at 8k ctx) |

Note: `--n-cpu-moe 18` measured pathologically slow (3.7 t/s) only in runs with `kv_unified=true` (auto 4 slots at small ctx); at `--parallel 1` it is normal. Avoid mid-loop splits (16 < N < 20 keeps the loop core consistent on one device).

### Recipe config verification (n-cpu-moe 16, ctx 131072, threads 8, ubatch 256)

| Scenario | Decode t/s | PP t/s |
|---|---|---|
| Empty context, 128-token generation | **9.0–9.2** | 9–13 (overhead-dominated) |
| 6.8k tokens of context filled | **9.1** | **22** |

Prompt processing is this setup's weak spot (per-token expert reads from DDR4): ~23 t/s. A 4k-token coding prompt takes ~3 minutes to ingest; decode afterwards is unaffected by context fill (hybrid attention: only 4 global layers scale with context). PP knob sweep (`benchmarks/pp-experiments.sh`): ubatch 256 = 22.9 t/s > 512 = 20.2 > 1024 = 17.5; `--moe-cache-mib auto` = 18.2; flash-attn off + F16 KV = 17.3. The recipe's settings are already the fastest combination found — for long prompts, prefer chunked/summarized context over giant pastes.

### DSpark speculative decoding — measured, and rejected

| Config | t/s |
|---|---|
| n-cpu-moe 16, no drafter | **8.2** |
| n-cpu-moe 16 + DSpark depth 2 | 3.1–3.7 |
| n-cpu-moe 18, no drafter | 3.7 (4-slot artifact) |
| n-cpu-moe 18 + DSpark depth 2 | 4.0–5.1 |
| n-cpu-moe 18 + DSpark depth 3 | 4.0–6.1 |
| ctx 131k, n-cpu-moe 18, DSpark depth 2 | 5.5–6.1 |
| ctx 131k, n-cpu-moe 18, no drafter | **8.3–8.6** |

The drafter taps decoder visits 5/23/41 of the looped sequence; on a split where parts of that path live on CPU, every draft step ping-pongs across PCIe. DSpark is a win on single-device GPUs (Unsloth measures 1.1-1.25×) but a 20-60% loss here. Toggle exists in the script for future builds.

### Also tested, no effect (or worse)

- `--moe-cache-mib auto` (dynamic expert VRAM cache): decode 8.1 t/s ≈ baseline; PP 18.2 vs 22.9 with plain ubatch 256. No gain.
- `--load-mode none` (vs mmap): inconclusive/noisy, no gain.
- Larger ubatches: no decode effect, and *slower* prompt processing (ubatch 512: 20.2 t/s PP, 1024: 17.5 vs 22.9 at 256) — keep `--ubatch-size 256`.
- Flash-attn off + F16 KV: PP 17.3 t/s (worse) and KV would not fit 131k ctx. Keep fa on + q8_0.

## Why llama.cpp (platform notes)

- **Strata**: interesting new GGUF engine, but its Intel Arc support is Linux/SYCL-only — "the Mac and Windows builds have no Intel engine". Not usable on this box.
- **vLLM / SGLang**: CUDA (some ROCm) datacenter stacks; no Intel Arc/Vulkan on Windows.
- **Ollama**: for this model, Apple Silicon only; wraps llama.cpp anyway and lags on new architectures.
- **MLX**: Apple-only. **Llama App / Unsloth Desktop**: fine GUIs, same engine underneath, less tunable.
- **llama.cpp (Unsloth prebuilt, Vulkan)**: day-zero `inkling2_loop` support, DSpark speculative decoding, MoE CPU/GPU split, quantized KV with banded attention — the only engine with the full toolbox on Arc + Windows.

## Model background

- 24 layers, hidden 2304, 24 attn heads / 8 KV heads, head_dim 128, vocab 201k
- MoE: 128 experts, 8 active per layer, no shared experts; experts of layers 0-19 stored NVFP4, layers 20-23 MXFP8 in the original checkpoint
- Loop: layers 6-17 ×3 passes (`loop_config`: core 6-18, 3 passes, gate_rank 64)
- Attention: 20/24 layers local (sliding window 1024), 4 global (5, 11, 17, 23); short-conv (sconv) attention with kernel 4
- 1M context native; `reasoning_effort` via chat template; Apache 2.0

Quant options (unsloth UD-Dynamic 3.1, top-token agreement vs UD-Q8_K_XL):

| Quant | Size | Agreement | Note |
|---|---|---|---|
| UD-Q2_K_XL | 9.1 GB | 91.6% | fastest decode |
| UD-IQ3_XXS | 11.7 GB | 94.7% | |
| **UD-Q3_K_XL** | **13.6 GB** | **96.3%** | **this recipe** |
| UD-IQ4_XS | 15.7 GB | 97.7% | |
| UD-Q4_K_XL | 17.6 GB | 98.0% | best quality, needs the split too |
| UD-Q8_K_XL | 22.9 GB | 100% | lossless, still fits 32 GB RAM |
