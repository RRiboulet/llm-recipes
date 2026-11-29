# Benchmarks

All measurements on:

> i5-12400F (6C/12T) · 32 GB DDR4-3000 dual channel · Intel Arc A750 8 GB · Windows 11 · model `Inkling-2-Mini-UD-Q3_K_XL.gguf` (13.6 GB) or `Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf` (17.2 GB) · flash-attn on · q8_0 KV

Methodology: `llama-server` launched per config, 3 × 128-token generations via `/completion`; numbers are tok/s from the server's own `timings` (decode) and `print_timing` log lines (mid-request). Mid-session behavior measured with a ~6.4-6.8k-token filled context. Two engines are used: **winget llama.cpp b11433 (Vulkan)** for Qwen, **Unsloth b12649-mix-c7059d6 (Vulkan)** for Inkling (each measured faster for its model; see phase A of each sweep).

## Files

### Inkling 2 Mini

| File | What it is |
|---|---|
| `bench-inkling.sh` (sweep 1) | threads 6/8/10/12 at ctx 8192 |
| `bench-inkling-2.sh` (sweep 2) | `--n-cpu-moe` splits, `--moe-cache-mib auto`, `--load-mode none`, DSpark depths |
| `bench-inkling-3.sh` (sweep 3) | splits at ctx 131072 `--parallel 1`, ubatch 256, 8k-fill |
| `pp-experiments.sh` | prompt-processing: ubatch 256/512/1024, MoE VRAM cache, flash-attn off |
| `verify-final.sh`, `verify-fill.sh` | final recipe config verification (decode + filled-context) |
| `sweep-results.csv`, `sweep2-results.csv`, `sweep3-results.csv`, `pp-results.csv` | raw numbers (3 runs per config) |
| `logs/` | full llama-server logs per config |

### Qwen3.6-35B-A3B

| File | What it is |
|---|---|
| `bench-qwen-a.sh` (phase A) | engine comparison: winget b11433 vs Unsloth b12649 vs SYCL b8759 |
| `bench-qwen-b.sh` (phase B) | draft-mtp depths 2/4 on both engines, with coherence checks |
| `bench-qwen-c.sh` (phase C) | ncmoe 24-36 sweep with MTP, threads 6 vs 8, fill test, chat validation |
| `bench-qwen-d.sh` (phase D) | ncmoe 40/44/48, fill + chat validation at ncmoe 36 |
| `qwen-phase[A-D]-results.csv` | raw numbers (3 runs per config) |
| `logs/qwen-*.log` | full llama-server logs per config |

## Key findings — Inkling 2 Mini

1. **Threads: 8 is the sweet spot** on the 6C/12T i5 (6 → +25% going to 8; 12 → -60%). Memory-bound expert GEMMs + Vulkan sync benefit from 6P+2HT.
2. **`--n-cpu-moe 16` is the best split that fits** 131k ctx in 8 GB VRAM (layers 16-23's experts ≈ 2.9 GB on GPU + KV 2.2 GB + attention/dense 1.2 GB + mmproj 0.64 GB). Splits 12/14 need smaller contexts.
3. **Mid-loop splits are pathological** when `kv_unified` is on (4 auto slots): `--n-cpu-moe 18` → 3.7 t/s vs 8.4 at `--parallel 1`. Keep the loop core (layers 6-17) on one side of the split.
4. **DSpark hurts on this hybrid split** (-20 to -60%): the drafter taps the looped decode path; with experts on CPU, each draft step pays PCIe roundtrips. Disabled in the recipe.
5. **Decode is insensitive to context fill** (~9.1 t/s empty and at 6.8k tokens): only 4 global layers scale with context; 20/24 layers use 1024-token sliding windows.
6. **PP is the bottleneck** (~23 t/s): prompt tokens route through CPU experts from DDR4. Prefer chunked/summarized prompts over giant pastes; decode speed afterwards is unaffected. Best PP knob: ubatch 256 (22.9 t/s) > 512 (20.2) > 1024 (17.5); `--moe-cache-mib auto` 18.2; flash-attn off + F16 KV 17.3 — the recipe's settings are the fastest combination found.
7. `--moe-cache-mib auto`, `--load-mode none`: no measurable decode effect in these tests.

## Key findings — Qwen3.6-35B-A3B

1. **The "18 t/s" was draft-mtp**: without MTP the recipe does ~12.5 t/s; with `--spec-type draft-mtp --spec-draft-n-max 2` it hits 18.5 t/s (acceptance 50-95%, mean draft len ~2.4). Depth 4 is *slower* (9-13 t/s). The GGUF has embedded MTP head tensors — no draft model file needed.
2. **`--n-cpu-moe 36` beats the old 32 everywhere**: empty-ctx 20.3-21.3 t/s (vs 13.6-18.5), 6.4k-filled 19.3 t/s (vs 13.8), PP 75.8 t/s (vs 40). The profile is non-monotonic: 40/44 collapse to 11-15, 48 recovers to 16-18, 28/24 stay at 12-14.
3. **MTP on Vulkan b11433 is stable** — validated across timing runs, 6.4k-fill runs and chat requests (no invalid tokens; coherent answers). The old "unstable on Vulkan" comment predates this build.
4. **Engine: winget b11433 wins for Qwen** (vs Unsloth b12649: 12.5 vs 11 no-MTP, 17-18.5 vs 13.4-14.8 with MTP). Opposite of Inkling — keep both binaries.
5. **Threads 8 > 6** with MTP (17.3-18.5 vs 16.1-16.9).
6. **SYCL b8759 cannot load Qwen3.6** (arch too new for that build); it predates the model.
7. The old script's `--no-mmap` is rejected by b11433 (`error: invalid argument: --no-mmap`); it only affected load behavior and is removed from the updated script.
