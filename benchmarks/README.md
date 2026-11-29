# Benchmarks

All measurements on:

> i5-12400F (6C/12T) · 32 GB DDR4-3000 dual channel · Intel Arc A750 8 GB · Windows 11 · llama.cpp **Unsloth prebuilt b12649-mix-c7059d6** (Vulkan) · model `Inkling-2-Mini-UD-Q3_K_XL.gguf` · q8_0 KV · flash-attn on

Methodology: `llama-server` launched per config, warmed with one request, then 3 × 128-token generations via `/completion`; numbers are tok/s from the server's own `timings` (decode) and `print_timing` log lines (mid-request). Mid-session behavior measured with a ~6.8k-token filled context.

## Files

| File | What it is |
|---|---|
| `bench-inkling.sh` (sweep 1) | threads 6/8/10/12 at ctx 8192 |
| `bench-inkling-2.sh` (sweep 2) | `--n-cpu-moe` splits, `--moe-cache-mib auto`, `--load-mode none`, DSpark depths |
| `bench-inkling-3.sh` (sweep 3) | splits at ctx 131072 `--parallel 1`, ubatch 256, 8k-fill |
| `pp-experiments.sh` | prompt-processing: ubatch 256/512/1024, MoE VRAM cache, flash-attn off |
| `verify-final.sh`, `verify-fill.sh` | final recipe config verification (decode + filled-context) |
| `sweep-results.csv`, `sweep2-results.csv`, `sweep3-results.csv` | raw numbers (3 runs per config) |
| `logs/` | full llama-server logs per config |

## Key findings

1. **Threads: 8 is the sweet spot** on the 6C/12T i5 (6 → +25% going to 8; 12 → -60%). Memory-bound expert GEMMs + Vulkan sync benefit from 6P+2HT.
2. **`--n-cpu-moe 16` is the best split that fits** 131k ctx in 8 GB VRAM (layers 16-23's experts ≈ 2.9 GB on GPU + KV 2.2 GB + attention/dense 1.2 GB + mmproj 0.64 GB). Splits 12/14 need smaller contexts.
3. **Mid-loop splits are pathological** when `kv_unified` is on (4 auto slots): `--n-cpu-moe 18` → 3.7 t/s vs 8.4 at `--parallel 1`. Keep the loop core (layers 6-17) on one side of the split.
4. **DSpark hurts on this hybrid split** (-20 to -60%): the drafter taps the looped decode path; with experts on CPU, each draft step pays PCIe roundtrips. Disabled in the recipe.
5. **Decode is insensitive to context fill** (~9.1 t/s empty and at 6.8k tokens): only 4 global layers scale with context; 20/24 layers use 1024-token sliding windows.
6. **PP is the bottleneck** (~23 t/s): prompt tokens route through CPU experts from DDR4. Prefer chunked/summarized prompts over giant pastes; decode speed afterwards is unaffected. Best PP knob: ubatch 256 (22.9 t/s) > 512 (20.2) > 1024 (17.5); `--moe-cache-mib auto` 18.2; flash-attn off + F16 KV 17.3 — the recipe's settings are the fastest combination found.
7. `--moe-cache-mib auto`, `--load-mode none`: no measurable decode effect in these tests.
