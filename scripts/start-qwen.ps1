# start-qwen.ps1
# Launches llama-server with Qwen3.6-35B-A3B for use with the Pi coding agent
# (OpenAI-compatible; local network exposure for devcontainer access)
#
# Engine : winget llama.cpp b11433 (Vulkan) - ON PATH, unchanged. Measured faster for
#          Qwen3.6 than the newer Unsloth b12649 build (17-18.5 vs 13.4-14.8 t/s with MTP).
#          NOTE: the SYCL build in C:\Users\Ronan\LLM\llama.cpp\ (b8759) cannot load Qwen3.6.
#
# Measured (this machine, full sweep in the llm-recipes repo benchmarks/):
#   empty ctx : ~20-21 t/s   (ncmoe 36; old ncmoe 32 gave 13.6-18.5, no-MTP ~12.5)
#   6.4k fill : ~19.3 t/s    (old config: 13.8)
#   PP        : ~76 t/s      (old config: 40)
#
# Changes vs the old script:
#   - --no-mmap REMOVED: winget b11433 rejects it ("invalid argument: --no-mmap").
#   - --n-cpu-moe 32 -> 36 (best split; profile is non-monotonic, see benchmarks)
#   - ctx 65536 -> 131072, threads 6 -> 8
#   - draft-mtp kept ON (depth 2): validated stable on b11433 across timing, fill
#     and chat runs (acceptance 50-95%, no invalid tokens). If a future build
#     regresses, set $EnableMTP = $false (costs ~30% decode speed).

$EnableMTP = $true

$mtpArgs = @()
if ($EnableMTP) {
    $mtpArgs = @("--spec-type", "draft-mtp", "--spec-draft-n-max", "2")
}

llama-server `
  --model "C:\Users\Ronan\LLM\models\qwen\qwen3.6\Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf" `
  --host 0.0.0.0 `
  --port 8080 `
  --alias qwen3.6-35b-a3b-local `
  --ctx-size 131072 `
  --parallel 1 `
  --n-gpu-layers 99 `
  --n-cpu-moe 36 `
  --flash-attn on `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --threads 8 `
  --threads-batch 8 `
  --ubatch-size 256 `
  --temp 0.6 `
  --top-p 0.95 `
  --top-k 20 `
  --min-p 0.0 `
  --repeat-penalty 1.00 `
  --presence-penalty 0.00 `
  --jinja `
  @mtpArgs
