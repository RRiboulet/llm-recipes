# start-inkling.ps1
# Launches llama-server with Inkling-2-Mini (Thinking Machines Lab) for the Pi coding agent / OpenAI-compatible clients.
#
# Engine : Unsloth llama.cpp prebuilt b12649-mix-c7059d6 (Vulkan, Intel Arc A750 8GB)  -> C:\Users\Ronan\LLM\llama.cpp-unsloth\
# Model  : unsloth/Inkling-2-Mini-GGUF  UD-Q3_K_XL (13.6 GB, 96.3% top-token agreement vs Q8_K_XL)
# Split  : attention + dense + KV + layers 16-23 experts in VRAM, layers 0-15 experts in RAM (DDR4-3000)
# Measured: ~8.7-9.2 tok/s decode (empty/short context), ctx 131072, threads 8. See benchmarks/ in the repo.
#
# NOTE 1: sampling follows the official Inkling-2-Mini recommendation (temp 1.0, no truncation).
#         Do NOT reuse Qwen-style sampling (0.6/0.95/20) with this model.
# NOTE 2: requires llama.cpp >= b12611 with the inkling2_loop + per-expert NVFP4 scale fixes;
#         the winget build (b11433) silently produces garbage with this model.
# NOTE 3: DSpark speculative decoding was benchmarked and is DISABLED: the drafter taps the
#         looped decode path and the GPU<->RAM ping-pong makes it ~35-60% SLOWER on this
#         hybrid split (benchmarks/sweep2-results.csv). Keep $false unless re-benchmarked.

$EnableDSpark = $false

$server   = "C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe"
$modelDir = "C:\Users\Ronan\LLM\models\inkling\inkling2-mini"

$dsparkArgs = @()
if ($EnableDSpark) {
    $dsparkArgs = @(
        "--model-draft", "$modelDir\dspark-Inkling-2-Mini-Q8_0.gguf",
        "--spec-type", "draft-dspark",
        "--spec-draft-n-max", "2",
        "--n-gpu-layers-draft", "99"
    )
}

& $server `
  --model "$modelDir\Inkling-2-Mini-UD-Q3_K_XL.gguf" `
  --mmproj "$modelDir\mmproj-F16.gguf" `
  --host 0.0.0.0 `
  --port 8080 `
  --alias inkling2-mini-local `
  --ctx-size 131072 `
  --parallel 1 `
  --n-gpu-layers 99 `
  --n-cpu-moe 16 `
  --flash-attn on `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --threads 8 `
  --threads-batch 8 `
  --ubatch-size 256 `
  --temp 1.0 `
  --top-p 1.0 `
  --top-k 0 `
  --min-p 0.0 `
  --jinja `
  @dsparkArgs
