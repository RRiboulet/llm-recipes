# start-gemma.ps1
# Launches llama-server with Gemma-4-26B-A4B (MoE, 25.2B total / 3.8B active) for use
# with the Pi coding agent (OpenAI-compatible; local network exposure for devcontainer access)
#
# Engine : Unsloth prebuilt b12649-mix-c7059d6 (Vulkan) at C:\Users\Ronan\LLM\llama.cpp-unsloth\
#          FULL PATH required — the winget b11433 on PATH also loads gemma4 but measured
#          ~5-8% slower at the winning split (benchmarks/gemma-phaseA-results.csv).
#
# Measured (this machine, sweeps in benchmarks/gemma-phase{A,B,C,D}-results.csv):
#   empty ctx, 262k ctx : ~15-17 t/s decode   (ncmoe 22; sweep: 30->14.5, 24->16.1, 22->17.3, 20->14.1)
#   6.4k fill, 262k ctx : decode ~5-13 t/s (global-attn layers scale with ctx), PP ~44 t/s @ ub 256,
#                         ~70 t/s @ ub 1024 (phase C/D) — hence --ubatch-size 1024
#   MTP drafter         : benchmarked and DISABLED — draft steps ping-pong CPU<->GPU across
#                         the expert split (mtp2: ~12 t/s, mtp4: ~8 vs ~16 no draft)
#
# Model: unsloth/gemma-4-26B-A4B-it-GGUF UD-Q3_K_XL (12.9 GB) + mmproj-F16 (1.2 GB)
#        Apache-2.0. 256k native context fits in VRAM at q8_0 KV with ncmoe 22.

$EnableMTP = $false   # keep off on this hybrid GPU/RAM split; toggle to experiment

$mtpArgs = @()
if ($EnableMTP) {
    $mtpArgs = @("--model-draft", "C:\Users\Ronan\LLM\models\gemma\gemma4-26b-a4b\mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
                 "--spec-type", "draft-mtp", "--spec-draft-n-max", "4")
}

& "C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe" `
  --model   "C:\Users\Ronan\LLM\models\gemma\gemma4-26b-a4b\gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf" `
  --mmproj  "C:\Users\Ronan\LLM\models\gemma\gemma4-26b-a4b\mmproj-F16.gguf" `
  --host 0.0.0.0 --port 8080 --alias gemma4-26b-a4b-local `
  --ctx-size 262144 --parallel 1 `
  --n-gpu-layers 99 --n-cpu-moe 22 `
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 `
  --threads 8 --threads-batch 8 --ubatch-size 1024 `
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 `
  --jinja `
  @mtpArgs
