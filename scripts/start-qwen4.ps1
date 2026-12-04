# start-qwen4.ps1
# Launches llama-server with Qwen4-35B-A3B (MoE: 35B total / 3B active, + 20.5B engram
# n-gram table, + 2B embedded MTP; vision; 1M native context) for use with the Pi coding
# agent (OpenAI-compatible; local network exposure for devcontainer access)
#
# Engine : Unsloth prebuilt b12966-mix-e49c75f (Vulkan) at C:\Users\Ronan\LLM\llama.cpp-unsloth\
#          FULL PATH required. Day-zero Qwen4 build (released 2026-12-04): merges upstream
#          b12966 incl. "model: qwen4" (ggml-org/llama.cpp#33626) + qwen4exp MTP heads
#          (unslothai/llama.cpp#240). The winget b11433 on PATH and the older Unsloth
#          b12649 predate Qwen4 support and cannot load this model.
#
# Model  : unsloth/Qwen4-35B-A3B-GGUF UD-Q3_K_XL is TWO files - 00001 (weights + embedded
#          MTP, ~19.4 GB) and 00002 (engram n-gram table only, ~11.5 GB) - plus
#          mmproj-F16.gguf for vision. Point --model at the 00001 file; llama.cpp picks
#          up 00002 automatically.
#
# Engram : --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU demand-pages the
#          n-gram table from SSD/RAM instead of loading it into VRAM (Unsloth's Qwen4 guide).
#
# Day-zero recipe: --n-cpu-moe 36 is carried over from the Qwen3.6 sweep as a starting
#          point, NOT yet benchmarked for Qwen4 on this rig - sweep it with
#          benchmarks/bench-qwen4.sh and update this value.
#
# Sampling: Qwen4 thinking mode is temp 1.0 / top-p 0.95 / top-k 20 (NOT Qwen3.6's
#          0.6/0.95/20). Non-thinking: --reasoning off + temp 0.7 / top-p 0.8 /
#          presence-penalty 1.5 (model card).

$EnableMTP = $true      # MTP head is embedded in the quant; depth 2 is Unsloth's default (~1.3x decode)
$EnableVision = $true   # set $false for text-only to save ~0.9 GB VRAM

$mtpArgs = @()
if ($EnableMTP) {
    $mtpArgs = @("--spec-type", "draft-mtp", "--spec-draft-n-max", "2")
}

$visionArgs = @()
if ($EnableVision) {
    $visionArgs = @("--mmproj", "C:\Users\Ronan\LLM\models\qwen\qwen4\mmproj-F16.gguf")
}

& "C:\Users\Ronan\LLM\llama.cpp-unsloth\llama-server.exe" `
  --model "C:\Users\Ronan\LLM\models\qwen\qwen4\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" `
  @visionArgs `
  --host 0.0.0.0 `
  --port 8080 `
  --alias qwen4-35b-a3b-local `
  --ctx-size 131072 `
  --parallel 1 `
  --n-gpu-layers 99 `
  --n-cpu-moe 36 `
  --load-mode mmap `
  --lazy-mode on `
  --override-tensor "per_layer_token_embd=CPU" `
  --flash-attn on `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --threads 8 `
  --threads-batch 8 `
  --ubatch-size 256 `
  --temp 1.0 `
  --top-p 0.95 `
  --top-k 20 `
  --min-p 0.0 `
  --repeat-penalty 1.00 `
  --presence-penalty 0.00 `
  --jinja `
  @mtpArgs
