# start-qwen.ps1
# Launches llama-server with Qwen3.6-35B-A3B for use with Pi coding agent
# (Vulkan backend, local network exposure for devcontainer access)

# Toggle this to $true to enable MTP speculative decoding.
# NOTE: draft-mtp has shown instability on the Vulkan backend
# (invalid token / decode failures). Leave $false unless you've
# confirmed it's stable on your current build.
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
  --ctx-size 65536 `
  --n-gpu-layers 99 `
  --flash-attn on `
  --parallel 1 `
  --threads 6 `
  --threads-batch 6 `
  --temp 0.6 `
  --top-p 0.95 `
  --top-k 20 `
  --min-p 0.0 `
  --repeat-penalty 1.00 `
  --presence-penalty 0.00 `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --jinja `
  --no-mmap `
  @mtpArgs
