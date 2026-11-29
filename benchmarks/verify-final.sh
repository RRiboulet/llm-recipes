#!/bin/bash
# Final verification: recipe config (ncmoe 16, 131k, parallel 1, t8) with realistic 8k-token session fill
set -u
SRV=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/mmproj-F16.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks

"$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --jinja \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  -c 131072 --parallel 1 -ngl 99 -ncmoe 16 -t 8 -tb 8 --ubatch-size 256 \
  > "$BASE/logs/final-recipe-verify.log" 2>&1 &
PID=$!
for i in $(seq 1 240); do
  if ! kill -0 $PID 2>/dev/null; then echo "SERVER DIED"; exit 1; fi
  if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then break; fi
  sleep 1
done
sleep 2
echo "=== fill test x2 (8k-token prompt, 128 new tokens) ==="
for i in 1 2; do
  curl -s -m 600 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d "@C:/Users/Ronan/LLM/llm-recipes/benchmarks/prompt-8k-fill.json" | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('decode_tps=%.2f prompt_n=%d prompt_tps=%.1f' % (t.get('predicted_per_second',0), t.get('prompt_n',0), t.get('prompt_per_second',0)))"
done
echo "=== short-prompt decode x2 ==="
for i in 1 2; do
  curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" \
    -d '{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "stream": false}' | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('decode_tps=%.2f' % (t.get('predicted_per_second',0)))"
done
kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo "VERIFY_DONE"
