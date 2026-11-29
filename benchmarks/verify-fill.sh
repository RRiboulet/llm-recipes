#!/bin/bash
# Mid-session fill test: 8k-token prompt then 128 new tokens, recipe config
set -u
SRV=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/mmproj-F16.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks

"$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --jinja \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  -c 131072 --parallel 1 -ngl 99 -ncmoe 16 -t 8 -tb 8 --ubatch-size 256 \
  > "$BASE/logs/fill-recipe-verify.log" 2>&1 &
PID=$!
for i in $(seq 1 240); do
  if ! kill -0 $PID 2>/dev/null; then echo "SERVER DIED"; exit 1; fi
  if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then break; fi
  sleep 1
done
sleep 2
for i in 1 2; do
  python -c "
import json
fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. ' * 400
print(json.dumps({'prompt': fill + ' Continue the technical discussion:', 'n_predict': 128, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0, 'stream': False}))
" | curl -s -m 600 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d @- | \
  python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('decode_tps=%.2f prompt_n=%d prompt_tps=%.1f' % (t.get('predicted_per_second',0), t.get('prompt_n',0), t.get('prompt_per_second',0)))"
done
kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo "FILL_DONE"
