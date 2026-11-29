#!/bin/bash
# PP (prompt processing) experiments — recipe config with variations, 3.4k-token fill prompt
set -u
SRV=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/mmproj-F16.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks

gen_prompt() {
  python -c "
import json
fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. ' * 200
print(json.dumps({'prompt': fill + ' Continue:', 'n_predict': 16, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0, 'stream': False}))
"
}

run_one() {
  NAME="$1"; shift
  "$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --jinja \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    -c 131072 --parallel 1 -ngl 99 -t 8 -tb 8 "$@" > "$BASE/logs/pp-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 240); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then echo "PP $NAME: SERVER_FAILED"; kill $PID 2>/dev/null; wait $PID 2>/dev/null; return; fi
  sleep 2
  R=$(gen_prompt | curl -s -m 600 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d @- | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('prompt_n=%d prompt_tps=%.1f decode_tps=%.2f' % (t.get('prompt_n',0), t.get('prompt_per_second',0), t.get('predicted_per_second',0)))")
  echo "PP $NAME: $R"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

run_one ub256  -ncmoe 16 --ubatch-size 256
run_one ub512  -ncmoe 16 --ubatch-size 512
run_one ub1024 -ncmoe 16 --ubatch-size 1024
run_one moecache -ncmoe 16 --ubatch-size 512 --moe-cache-mib auto
run_one faoff -ncmoe 16 --ubatch-size 512 --flash-attn off --cache-type-k f16 --cache-type-v f16
echo "PP_SWEEP_DONE"
