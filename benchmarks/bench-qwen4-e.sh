#!/bin/bash
# Qwen4-35B-A3B phase E — final validation of the winning recipe:
# ncmoe 36, MTP draft d1, threads 8, ctx 131072, q8_0 KV, mmap+lazy, engram on CPU.
# E1: 5x decode at empty ctx (headline). E2-E4: 6.4k fill at ubatch 256/512/1024
# (decode at fill + prompt-processing comparison). E5: ctx 262144 probe (VRAM limit).
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'
MTP1="--spec-type draft-mtp --spec-draft-n-max 1"

echo "scenario,tps" > $BASE/qwen4-phaseE-results.csv

gen_tps() {
  curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$PROMPT" | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print(f\"{t.get('predicted_per_second',0):.2f}\")" 2>/dev/null
}

start_server() {
  CTX="$1"; UB="$2"; NAME="$3"
  "$LLAMA" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen4-bench \
    --ctx-size $CTX --parallel 1 --n-gpu-layers 99 --n-cpu-moe 36 \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --threads 8 --threads-batch 8 --ubatch-size $UB \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --jinja $MTP1 > "$LOGDIR/qwen4-E-$NAME.log" 2>&1 &
  PID=$!
  for i in $(seq 1 600); do
    if ! kill -0 $PID 2>/dev/null; then echo "DIED"; return 1; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then return 0; fi
    sleep 1
  done
  echo "TIMEOUT"; return 1
}

stop_server() { kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 3; }

gen_fill() {
  python -c "
import json
fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. ' * 400
print(json.dumps({'prompt': fill + ' Continue the technical discussion:', 'n_predict': 128, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'stream': False}))
"
}

fill_stats() {
  gen_fill | curl -s -m 900 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d @- | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('decode %.2f | PP %.1f | prompt_n %d' % (t.get('predicted_per_second',0), t.get('prompt_per_second',0), t.get('prompt_n',0)))"
}

# E1: headline — 5 runs, empty ctx, ub 256
if start_server 131072 256 final5x; then
  WARM=$(gen_tps)
  for i in 1 2 3 4 5; do
    echo "E1-final-run$i,$(gen_tps)" >> $BASE/qwen4-phaseE-results.csv
  done
  echo "E1 warmup was $WARM"
  # chat sanity on the same server
  curl -s -m 120 http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"In one short sentence, what is the capital of France?"}],"max_tokens":500,"temperature":1.0,"top_p":0.95}' | \
    python -c "
import json,sys
r=json.load(sys.stdin)
m=r['choices'][0]['message']
print('E1-CHAT content=%r reasoning_len=%d' % ((m.get('content') or '')[:120], len(m.get('reasoning_content') or '')))
"
  stop_server
else
  echo "E1,FAILED" >> $BASE/qwen4-phaseE-results.csv
  stop_server
fi

# E2-E4: 6.4k fill at ubatch 256 / 512 / 1024
for UB in 256 512 1024; do
  if start_server 131072 $UB fill-ub$UB; then
    echo "E2-fill-ub$UB,$(fill_stats | tr ' |' ',,')" >> $BASE/qwen4-phaseE-results.csv
    stop_server
  else
    echo "E2-fill-ub$UB,FAILED" >> $BASE/qwen4-phaseE-results.csv
    stop_server
  fi
done

# E5: ctx 262144 probe
if start_server 262144 256 ctx262k; then
  echo "E5-ctx262k-empty,$(gen_tps)" >> $BASE/qwen4-phaseE-results.csv
  echo "E5-ctx262k-fill,$(fill_stats | tr ' |' ',,')" >> $BASE/qwen4-phaseE-results.csv
  stop_server
else
  echo "E5-ctx262k,FAILED_TO_LOAD" >> $BASE/qwen4-phaseE-results.csv
  stop_server
fi

grep -h "draft acceptance" $LOGDIR/qwen4-E-final5x.log | tail -3
echo "PHASE_E_COMPLETE"
