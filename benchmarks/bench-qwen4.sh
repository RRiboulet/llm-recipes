#!/bin/bash
# Qwen4-35B-A3B phase A — day-zero sweep: ncmoe 28/32/36/40/44 (all MTP d2, t8),
# no-MTP at ncmoe 36, then 6.4k fill + chat sanity at ncmoe 36.
# Engine MUST be the Unsloth b12966-mix-e49c75f build (first with Qwen4 support, #33626):
#   /c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'
MTP2="--spec-type draft-mtp --spec-draft-n-max 2"
NCMOE=36

echo "config,tps_run1,tps_run2,tps_run3" > $BASE/qwen4-phaseA-results.csv

gen_fill() {
  python -c "
import json
fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. ' * 400
print(json.dumps({'prompt': fill + ' Continue the technical discussion:', 'n_predict': 128, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'stream': False}))
"
}

run_one() {
  NAME="$1"; shift
  "$LLAMA" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen4-bench \
    --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --n-cpu-moe $NCMOE \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --jinja "$@" > "$LOGDIR/qwen4-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 360); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,FAILED,," >> $BASE/qwen4-phaseA-results.csv
    echo "DONE $NAME -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  T1=""; T2=""; T3=""
  for i in 1 2 3; do
    T=$(curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$PROMPT" | \
        python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print(f\"{t.get('predicted_per_second',0):.2f}\")" 2>/dev/null)
    if [ -z "$T" ]; then T="ERR"; fi
    if [ $i -eq 1 ]; then T1=$T; elif [ $i -eq 2 ]; then T2=$T; else T3=$T; fi
  done
  echo "$NAME,$T1,$T2,$T3" >> $BASE/qwen4-phaseA-results.csv
  echo "DONE $NAME -> $T1 $T2 $T3"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

NCMOE=28; run_one A1-ncmoe28-mtp2 $MTP2
NCMOE=32; run_one A2-ncmoe32-mtp2 $MTP2
NCMOE=36; run_one A3-ncmoe36-mtp2 $MTP2
NCMOE=40; run_one A4-ncmoe40-mtp2 $MTP2
NCMOE=44; run_one A5-ncmoe44-mtp2 $MTP2
NCMOE=36; run_one A6-ncmoe36-nomtp

# fill + chat sanity at ncmoe 36
NCMOE=36
"$LLAMA" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen4-bench \
  --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --n-cpu-moe 36 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --threads 8 --threads-batch 8 --ubatch-size 256 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --jinja $MTP2 > "$LOGDIR/qwen4-A7-fill36.log" 2>&1 &
PID=$!
for i in $(seq 1 360); do
  if ! kill -0 $PID 2>/dev/null; then break; fi
  if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then break; fi
  sleep 1
done
sleep 2
gen_fill | curl -s -m 900 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d @- | \
  python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('A7-fill36-6k,decode_tps=%.2f,prompt_n=%d,prompt_tps=%.1f' % (t.get('predicted_per_second',0), t.get('prompt_n',0), t.get('prompt_per_second',0)))"
curl -s -m 300 http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"In one short sentence, what is the capital of France?"}],"max_tokens":400,"temperature":1.0,"top_p":0.95}' | \
  python -c "
import json,sys
r=json.load(sys.stdin)
m=r['choices'][0]['message']
c=(m.get('content') or '')
rn=(m.get('reasoning_content') or '')
print('A7-CHAT content=%r reasoning_len=%d' % (c[:150], len(rn)))
"
kill $PID 2>/dev/null; wait $PID 2>/dev/null
echo "PHASE_A_COMPLETE"
