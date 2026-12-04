#!/bin/bash
# Qwen4-35B-A3B phase D — head-to-head at ncmoe 36, t8, ctx 131072, q8_0 KV, warm cache:
# MTP d1 vs d2, each plain and with --moe-cache-mib auto. Interleaved rounds; every load
# gets one warm-up generation (discarded) before 2 measured ones. 8 measured samples per side.
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'
NCMOE=36

echo "config,round,tps_run1,tps_run2" > $BASE/qwen4-phaseD-results.csv

gen_tps() {
  curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$PROMPT" | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print(f\"{t.get('predicted_per_second',0):.2f}\")" 2>/dev/null
}

run_one() {
  NAME="$1"; shift; ROUND="$1"; shift
  "$LLAMA" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen4-bench \
    --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --n-cpu-moe $NCMOE \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --jinja "$@" > "$LOGDIR/qwen4-D-$NAME-r${ROUND}.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 240); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,${ROUND},FAILED," >> $BASE/qwen4-phaseD-results.csv
    echo "DONE D-$NAME-r${ROUND} -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  WARM=$(gen_tps)   # discarded warm-up gen
  T1=$(gen_tps); T2=$(gen_tps)
  echo "$NAME,${ROUND},${T1},${T2}" >> $BASE/qwen4-phaseD-results.csv
  echo "DONE D-$NAME-r${ROUND} -> warmup $WARM then $T1 $T2"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

D1="--spec-type draft-mtp --spec-draft-n-max 1"
D2="--spec-type draft-mtp --spec-draft-n-max 2"

for ROUND in 1 2 3 4; do
  run_one mtpd1        $ROUND $D1
  run_one mtpd2        $ROUND $D2
  run_one mtpd1-cache   $ROUND $D1 --moe-cache-mib auto
  run_one mtpd2-cache   $ROUND $D2 --moe-cache-mib auto
done
echo "PHASE_D_COMPLETE"
