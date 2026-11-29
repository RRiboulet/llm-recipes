#!/bin/bash
# Qwen3.6-35B-A3B phase B — draft-mtp speculative decoding on both engines
set -u
WINGET=llama-server
UNSLOTH=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen3.6/Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'

echo "config,tps_run1,tps_run2,tps_run3" > $BASE/qwen-phaseB-results.csv

run_one() {
  NAME="$1"; SRV="$2"; shift 2
  if [ "$SRV" = "-" ]; then SRV="llama-server"; fi
  "$SRV" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen-bench \
    --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --n-cpu-moe 32 \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --jinja "$@" > "$LOGDIR/qwen-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 360); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,FAILED,," >> $BASE/qwen-phaseB-results.csv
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
  # coherence check (2 chat answers) for spec-decode validity
  C1=$(curl -s -m 120 http://127.0.0.1:$PORT/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"In one short sentence, what is the capital of France?"}],"max_tokens":80,"temperature":0.6,"top_p":0.95}' | \
    python -c "import json,sys; r=json.load(sys.stdin); print((r['choices'][0]['message'].get('content') or '')[:120].replace(chr(10),' '))" 2>/dev/null)
  echo "$NAME,$T1,$T2,$T3" >> $BASE/qwen-phaseB-results.csv
  echo "DONE $NAME -> $T1 $T2 $T3 | COHERENCE: $C1"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

run_one B1-winget-mtp2    - --spec-type draft-mtp --spec-draft-n-max 2
run_one B2-winget-mtp4    - --spec-type draft-mtp --spec-draft-n-max 4
run_one B3-b12649-mtp2    "$UNSLOTH" --spec-type draft-mtp --spec-draft-n-max 2
run_one B4-b12649-mtp4    "$UNSLOTH" --spec-type draft-mtp --spec-draft-n-max 4

echo "PHASE_B_COMPLETE"
