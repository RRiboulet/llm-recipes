#!/bin/bash
# Qwen4-35B-A3B phase B — interleaved warm-cache ncmoe candidates {36,38,40,42,44}, MTP d2, t8.
# Phase A showed a cold->warm page-cache drift that favored later configs; this pass
# interleaves every candidate x 3 rounds on a fully warm cache for a fair comparison.
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'
MTP2="--spec-type draft-mtp --spec-draft-n-max 2"

echo "config,round,tps_run1,tps_run2" > $BASE/qwen4-phaseB-results.csv
echo "availableMB_at_start: $(powershell.exe -NoProfile -Command '(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes')" | tee $BASE/qwen4-phaseB-notes.txt

run_one() {
  NCMOE="$1"; ROUND="$2"
  NAME="B-ncmoe${NCMOE}-r${ROUND}"
  "$LLAMA" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen4-bench \
    --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --n-cpu-moe $NCMOE \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --jinja $MTP2 > "$LOGDIR/qwen4-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 240); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "ncmoe${NCMOE},${ROUND},FAILED," >> $BASE/qwen4-phaseB-results.csv
    echo "DONE $NAME -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  T1=""; T2=""
  for i in 1 2; do
    T=$(curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$PROMPT" | \
        python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print(f\"{t.get('predicted_per_second',0):.2f}\")" 2>/dev/null)
    if [ -z "$T" ]; then T="ERR"; fi
    if [ $i -eq 1 ]; then T1=$T; else T2=$T; fi
  done
  echo "ncmoe${NCMOE},${ROUND},${T1},${T2}" >> $BASE/qwen4-phaseB-results.csv
  echo "DONE $NAME -> $T1 $T2"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

for ROUND in 1 2 3; do
  for NCMOE in 36 38 40 42 44; do
    run_one $NCMOE $ROUND
  done
done
echo "PHASE_B_COMPLETE"
