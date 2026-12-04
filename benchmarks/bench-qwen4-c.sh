#!/bin/bash
# Qwen4-35B-A3B phase C — knob sweep at the winning split (ncmoe 36, ctx 131072, q8_0 KV):
# threads 6/10/12, MTP off/d1/d4 (d2 already measured in phase A/B), --load-mode none,
# --moe-cache-mib auto. 3 runs each, warm cache.
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'
NCMOE=36

echo "config,tps_run1,tps_run2,tps_run3" > $BASE/qwen4-phaseC-results.csv
echo "availableMB_at_start: $(powershell.exe -NoProfile -Command '(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes')" > $BASE/qwen4-phaseC-notes.txt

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
  for i in $(seq 1 600); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,FAILED,," >> $BASE/qwen4-phaseC-results.csv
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
  echo "$NAME,$T1,$T2,$T3" >> $BASE/qwen4-phaseC-results.csv
  echo "DONE $NAME -> $T1 $T2 $T3"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

MTP2="--spec-type draft-mtp --spec-draft-n-max 2"
MTP1="--spec-type draft-mtp --spec-draft-n-max 1"
MTP4="--spec-type draft-mtp --spec-draft-n-max 4"

run_one C1-t6-mtp2   --threads 6 --threads-batch 6 $MTP2
run_one C2-t10-mtp2  --threads 10 --threads-batch 10 $MTP2
run_one C3-t12-mtp2  --threads 12 --threads-batch 12 $MTP2
run_one C4-nomtp
run_one C5-mtpd1 $MTP1
run_one C6-mtpd4 $MTP4
run_one C7-loadnone --load-mode none
echo "availableMB_after_C7: $(powershell.exe -NoProfile -Command '(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes')" >> $BASE/qwen4-phaseC-notes.txt
run_one C8-moecache $MTP2 --moe-cache-mib auto
echo "availableMB_at_end: $(powershell.exe -NoProfile -Command '(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes')" >> $BASE/qwen4-phaseC-notes.txt
echo "PHASE_C_COMPLETE"
