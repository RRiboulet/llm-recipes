#!/bin/bash
# Inkling-2-Mini UD-Q3_K_XL flag sweep — llama.cpp Unsloth b12649-mix-c7059d6 (Vulkan, Intel Arc A750)
# Each config: load server, 3 generations of 128 tokens, record tokens/s from /completion timings.
set -u

SRV=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/mmproj-F16.gguf
DFT=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/dspark-Inkling-2-Mini-Q8_0.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks
LOGF=$BASE/sweep-results.csv
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "stream": false}'

echo "config,tps_run1,tps_run2,tps_run3" > "$LOGF"

run_one() {
  NAME="$1"; shift
  "$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --jinja \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 "$@" > "$LOGDIR/$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 180); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,FAILED,," >> "$LOGF"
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
  echo "$NAME,$T1,$T2,$T3" >> "$LOGF"
  echo "DONE $NAME -> $T1 $T2 $T3"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

# --- Phase 1: thread count (all experts on CPU) ---
run_one t6-moe24  -c 8192 -ngl 99 -ncmoe 24 -t 6 -tb 6
run_one t8-moe24  -c 8192 -ngl 99 -ncmoe 24 -t 8 -tb 8
run_one t12-moe24 -c 8192 -ngl 99 -ncmoe 24 -t 12 -tb 12

# --- Phase 2: GPU expert split (fixed t6) ---
run_one t6-moe20 -c 8192 -ngl 99 -ncmoe 20 -t 6 -tb 6
run_one t6-moe18 -c 8192 -ngl 99 -ncmoe 18 -t 6 -tb 6
run_one t6-moe16 -c 8192 -ngl 99 -ncmoe 16 -t 6 -tb 6
run_one t6-moe12 -c 8192 -ngl 99 -ncmoe 12 -t 6 -tb 6

# --- Phase 3: dynamic MoE VRAM cache + load mode ---
run_one t6-moe24-cache -c 8192 -ngl 99 -ncmoe 24 --moe-cache-mib auto -t 6 -tb 6
run_one t6-moe24-lmnone -c 8192 -ngl 99 -ncmoe 24 --load-mode none -t 6 -tb 6

# --- Phase 4: DSpark speculative decoding on a mid split ---
run_one dspark2-moe18 -c 8192 -ngl 99 -ncmoe 18 -t 6 -tb 6 -md "$DFT" --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99
run_one dspark3-moe18 -c 8192 -ngl 99 -ncmoe 18 -t 6 -tb 6 -md "$DFT" --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99

# --- Phase 5: final target config (131k ctx, parallel 1) ---
run_one final-131k-dspark2 -c 131072 --parallel 1 -ngl 99 -ncmoe 18 -t 6 -tb 6 -md "$DFT" --spec-type draft-dspark --spec-draft-n-max 2 -ngld 99
run_one final-131k-nodraft -c 131072 --parallel 1 -ngl 99 -ncmoe 18 -t 6 -tb 6

echo "SWEEP_COMPLETE"
