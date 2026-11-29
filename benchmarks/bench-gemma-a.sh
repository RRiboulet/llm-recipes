#!/bin/bash
# Gemma-4-26B-A4B phase A — engine comparison + n-cpu-moe sweep at ctx 131072, threads 8
# Engines: winget b11433 (on PATH) vs Unsloth b12649 prebuilt (Vulkan)
# Measures decode t/s via /v1/chat/completions, 3 x 128 tokens per config.
set -u
WINGET=llama-server
UNSLOTH=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/mmproj-F16.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
CSV=$BASE/gemma-phaseA-results.csv
NODE=/c/Program\ Files/nodejs/node

REQ='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "stream": false}'

echo "config,engine,tps_run1,tps_run2,tps_run3" > "$CSV"

run_one() {
  NAME="$1"; SRV="$2"; ENAME="$3"; shift 3
  "$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --alias gemma-bench \
    --ctx-size 131072 --parallel 1 --n-gpu-layers 99 \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
    --jinja "$@" > "$LOGDIR/gemma-A-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 360); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,$ENAME,FAILED,," >> "$CSV"
    echo "DONE $NAME ($ENAME) -> FAILED (see logs)"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  T1=""; T2=""; T3=""
  for i in 1 2 3; do
    T=$(curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$REQ" | \
        "$NODE" -e "let d='';process.stdin.on('data',c=>d+=c).on('end',()=>{try{const r=JSON.parse(d);console.log((r.timings.predicted_per_second||0).toFixed(2))}catch(e){console.log('ERR')}})")
    if [ -z "$T" ]; then T="ERR"; fi
    if [ $i -eq 1 ]; then T1=$T; elif [ $i -eq 2 ]; then T2=$T; else T3=$T; fi
  done
  echo "$NAME,$ENAME,$T1,$T2,$T3" >> "$CSV"
  echo "DONE $NAME ($ENAME) -> $T1 $T2 $T3"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

# 1) engine comparison at a mid split
run_one eng-winget-ncmoe24 "$WINGET" winget-b11433 --n-cpu-moe 24
run_one eng-unsloth-ncmoe24 "$UNSLOTH" unsloth-b12649 --n-cpu-moe 24

# 2) n-cpu-moe sweep on the Unsloth build (30 layers; experts of layers 0..N-1 in RAM)
for N in 30 26 24 22 20 18 16 12 8 0; do
  run_one "ncmoe$N" "$UNSLOTH" unsloth-b12649 --n-cpu-moe $N
done

# 3) n-cpu-moe sweep on the winget build (same splits, best-of comparison)
for N in 30 24 20 16 8; do
  run_one "w-ncmoe$N" "$WINGET" winget-b11433 --n-cpu-moe $N
done

echo "PHASE A COMPLETE"
