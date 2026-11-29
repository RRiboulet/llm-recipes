#!/bin/bash
# Gemma-4-26B-A4B phase C — fill tests (6.4k ctx), PP knob, final recipe verification
# Winner so far: Unsloth b12649, ncmoe 22, ctx 262144, q8_0 KV, threads 8, ubatch 256, no MTP
set -u
UNSLOTH=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/mmproj-F16.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
CSV=$BASE/gemma-phaseC-results.csv
NODE=/c/Program\ Files/nodejs/node

REQ='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "stream": false}'
FREQ="@$BASE/prompt-6k-fill-gemma.json"

echo "config,tps_run1,tps_run2,tps_run3,extra" > "$CSV"

run_one() {
  NAME="$1"; REQX="$2"; shift 2
  "$UNSLOTH" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --alias gemma-bench \
    --parallel 1 --n-gpu-layers 99 \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
    --jinja "$@" > "$LOGDIR/gemma-C-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 360); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,FAILED,,," >> "$CSV"
    echo "DONE $NAME -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  T1=""; T2=""; T3=""; EXTRA=""
  for i in 1 2 3; do
    T=$(curl -s -m 900 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$REQX" | \
        "$NODE" -e "let d='';process.stdin.on('data',c=>d+=c).on('end',()=>{try{const r=JSON.parse(d);const t=r.timings;const e='decode='+(t.predicted_per_second||0).toFixed(2)+' prompt_n='+(t.prompt_n||0)+' prompt_tps='+(t.prompt_per_second||0).toFixed(1);console.log((t.predicted_per_second||0).toFixed(2)+'|'+e)}catch(e){console.log('ERR')}})")
    if [ -z "$T" ]; then T="ERR"; fi
    TX=${T#*|}; T=${T%%|*}
    if [ $i -eq 1 ]; then T1=$T; EXTRA="$TX"; elif [ $i -eq 2 ]; then T2=$T; else T3=$T; fi
  done
  echo "$NAME,$T1,$T2,$T3,$EXTRA" >> "$CSV"
  echo "DONE $NAME -> $T1 $T2 $T3 | $EXTRA"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

# fill tests at winner split, 131k and 262k ctx
run_one "fill6k-131k-ncmoe22" "$FREQ" --ctx-size 131072 --n-cpu-moe 22
run_one "fill6k-262k-ncmoe22" "$FREQ" --ctx-size 262144 --n-cpu-moe 22
# PP knob: ubatch 512 vs 256 on the fill prompt
run_one "fill6k-262k-ncmoe22-ub512" "$FREQ" --ctx-size 262144 --n-cpu-moe 22 --ubatch-size 512
# empty-ctx decode at final ctx 262144 (recipe verification)
run_one "empty-262k-ncmoe22" "$REQ" --ctx-size 262144 --n-cpu-moe 22

echo "PHASE C COMPLETE"
