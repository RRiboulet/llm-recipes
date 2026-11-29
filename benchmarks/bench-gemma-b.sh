#!/bin/bash
# Gemma-4-26B-A4B phase B — fine ncmoe, threads, MTP, fill, ubatch, ctx, engine at winner
# Baseline: Unsloth b12649, ncmoe 22, ctx 131072, q8_0 KV, threads 8, ubatch 256
set -u
WINGET=llama-server
UNSLOTH=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/mmproj-F16.gguf
MTP=/c/Users/Ronan/LLM/models/gemma/gemma4-26b-a4b/mtp-gemma-4-26B-A4B-it-Q8_0.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"
CSV=$BASE/gemma-phaseB-results.csv
NODE=/c/Program\ Files/nodejs/node

REQ='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "stream": false}'

# ~6.4k-token fill prompt
"$NODE" -e "
const fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. '.repeat(400);
const req = {prompt: fill + '\n\nContinue the technical discussion:', n_predict: 128, temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0.0, stream: false};
require('fs').writeFileSync('$BASE/prompt-6k-fill-gemma.json', JSON.stringify(req));
"
FREQ="@$BASE/prompt-6k-fill-gemma.json"

echo "config,engine,tps_run1,tps_run2,tps_run3,extra" > "$CSV"

run_one() {
  NAME="$1"; SRV="$2"; ENAME="$3"; REQX="$4"; shift 4
  "$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --alias gemma-bench \
    --parallel 1 --n-gpu-layers 99 \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
    --jinja "$@" > "$LOGDIR/gemma-B-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 360); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "$NAME,$ENAME,FAILED,,," >> "$CSV"
    echo "DONE $NAME ($ENAME) -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  T1=""; T2=""; T3=""; EXTRA=""
  for i in 1 2 3; do
    T=$(curl -s -m 600 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$REQX" | \
        "$NODE" -e "let d='';process.stdin.on('data',c=>d+=c).on('end',()=>{try{const r=JSON.parse(d);const t=r.timings;const e='decode='+(t.predicted_per_second||0).toFixed(2)+' prompt_n='+(t.prompt_n||0)+' prompt_tps='+(t.prompt_per_second||0).toFixed(1);console.log((t.predicted_per_second||0).toFixed(2)+'|'+e)}catch(e){console.log('ERR')}})")
    if [ -z "$T" ]; then T="ERR"; fi
    TX=${T#*|}; T=${T%%|*}
    if [ $i -eq 1 ]; then T1=$T; EXTRA="$TX"; elif [ $i -eq 2 ]; then T2=$T; else T3=$T; fi
  done
  echo "$NAME,$ENAME,$T1,$T2,$T3,$EXTRA" >> "$CSV"
  echo "DONE $NAME ($ENAME) -> $T1 $T2 $T3 | $EXTRA"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

# 1) fine ncmoe around the phase-A winner (ctx 131072)
for N in 21 22 23; do
  run_one "ncmoe$N" "$UNSLOTH" unsloth-b12649 "$REQ" --ctx-size 131072 --n-cpu-moe $N
done

# 2) winget at ncmoe 22 for engine comparison at the winner split
run_one "w-ncmoe22" "$WINGET" winget-b11433 "$REQ" --ctx-size 131072 --n-cpu-moe 22

# 3) threads sweep at ncmoe 22
for T in 6 10 12; do
  run_one "t$T-ncmoe22" "$UNSLOTH" unsloth-b12649 "$REQ" --ctx-size 131072 --n-cpu-moe 22 --threads $T --threads-batch $T
done

# 4) MTP drafter (Q8_0) at ncmoe 22, draft depth 2 and 4
run_one "mtp2-ncmoe22" "$UNSLOTH" unsloth-b12649 "$REQ" --ctx-size 131072 --n-cpu-moe 22 --model-draft "$MTP" --spec-type draft-mtp --spec-draft-n-max 2
run_one "mtp4-ncmoe22" "$UNSLOTH" unsloth-b12649 "$REQ" --ctx-size 131072 --n-cpu-moe 22 --model-draft "$MTP" --spec-type draft-mtp --spec-draft-n-max 4
# MTP at all-experts-CPU too (draft path fully on CPU side)
run_one "mtp4-ncmoe30" "$UNSLOTH" unsloth-b12649 "$REQ" --ctx-size 131072 --n-cpu-moe 30 --model-draft "$MTP" --spec-type draft-mtp --spec-draft-n-max 4

# 5) fill test at winner: 6.4k context, decode + PP
run_one "fill6k-ncmoe22" "$UNSLOTH" unsloth-b12649 "$FREQ" --ctx-size 131072 --n-cpu-moe 22
run_one "fill6k-ncmoe24" "$UNSLOTH" unsloth-b12649 "$FREQ" --ctx-size 131072 --n-cpu-moe 24

# 6) ubatch sweep for PP at winner (fill prompt)
run_one "fill6k-ub512" "$UNSLOTH" unsloth-b12649 "$FREQ" --ctx-size 131072 --n-cpu-moe 22 --ubatch-size 512

# 7) max context: 262144 at ncmoe 22
run_one "ctx262k-ncmoe22" "$UNSLOTH" unsloth-b12649 "$REQ" --ctx-size 262144 --n-cpu-moe 22

echo "PHASE B COMPLETE"
