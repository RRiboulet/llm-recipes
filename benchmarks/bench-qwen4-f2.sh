#!/bin/bash
# Qwen4-35B-A3B phase F2 — fill-focused d1 vs d2, more samples. Decode at a filled 6.4k
# context, fully warm: each load ingests the fill once (discarded warm-up), then the
# identical re-send hits the slot prefix cache and decodes at the filled context.
# PP at fill was already characterized in phase E; this isolates decode-at-fill.
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
MTPD[1]="--spec-type draft-mtp --spec-draft-n-max 1"
MTPD[2]="--spec-type draft-mtp --spec-draft-n-max 2"

echo "config,round,run,decode_tps,prompt_tps,prompt_n" > $BASE/qwen4-phaseF2-results.csv

gen_fill_json() {
  python -c "
import json
fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. ' * 400
print(json.dumps({'prompt': fill + ' Continue the technical discussion:', 'n_predict': 128, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'stream': False}))
"
}

do_fill_completion() {
  gen_fill_json | curl -s -m 900 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d @- | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('%s,%s,%s' % (t.get('predicted_per_second',0), t.get('prompt_per_second',0), t.get('prompt_n',0)))" 2>/dev/null
}

run_one() {
  DEPTH="$1"; ROUND="$2"
  NAME="F2-mtpd${DEPTH}-r${ROUND}"
  "$LLAMA" --model "$MDL" --host 127.0.0.1 --port $PORT --alias qwen4-bench \
    --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --n-cpu-moe 36 \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --threads 8 --threads-batch 8 --ubatch-size 256 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --jinja ${MTPD[$DEPTH]} > "$LOGDIR/qwen4-$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 240); do
    if ! kill -0 $PID 2>/dev/null; then break; fi
    if curl -s -m 2 http://127.0.0.1:$PORT/health 2>/dev/null | grep -q '"status":"ok"'; then READY=1; break; fi
    sleep 1
  done
  if [ $READY -ne 1 ]; then
    echo "mtpd${DEPTH},${ROUND},load,FAILED,," >> $BASE/qwen4-phaseF2-results.csv
    echo "DONE $NAME -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 3
    return
  fi
  WARM=$(do_fill_completion)          # discarded: ingests the 6.4k fill
  for RUN in 1 2; do
    RES=$(do_fill_completion)         # prefix-cache hit -> decode at filled context
    if [ -z "$RES" ]; then RES="ERR,,"; fi
    echo "mtpd${DEPTH},${ROUND},${RUN},${RES}" >> $BASE/qwen4-phaseF2-results.csv
  done
  echo "DONE $NAME (warmup $WARM)"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 3
}

for ROUND in 1 2 3; do
  run_one 1 $ROUND
  run_one 2 $ROUND
done
echo "PHASE_F2_COMPLETE"
