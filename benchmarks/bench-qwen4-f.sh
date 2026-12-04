#!/bin/bash
# Qwen4-35B-A3B phase F — MTP depth d1 vs d2 AT 6.4k FILL (the phase D head-to-head was
# empty-context only; phase A's d2 fill run suggested d2 wins at fill). Interleaved 3 rounds,
# every load gets a warm-up fill (discarded), then a measured fill + 2 measured empty gens.
set -u
LLAMA=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/qwen/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
PORT=8090
BASE=${BASE:-/c/Users/Ronan/LLM/llm-recipes/benchmarks}
LOGDIR=$BASE/logs
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": false}'
MTPD[1]="--spec-type draft-mtp --spec-draft-n-max 1"
MTPD[2]="--spec-type draft-mtp --spec-draft-n-max 2"

echo "config,round,scenario,decode_tps,prompt_tps,prompt_n" > $BASE/qwen4-phaseF-results.csv

gen_fill_json() {
  python -c "
import json
fill = 'The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. ' * 400
print(json.dumps({'prompt': fill + ' Continue the technical discussion:', 'n_predict': 128, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'stream': False}))
"
}

do_completion() {
  curl -s -m 900 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$1" | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('%s,%s,%s' % (t.get('predicted_per_second',0), t.get('prompt_per_second',0), t.get('prompt_n',0)))" 2>/dev/null
}

# The 6.4k-token fill JSON (~40 KB) exceeds the Windows command-line length limit when
# passed as a curl -d argument - pipe it via stdin instead (as phase A's fill test did).
do_fill_completion() {
  gen_fill_json | curl -s -m 900 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d @- | \
    python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print('%s,%s,%s' % (t.get('predicted_per_second',0), t.get('prompt_per_second',0), t.get('prompt_n',0)))" 2>/dev/null
}

run_one() {
  DEPTH="$1"; ROUND="$2"
  NAME="F-mtpd${DEPTH}-r${ROUND}"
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
    echo "mtpd${DEPTH},${ROUND},FAILED,," >> $BASE/qwen4-phaseF-results.csv
    echo "DONE $NAME -> FAILED"
    kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 2
    return
  fi
  FILL=$(gen_fill_json)
  WARM=$(do_fill_completion)          # discarded warm-up fill
  FILLRES=$(do_fill_completion)       # measured fill
  if [ -z "$FILLRES" ]; then FILLRES="ERR,,"; fi
  echo "mtpd${DEPTH},${ROUND},fill6k,${FILLRES}" >> $BASE/qwen4-phaseF-results.csv
  E1=$(do_completion "$PROMPT")
  echo "mtpd${DEPTH},${ROUND},empty,${E1}" >> $BASE/qwen4-phaseF-results.csv
  E2=$(do_completion "$PROMPT")
  echo "mtpd${DEPTH},${ROUND},empty,${E2}" >> $BASE/qwen4-phaseF-results.csv
  echo "DONE $NAME -> warmup fill ${WARM}; fill ${FILLRES}; empty ${E1} ${E2}"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

for ROUND in 1 2 3; do
  run_one 1 $ROUND
  run_one 2 $ROUND
done
echo "PHASE_F_COMPLETE"
