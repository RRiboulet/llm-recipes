#!/bin/bash
# Inkling-2-Mini round 3 — final config comparison at target ctx 131072, parallel 1, threads 8
set -u

SRV=/c/Users/Ronan/LLM/llama.cpp-unsloth/llama-server.exe
MDL=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf
MMP=/c/Users/Ronan/LLM/models/inkling/inkling2-mini/mmproj-F16.gguf
PORT=8090
BASE=/c/Users/Ronan/LLM/llm-recipes/benchmarks
LOGF=$BASE/sweep3-results.csv
LOGDIR=$BASE/logs
mkdir -p "$LOGDIR"

# short prompt (empty-context decode)
PROMPT='{"prompt": "Write a detailed technical essay about the history and future of computer graphics hardware:", "n_predict": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "stream": false}'
# long-fill prompt: ~8000 tokens of prose, then a continuation request (realistic mid-session decode)
python - <<'EOF'
import json
fill = ("The quick development of modern rendering pipelines relies on careful scheduling of compute workloads. " * 400)
req = {"prompt": fill + "\n\nContinue the technical discussion:", "n_predict": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "stream": False}
open("/c/Users/Ronan/LLM/llm-recipes/benchmarks/prompt-8k-fill.json", "w").write(json.dumps(req))
EOF

echo "config,tps_run1,tps_run2,tps_run3" > "$LOGF"

run_one() {
  NAME="$1"; PROMPTFILE="$2"; shift 2
  "$SRV" --model "$MDL" --mmproj "$MMP" --host 127.0.0.1 --port $PORT --jinja \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 "$@" > "$LOGDIR/$NAME.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 240); do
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
    if [ "$PROMPTFILE" = "inline" ]; then
      T=$(curl -s -m 300 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "$PROMPT" | \
          python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print(f\"{t.get('predicted_per_second',0):.2f}\")" 2>/dev/null)
    else
      T=$(curl -s -m 600 http://127.0.0.1:$PORT/completion -H "Content-Type: application/json" -d "@$PROMPTFILE" | \
          python -c "import json,sys; r=json.load(sys.stdin); t=r.get('timings',{}); print(f\"decode={t.get('predicted_per_second',0):.2f} prompt_n={t.get('prompt_n',0)} prompt_tps={t.get('prompt_per_second',0):.1f}\")" 2>/dev/null)
    fi
    if [ -z "$T" ]; then T="ERR"; fi
    if [ $i -eq 1 ]; then T1=$T; elif [ $i -eq 2 ]; then T2=$T; else T3=$T; fi
  done
  echo "$NAME | $T1 | $T2 | $T3" >> "$LOGF"
  echo "DONE $NAME -> $T1 | $T2 | $T3"
  kill $PID 2>/dev/null; wait $PID 2>/dev/null
  sleep 2
}

# --- split comparison at 131k, parallel 1 ---
run_one r3-moe24-131k inline -c 131072 --parallel 1 -ngl 99 -ncmoe 24 -t 8 -tb 8
run_one r3-moe20-131k inline -c 131072 --parallel 1 -ngl 99 -ncmoe 20 -t 8 -tb 8
run_one r3-moe16-131k inline -c 131072 --parallel 1 -ngl 99 -ncmoe 16 -t 8 -tb 8

# --- ubatch 256 (user preference) at the winning split ---
run_one r3-moe18-131k-ub256 inline -c 131072 --parallel 1 -ngl 99 -ncmoe 18 -t 8 -tb 8 --ubatch-size 256

# --- realistic session: ~8k tokens of context filled, then decode ---
run_one r3-moe18-131k-8kfill /c/Users/Ronan/LLM/llm-recipes/benchmarks/prompt-8k-fill.json -c 131072 --parallel 1 -ngl 99 -ncmoe 18 -t 8 -tb 8
run_one r3-moe24-131k-8kfill /c/Users/Ronan/LLM/llm-recipes/benchmarks/prompt-8k-fill.json -c 131072 --parallel 1 -ngl 99 -ncmoe 24 -t 8 -tb 8

echo "SWEEP3_COMPLETE"
