#!/usr/bin/env bash
# Step 4: load test at 1, 10, 50 and 100 concurrent users, 30 s each (after all users have started).
# A fresh server (1 uvicorn worker, 1 torch thread) is started for every level.
# Usage, from the repo root:  bash lab10/loadtest/run_loadtest.sh [structured_50|project_baseline]
set -euo pipefail
cd "$(dirname "$0")/.."                       # lab10/
MODEL="${1:-structured_50}"
DURATION="${DURATION:-30s}"
mkdir -p results logs/loadtest
export MODEL_NAME="$MODEL" OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore

for USERS in 1 10 50 100; do
  export REQUEST_LOG="logs/loadtest/${MODEL}_u${USERS}.jsonl"
  rm -f "$REQUEST_LOG"
  uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --log-level warning &
  PID=$!
  until curl -s http://127.0.0.1:8000/health > /dev/null; do sleep 0.5; done
  echo "== $MODEL, $USERS users"
  LOCUST_TARGET=http://127.0.0.1:8000 LOCUST_TIMES="results/locust_${MODEL}_u${USERS}_times.npy" locust -f loadtest/locustfile.py --headless \
      -u "$USERS" -r "$USERS" -t "$DURATION" --reset-stats --host http://127.0.0.1:8000 \
      --csv "results/locust_${MODEL}_u${USERS}" --only-summary --loglevel ERROR 2>&1 \
      | grep -E "Aggregated|POST" | tail -2 || true
  kill "$PID"; wait "$PID" 2>/dev/null || true
done
python3 loadtest/summary.py "$MODEL"
