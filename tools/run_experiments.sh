#!/usr/bin/env bash
# Contiguous-vs-paged and scheduler-policy experiments. Writes CSVs under results/experiments/
# and then runs tools/analyze.py to produce tables (summary.md) and plots.
#
#   cmake --preset release && cmake --build --preset release
#   tools/run_experiments.sh                    # PYTHON=/path/to/python if pandas isn't global
#
# Experiments
#   A  cache comparison: contiguous (512-token slots) vs paged (16-token blocks), FCFS continuous,
#      every request arriving at step 0, across memory budgets and workload shapes.
#   B  paged block-size sweep (fragmentation vs per-token cost).
#   C  scheduler comparison on the paged cache with Poisson arrivals and a tight budget:
#      sequential (one request at a time), static batching, continuous FCFS, continuous SJF,
#      repeated over several seeds and arrival rates.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/release/bench/kvbench"
OUT="${OUT:-$ROOT/results/experiments}"
REQUESTS="${REQUESTS:-200}"
PYTHON="${PYTHON:-python3}"

if [[ ! -x "$BIN" ]]; then
  echo "build the release preset first: cmake --preset release && cmake --build --preset release" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT/requests"

# name | prompt distribution | output distribution. Longest possible request: 512 tokens.
WORKLOADS=(
  "short|uniform:8:64|uniform:8:64"
  "mixed|uniform:16:128|uniform:16:256"
  "long-tail|lognormal:64:0.8:256|lognormal:64:1.0:256"
)
MAX_SEQ_LEN=512

run() {  # run <experiment> <label> <requests-csv-name> kvbench-args...
  local exp="$1" label="$2" req="$3"
  shift 3
  "$BIN" "$@" --max-seq-len "$MAX_SEQ_LEN" --label "$label" \
         --out "$OUT/$exp.csv" --requests-out "$OUT/requests/$req.csv" >/dev/null
}

# --- A: contiguous vs paged -------------------------------------------------------------------
for wl in "${WORKLOADS[@]}"; do
  IFS='|' read -r name prompt output <<<"$wl"
  wf="$OUT/workload-$name.csv"
  "$BIN" --requests "$REQUESTS" --seed 42 --prompt "$prompt" --output "$output" \
         --workload-out "$wf" --generate-only
  for budget in 32 64 128 256; do
    for cache in contiguous paged; do
      echo "A  $name budget=$budget $cache"
      run A "$name" "A-$name-$budget-$cache" --workload-in "$wf" --cache "$cache" \
          --block-size 16 --budget-mib "$budget" --prompt "$prompt" --output "$output"
    done
  done
done

# --- B: paged block size ----------------------------------------------------------------------
for bs in 4 8 16 32 64 128 256; do
  echo "B  block=$bs"
  run B mixed "B-$bs" --workload-in "$OUT/workload-mixed.csv" --cache paged --block-size "$bs" \
      --budget-mib 64 --prompt uniform:16:128 --output uniform:16:256
done

# --- C: scheduling policies -------------------------------------------------------------------
# Long-tail lengths make job sizes vary a lot, which is where ordering matters.
C_PROMPT="lognormal:64:0.8:256"
C_OUTPUT="lognormal:64:1.0:256"
C_BUDGET=64
CONFIGS=(
  "sequential|--policy fcfs --mode continuous --max-batch 1"
  "static-fcfs|--policy fcfs --mode static"
  "continuous-fcfs|--policy fcfs --mode continuous"
  "continuous-sjf|--policy sjf --mode continuous"
)
for rate in 0.1 0.2 0.4; do
  for seed in 1 2 3 4 5; do
    for cfg in "${CONFIGS[@]}"; do
      IFS='|' read -r cname flags <<<"$cfg"
      echo "C  rate=$rate seed=$seed $cname"
      # shellcheck disable=SC2086  # $flags is a list of options
      run C "$cname" "C-$rate-$seed-$cname" --cache paged --block-size 16 \
          --budget-mib "$C_BUDGET" --requests "$REQUESTS" --seed "$seed" \
          --prompt "$C_PROMPT" --output "$C_OUTPUT" --arrival-rate "$rate" $flags
    done
  done
done

"$PYTHON" "$ROOT/tools/analyze.py" "$OUT"
