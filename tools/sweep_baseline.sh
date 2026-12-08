#!/usr/bin/env bash
# Baseline sweep: the contiguous cache under a fixed memory budget, across slot sizes and
# three workload shapes. Writes results/baseline/summary.csv and (if matplotlib is available)
# the plots next to it.
#
#   cmake --preset release && cmake --build --preset release
#   tools/sweep_baseline.sh            # or: BUDGET_MIB=512 REQUESTS=400 tools/sweep_baseline.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/build/release/bench/kvbench"
OUT="${OUT:-$ROOT/results/baseline}"
BUDGET_MIB="${BUDGET_MIB:-256}"
REQUESTS="${REQUESTS:-200}"
SEED="${SEED:-42}"
PYTHON="${PYTHON:-python3}"

if [[ ! -x "$BIN" ]]; then
  echo "build the release preset first: cmake --preset release && cmake --build --preset release" >&2
  exit 1
fi

mkdir -p "$OUT"
rm -f "$OUT/summary.csv"

# name | prompt distribution | output distribution
WORKLOADS=(
  "short|uniform:8:64|uniform:8:64"
  "mixed|uniform:16:128|uniform:16:256"
  "long-tail|lognormal:64:0.8:256|lognormal:64:1.0:256"
)
# Every slot size must cover the longest request (512 tokens) or requests get rejected.
SLOT_SIZES=(512 1024 2048 4096)

for wl in "${WORKLOADS[@]}"; do
  IFS='|' read -r name prompt output <<<"$wl"
  "$BIN" --workload-out "$OUT/workload-$name.csv" --requests "$REQUESTS" --seed "$SEED" \
         --prompt "$prompt" --output "$output" --generate-only
  for slot in "${SLOT_SIZES[@]}"; do
    echo "== $name, slot=$slot"
    "$BIN" --cache contiguous --budget-mib "$BUDGET_MIB" --max-seq-len "$slot" \
           --workload-in "$OUT/workload-$name.csv" --prompt "$prompt" --output "$output" \
           --label "$name" --out "$OUT/summary.csv" \
           --steps-out "$OUT/steps-$name-$slot.csv" --requests-out "$OUT/requests-$name-$slot.csv"
  done
done

if "$PYTHON" -c "import matplotlib, pandas" 2>/dev/null; then
  P="$PYTHON $ROOT/tools/plot.py $OUT/summary.csv --x max_seq_len --series label --logx"
  $P --y mean_frag --out "$OUT/fragmentation.png" \
     --title "Contiguous cache: reserved memory left unused"
  # Contiguous capacity is budget / slot size whatever the workload, so one series says it all.
  $P --y peak_running --filter label=mixed --out "$OUT/capacity.png" \
     --title "Contiguous: requests resident at once, $BUDGET_MIB MiB (same for every workload)"
  $P --y tokens_per_s --out "$OUT/throughput.png" \
     --title "Contiguous cache: throughput"
  $P --y decode_p50_us --out "$OUT/latency.png" \
     --title "Contiguous cache: per-token decode latency (p50)"
else
  echo "matplotlib/pandas not found; skipping plots (pip install -r tools/requirements.txt)"
fi
