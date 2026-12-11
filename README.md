# kv-cache-cpp

This is a C++23 library for the memory-management core of an LLM serving engine, in the style of
vLLM. It has two parts:

- a **paged KV cache**: fixed-size blocks mapped through a per-sequence block table;
- a **batching scheduler** with pluggable policies (FCFS, shortest-job-first).

Both are measured against a naive **contiguous** cache, which reserves `max_seq_len` tokens per
sequence up front.

COMS W4995 C++ Deep Dive final project: Tiancheng Ge, Rhys Talley, Danielle Gillai.

## Components

| Component | Owner |
|---|---|
| `contiguous_kv_cache` (baseline), `attend()` reference kernel | Rhys |
| `paged_kv_cache` | Danielle |
| `scheduler`, scheduling policies | Tiancheng |
| Benchmark harness (`kvbench`), workloads, experiments | everyone |
| Shared types, `kv_cache` concept | everyone |

## Layout

```
include/kvcache/
  types.hpp                 seq_id, cache_config, cache_error, memory_stats
  kv_cache.hpp              the kv_cache concept (the contract every cache satisfies)
  contiguous_kv_cache.hpp   baseline: one max_seq_len slot per sequence
  paged_kv_cache.hpp        fixed-size blocks + per-sequence block table
  detail.hpp                shared helpers (strided row views, K/V kind)
  attention.hpp             reference attention kernel, works over any kv_cache
  scheduler.hpp             plan_step / commit_step engine loop, admission and preemption
  scheduler_types.hpp       request, step plan, scheduler config
  scheduling_policy.hpp     scheduling_policy concept, FCFS and SJF
bench/
  workload.hpp              seeded synthetic workloads (length distributions, Poisson arrivals)
  synthetic_model.hpp       weight-free fake transformer that drives a cache realistically
  driver.hpp                runs a workload through the scheduler and records metrics
  kvbench.cpp               CLI: run one configuration, write summary/per-step/per-request CSVs
tests/                      Catch2 tests; kv_cache_conformance.cpp runs against every cache
tools/
  run_experiments.sh        runs every experiment below
  analyze.py                turns the CSVs into summary.md and plots
  requirements.txt          Python dependencies for analyze.py
```

## Build and test

You need CMake ≥ 3.25 and a C++23 compiler. The current Apple clang from Xcode / Command Line
Tools works. Catch2 is downloaded automatically.

```sh
cmake --preset debug   && cmake --build --preset debug   && ctest --preset debug
cmake --preset asan    && cmake --build --preset asan    && ctest --preset asan   # ASan + UBSan
cmake --preset release && cmake --build --preset release                          # for benchmarks
```

Each preset builds into its own `build/<preset>/` directory.

## Benchmarks

`kvbench` runs one configuration. Run `--help` for every option.

```sh
./build/release/bench/kvbench --cache paged --block-size 16 --budget-mib 64 \
    --requests 200 --prompt uniform:16:128 --output uniform:16:256 \
    --policy sjf --arrival-rate 0.4 --out results/summary.csv
```

To reproduce all results, run the full experiment set. It takes a few minutes and needs pandas and
matplotlib for the tables and plots:

```sh
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
PYTHON=.venv/bin/python tools/run_experiments.sh
```

The output goes to `results/experiments/`: raw CSVs, `summary.md` and PNG plots. `results/` is
gitignored and is created when you run the script.

| Experiment | What it compares |
|---|---|
| A | contiguous (512-token slots) vs paged (16-token blocks), across memory budgets and workload shapes |
| B | paged block sizes 4–256 (fragmentation vs per-token cost) |
| C | sequential vs static batching vs continuous FCFS vs continuous SJF, under Poisson arrivals, 5 seeds |

### How to read the numbers

The synthetic model has no weights. On a real GPU, decode is memory-bound and each step's cost
is dominated by reading the weights once for the whole batch. Here, a step costs only as much
as the K/V work in it. So:

- **steps** (engine iterations) are the fair proxy for time. Use them for throughput and latency.
- **wall-clock time** understates the value of batching. Don't use it to compare designs.

Correctness is checked by checksum: every request's output must be bit-identical whichever cache
stores it and however requests are batched.

### Headline results

Mixed workload, contiguous → paged:

| Budget | Concurrent requests | Steps to finish | Fragmentation |
|---|---|---|---|
| 32 MiB | 4 → 31 | 7,091 → 2,095 | 68.6% → 4.4% |
| 64 MiB | 9 → 58 | 3,198 → 1,056 | |
| 128 MiB | 18 → 116 | 1,691 → 620 | |
| 256 MiB | 37 → 200 | 890 → 395 | |

The paged cache admits optimistically, so at tight budgets it pays in recomputation after
preemption. At 32 MiB it does 37,928 prefill tokens vs 14,800.

Scheduler, at an arrival rate of 0.4 requests per step: continuous batching cuts mean latency
from 408 steps (static) to 119 (FCFS) and 102 (SJF). SJF cuts median latency by 30% and
short-job latency by 43%, at the cost of a 20% worse p99.
