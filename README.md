# kv-cache-cpp

This is a C++23 library for the memory-management core of an LLM serving engine, in the style of
vLLM. It has two parts:

- a **paged KV cache**: fixed-size blocks mapped through a per-sequence block table;
- a **scheduler** with pluggable policies.

Both are measured against a naive **contiguous** cache, which reserves `max_seq_len` tokens per
sequence.

COMS 4995W Design Using C++ final project: Tiancheng Ge, Rhys Talley, Danielle Gillai. The
proposals are in `proposal-docs/`.

## Status

| Component | Owner | State |
|---|---|---|
| Shared types, `kv_cache` concept | Tiancheng / Rhys | first draft, see `docs/open-questions.md` |
| `contiguous_kv_cache` (baseline) | Rhys | done, tested |
| `attend()` reference kernel | Rhys | done, tested |
| Benchmark harness (`kvbench`), workloads, plots | Rhys | done |
| `paged_kv_cache`, `attend_paged_raw` | Danielle | not started |
| `scheduler`, policies | TBD | not started |

## Layout

```
include/kvcache/
  types.hpp                 seq_id, cache_config, cache_error, memory_stats
  kv_cache.hpp              the kv_cache concept (the contract every cache satisfies)
  contiguous_kv_cache.hpp   baseline cache
  attention.hpp             reference attention kernel
bench/
  workload.hpp              seeded synthetic workloads (length distributions, arrivals)
  synthetic_model.hpp       weight-free fake transformer that drives a cache realistically
  driver.hpp                minimal FCFS run loop + metrics (stand-in until the scheduler exists)
  kvbench.cpp               CLI: run a workload, write summary/per-step/per-request CSVs
tests/                      Catch2 tests; kv_cache_conformance.cpp runs against every cache
tools/                      sweep_baseline.sh, plot.py
docs/                       open-questions.md, baseline-results.md
```

## Build and test

You need CMake ≥ 3.25 and a C++23 compiler. The current Apple clang from Xcode / Command Line
Tools works. Catch2 is downloaded automatically.

```sh
cmake --preset debug && cmake --build --preset debug && ctest --preset debug
cmake --preset asan  && cmake --build --preset asan  && ctest --preset asan    # ASan + UBSan
cmake --preset release && cmake --build --preset release                        # for benchmarks
```

## Benchmarks

```sh
./build/release/bench/kvbench --help
./build/release/bench/kvbench --cache contiguous --budget-mib 256 --max-seq-len 512 \
    --requests 200 --prompt uniform:16:128 --output uniform:16:256 \
    --label mixed --out results/summary.csv --requests-out results/requests.csv

# Full baseline sweep + plots (plots need: python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt)
PYTHON=.venv/bin/python tools/sweep_baseline.sh
```

See `docs/baseline-results.md` for the first numbers and what they mean. To profile, use
Instruments rather than `perf`; the command is in `docs/open-questions.md` §8.

## Adding the paged cache (checklist for Part A)

1. Implement `paged_kv_cache<Elem, BlockSize>` in `include/kvcache/paged_kv_cache.hpp`, and add
   `static_assert(kv_cache<paged_kv_cache<float, 16>>)`.
2. In `tests/cache_factories.hpp`, add a `cache_factory` specialization (a commented template is
   already there) and append the type to `all_cache_types`. The whole conformance suite then runs
   against it.
3. Implement `attend_paged_raw` with the exact operation order documented in `attention.hpp`, and
   test that it matches `attend` with `==`.
4. Wire `--cache paged --block-size B` into `bench/kvbench.cpp` (there is a TODO at the spot).
5. Add a test that runs one workload through both caches and compares per-request checksums
   with `==`.

The contract is documented at the top of `kv_cache.hpp`. Unresolved interface questions are in
`docs/open-questions.md`.
