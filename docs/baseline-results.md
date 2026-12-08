# Baseline results: contiguous KV cache

The first measurements of `contiguous_kv_cache`, the baseline the paged cache will be compared
against.

| | |
|---|---|
| Date | Dec 8, 2026 |
| Machine | Apple M1 Max, 32 GB, macOS 26 |
| Build | `release` preset (`-O3 -mcpu=native`) |
| Reproduce | `tools/sweep_baseline.sh`. Raw CSVs and plots go to `results/baseline/` (gitignored) |

## Setup

- **Model shape:** stories15M (6 layers, 6 heads, head_dim 48 → 13.5 KiB of K/V per token),
  driven by the synthetic model.
- **Budget:** 256 MiB of K/V for every run.
- **Workload:** 200 requests, all arriving at step 0 (maximum pressure), seed 42.

| Workload | Prompt length | Output length | Longest request |
|---|---|---|---|
| short | uniform 8–64 | uniform 8–64 | 128 |
| mixed | uniform 16–128 | uniform 16–256 | 384 |
| long-tail | lognormal (median 64, σ 0.8, max 256) | lognormal (median 64, σ 1.0, max 256) | 512 |

The contiguous cache must choose its slot size (`max_seq_len`) in advance, and it has to cover the
longest request it will accept. The sweep runs slot sizes of 512, 1024, 2048 and 4096.

## Results

| Workload | Slot | Slots that fit | Mean fragmentation | Peak fragmentation | Mean pool utilization | Steps to drain | Tokens/s | Decode p50 (µs) |
|---|---|---|---|---|---|---|---|---|
| short | 512 | 37 | 88.0% | 92.9% | 9.8% | 241 | 16,392 | 91 |
| short | 4096 | 4 | 98.6% | 99.5% | 1.4% | 1,946 | 22,848 | 59 |
| mixed | 512 | 37 | 66.2% | 85.8% | 26.7% | 897 | 4,966 | 273 |
| mixed | 1024 | 18 | 83.5% | 93.3% | 14.4% | 1,702 | 5,293 | 251 |
| mixed | 2048 | 9 | 92.0% | 96.2% | 7.6% | 3,220 | 6,200 | 209 |
| mixed | 4096 | 4 | 96.1% | 98.3% | 3.9% | 7,140 | 7,539 | 163 |
| long-tail | 512 | 37 | 64.6% | 81.0% | 26.2% | 610 | 5,441 | 270 |
| long-tail | 4096 | 4 | 96.0% | 98.6% | 4.0% | 4,655 | 7,795 | 161 |

The full table and per-step / per-request CSVs are in `results/baseline/` after running the sweep.

## What this shows

1. **Most reserved memory goes unused.** Even with the tightest slot that still serves every
   request (512), **65–88%** of the memory given to live requests is never written. Only
   **10–27%** of the 256 MiB pool holds data. This is the gap a paged cache can close: its
   waste is limited to the unused part of each sequence's last block.
2. **Capacity is fixed by the worst case, not by the workload.** The contiguous cache fits
   `budget / slot size` requests whatever their actual lengths, e.g. 37 at a 512-token slot and 4 at
   4096. The short workload's requests average about 70 tokens, yet each one holds a 512-token slot.
3. **Fewer concurrent requests means many more batched steps.** Draining the mixed workload takes
   897 steps with 37 slots and 7,140 with 4. Each step of a real batched engine costs about the
   same regardless of batch size, so steps to drain is the throughput measure to compare against
   paged (see `docs/open-questions.md` §11).
4. **Tokens/s from the synthetic model doesn't measure batching benefit.** It rises as
   concurrency falls, because the synthetic model has no shared weights and fewer live sequences
   fit better in CPU caches. Treat tokens/s and decode latency as the cost of attention plus cache
   bookkeeping. They are the right numbers for "what does block-table indirection cost?" and the
   wrong ones for "does paging let us serve more?".
5. **RSS understates contiguous reservations on macOS** (peak RSS 9–163 MiB vs ~250 MiB pool):
   macOS only counts pages that have been written. Memory claims use the cache's own `stats()`.

## Plots

`tools/sweep_baseline.sh` writes these to `results/baseline/`:

- `fragmentation.png`: mean internal fragmentation vs slot size, one line per workload
- `capacity.png`: concurrent requests vs slot size
- `throughput.png`, `latency.png`: tokens/s and decode p50 vs slot size (read with caveat 4)

## Next, once `paged_kv_cache` exists

- Run the same workloads with `--cache paged --block-size {8,16,32,64,128}` at the same 256 MiB
  budget.
- Expected: much lower fragmentation and many more requests resident at once, at some cost in
  decode latency from indirection.
- Add a test that runs one workload through both caches and asserts the per-request checksums are
  equal with `==`.
