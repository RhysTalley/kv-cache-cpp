# Open questions and interim decisions

Interface and infrastructure questions that came up while building the contiguous baseline
(Dec 2026). Each one lists **what the code does now**, so nobody is blocked. Anything marked
**Decision needed** has no default and has to be settled as a team. Anything marked **Interim** is
implemented, but the team can change it.

Where to find these decisions in the code:

- The `kv_cache` contract is in `include/kvcache/kv_cache.hpp`.
- The shared types are in `include/kvcache/types.hpp`.
- The contract is enforced by `tests/kv_cache_conformance.cpp`, which every cache must pass.

---

## 1. Who owns the engine loop and static batching? (Decision needed)

Proposal-2 defines `scheduler::plan_step()` / `commit_step()` and the model forward pass, but not
who writes the loop that connects them:

```
plan = sched.plan_step()
results = model.forward(plan)
sched.commit_step(results)
```

It also doesn't say who implements `mode = static`, which is the baseline for "does continuous
batching beat static batching?".

- **Now:** `bench/driver.hpp` has a minimal FCFS loop, so the cache can be benchmarked before
  the scheduler exists. It is a placeholder, not the scheduler.
- **Proposal:** whoever owns the scheduler also owns static mode. The driver's run loop then becomes
  `plan_step` / forward / `commit_step` against the real scheduler.

## 2. What does `size(seq)` mean when `append` works one layer at a time? (Interim)

`append(seq, layer, k, v)` stores one token for one layer. It isn't obvious when the sequence's
length goes up.

- **Decision:** layers fill in order. Per-layer lengths always satisfy
  `len[0] >= len[1] >= ... >= len[L-1]`, and `append` returns `cache_error::layer_order` if a call
  would break that. `size(seq) == len[L-1]`, the number of tokens stored in every layer.
- **Why:** this supports both token-by-token decoding (all layers for token t, then t+1) and
  layer-by-layer prefill (every prompt token for layer 0, then layer 1). `keys(seq, l)` returns
  `len[l]` rows, so attention at layer l sees exactly what has been written for that layer.
- **Paged-cache note:** a new block is needed when **layer 0** crosses a block boundary, because
  layer 0 is always the furthest ahead.
- `can_append(seq, n)` and `blocks_for_append(seq, n)` are defined relative to `size(seq)`. They
  answer: could the sequence hold `size(seq) + n` tokens in every layer, and how many extra blocks
  would that take?

## 3. What is one element of `keys(seq, layer)`, and what is the memory layout? (Interim)

- **Decision:**
  - Row t is a `std::span<const Elem>` of `kv_dim() = num_kv_heads * head_dim` elements, laid out
    `[kv_head][head_dim]`. K and V are stored separately.
  - The return type is any random-access, sized range whose elements convert to
    `std::span<const Elem>`. The concept `kv_row_range` checks this.
  - The contiguous cache returns `views::iota | views::transform` over its storage. The paged cache
    can do the same, translating `t → (block_table[t / B], t % B)` inside the lambda.
- **Contiguous layout:** `pool[slot][layer][K|V][token][kv_dim]`.
- **Suggested paged layout:** `pool[block][layer][K|V][token_in_block][kv_dim]`. Then
  `key_block(b, layer)` points to `B * kv_dim` contiguous elements, which suits
  `attend_paged_raw`.

## 4. How do "blocks" and the memory budget work for the contiguous cache? (Interim)

`cache_config` is given in `num_blocks`, but the contiguous cache has no blocks.

- **Decision:**
  - For the contiguous cache, one "block" is one sequence slot of `max_seq_len` tokens.
    `num_blocks` is the number of slots, and `max_seq_len` is a second constructor argument.
  - `blocks_needed_for_new(n)` returns 1 if `n <= max_seq_len`. Otherwise it returns `total_blocks() + 1`,
    so the standard `blocks_needed_for_new(n) <= free_blocks()` admission check rejects the request
    without a special case.
  - `blocks_for_append` is 0 while the slot has room, and `total_blocks() + 1` once it doesn't.
- **Equal budgets:** comparisons should hold the **byte** budget equal.
  `contiguous_kv_cache::slots_for_budget(cfg, max_seq_len, bytes)` converts bytes to slots, and
  `cache_config::bytes_per_token(sizeof(Elem))` gives what a paged cache needs to compute
  `num_blocks = bytes / (bytes_per_token * B)`. `kvbench --budget-mib` does this conversion.

## 5. Errors, handles and small API additions (Interim)

- **Errors:** every fallible operation returns `std::expected<T, cache_error>`. `cache_error` adds
  `sequence_full` (contiguous slot is full) and `layer_order` (see 2) to the spec's list.
- **`release` returns `std::expected<void, cache_error>`,** not nothing as in the spec, so a
  double release or a stale handle is reported rather than silently ignored.
- **`seq_id` is `{index, generation}`.** The generation goes up every time an index is reused, so a
  handle kept after `release` can't silently alias a new sequence. Lookup stays O(1).
- **`contains(seq)` was added to the concept.** The scheduler and tests need a cheap validity check.
- **`keys`, `values` and `size` don't return `expected`.** Passing an invalid `seq_id` to them is a
  precondition violation: debug builds assert, release builds return an empty range or 0. Wrapping
  them in `expected` would add clutter to every attention call.
- **Question for the team:** is `request_id` (scheduler) a separate type from `seq_id` (cache)?
  For now yes, because a preempted request may come back with a different `seq_id`.

## 6. Which element types do we support? (Interim)

- **Decision:** `Elem` is a template parameter, but only `float` is tested. `attend()` always
  accumulates in `float`, converting `Elem` with `static_cast`. The synthetic model generates only
  `float` K/V.
- **Open:** is fp16/bf16 in scope? The standard has `std::float16_t`, but its support in
  Apple clang/libc++ needs checking before we commit to it.

## 7. What exactly do `memory_stats` count? (Interim, please review)

Definitions (all in bytes, see `types.hpp`):

| Field | Meaning |
|---|---|
| `total_bytes` | the whole K/V pool reserved at construction |
| `allocated_bytes` | the part of the pool assigned to live sequences (contiguous: live slots × slot size; paged: blocks held × block size) |
| `used_bytes` | the bytes actually written by `append`, summed over every layer, K and V |
| `metadata_bytes` | bookkeeping outside the pool (block tables, free lists, lengths) |
| `internal_fragmentation()` | `1 - used / allocated` |
| `utilization()` | `used / total` |

- **Metadata is reported separately,** not counted as fragmentation. The paged cache has more
  metadata (block tables), and that should be a visible cost, not mixed in with fragmentation.
- **Decision needed (stretch, copy-on-write):** when two sequences share a prefix block, is it
  counted once in `allocated_bytes`? Proposal: once in `allocated_bytes` and once per sequence in
  `used_bytes`, so sharing can show up as `used > allocated`. A simpler option is to add a separate
  `shared_bytes` field.

## 8. Benchmarking on macOS instead of `perf` (Interim)

Proposal B names Linux `perf`, but everyone is on macOS, so the benchmarks use macOS-native tools.

- **Timing:** `std::chrono::steady_clock` around each forward call. `kvbench` reports throughput,
  per-token decode latency (p50/p90/p99) and prefill time.
- **Memory:** the cache's own `stats()` is the primary source. Peak RSS comes from `getrusage`.
- **Profiling (the `perf` equivalent):** Instruments' Time Profiler from the command line:
  ```
  xcrun xctrace record --template 'Time Profiler' --output results/kvbench.trace \
        --launch -- build/release/bench/kvbench --budget-mib 256
  open results/kvbench.trace
  ```
  This is enough to split time between attention and cache bookkeeping, as long as the kernel and
  the bookkeeping live in separate, non-inlined functions.
- **Caveat about RSS on macOS:** pages are committed lazily. A contiguous slot that is reserved but
  never written doesn't count toward RSS, which is why peak RSS (9–163 MiB) is far below the
  ~250 MiB pool. On a GPU the reservation is physical. So **memory claims should use `stats()`,
  not RSS.** If we want RSS to reflect reservations too, the pool can be pre-faulted (touch every
  page at construction).

## 9. Which test framework? (Interim)

- **Decision:** Catch2 v3, fetched by CMake at configure time, so nothing needs installing.
- **Why:** `TEMPLATE_LIST_TEST_CASE` runs one conformance suite over every cache type, and
  `GENERATE` sweeps block sizes and lengths without boilerplate. GoogleTest would also work; this
  isn't a strong preference.
- **Adding the paged cache to the suite:** add a `cache_factory` specialization and append the
  type to `all_cache_types` in `tests/cache_factories.hpp`.

## 10. Real model or synthetic model? (Decision needed)

In Proposal-1, a real transformer is a **stretch goal**, so the default harness is the synthetic
model in `bench/synthetic_model.hpp`.

- **What the synthetic model does:** it derives K/V deterministically from (request, position,
  layer) and runs real attention over the cache at every layer.
- **Built-in correctness check:** each request's checksum must be **bit-identical** however it was
  batched and whichever cache stored it. This stands in for the "same exact output" test until a
  real model exists, and it already passes across different batch sizes and budgets
  (`tests/workload_test.cpp`).
- **If we do the real-model stretch goal,** the options from llama2.c are:
  - `stories15M`: 6 layers, 6 heads, dim 288, **seq_len 256**. At 256 tokens, block sizes of 64 or
    128 give only 2–4 blocks per sequence, so the block-size sweep isn't very informative.
  - `stories42M` / `stories110M`: seq_len 1024. These have a better range for the sweep but are
    slower on CPU.
- **Suggestion:** sweep block sizes with the synthetic model (any length), and use stories15M only
  for the end-to-end golden-output demo.

## 11. Throughput is misleading with the synthetic model (Decision needed)

The synthetic model has **no weights**, so running requests together saves no compute. In the
baseline sweep, throughput even goes *up* as concurrency goes down, because fewer live sequences
fit better in the CPU cache (see `docs/baseline-results.md`). A real GPU engine is the opposite:
one step costs about the same whatever the batch size, because it is dominated by loading weights.

Options:

1. **Use "steps to drain the workload" as the throughput measure.** It counts batched decode
   steps, which is what a real batched engine pays for. `kvbench` already reports `steps`.
2. Add a fake weight matmul whose cost is shared across the batch in each step.
3. Report tokens/s only as "attention + cache bookkeeping cost". It is still the right way to
   compare per-token indirection cost between paged and contiguous.

Suggestion: 1 for "does paging/batching help", and 3 for "what does indirection cost".

## 12. Driver simplifications to be aware of (Interim)

- **Oracle admission:** the driver reserves `prompt_len + output_len` tokens at admission, which
  means it knows the output length in advance. That makes it fair for capacity comparisons and
  removes the need for preemption, but a real scheduler doesn't know the output length. Preemption
  is the scheduler's job.
- **A request occupies `prompt_len + output_len` cache positions** (every generated token is fed
  back in). Off by one compared with a real engine, but consistent across caches.
- **Prefill is token-by-token.** Layer-by-layer prefill is supported by the cache (see 2) but not
  used by the driver yet.
- **Arrivals are Poisson** with `--arrival-rate` per step. The default of 0 means everything
  arrives at step 0, which measures capacity under maximum pressure.

## 13. Thread safety (Decision needed)

Proposal-1's "going forward" section says "make page table access concurrency-safe". For now
**no cache is thread-safe**, and the concept says nothing about concurrency. Decide before the
multithreaded stretch goal:

- the granularity (one sequence per thread, or several threads appending to one cache?), and
- whether `stats()` must be safe to call while appends are running.

The `tsan` preset is ready for when this happens.

## 14. Proposal-1 still mentions a "no KV-cache" baseline (FYI)

The testing section of Proposal-1 says "run a workload without any KV-cache…". We agreed the
comparison is **contiguous vs paged**, so the no-cache baseline isn't planned. The final report
should mention the change so graders don't look for it.

## 15. Bit-for-bit `attend_paged_raw` (FYI for Part A)

Proposal-2 says `attend_paged_raw` must match `attend` **bit for bit**. Floating-point addition
isn't associative, so the paged kernel must do the exact operations listed at the top of
`include/kvcache/attention.hpp`, in the same order:

- per head, the dot products over t accumulate left to right;
- softmax uses max, then exp, then a left-to-right sum, then a divide;
- V is accumulated over t in order.

Iterating block by block is fine as long as t still goes 0, 1, 2, …. Vectorizing (SIMD) across t
would break bit equality. If we want SIMD, change the requirement to "within tolerance".
