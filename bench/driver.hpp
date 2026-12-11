#pragma once
// Benchmark driver: replays a workload through any kv_cache using the synthetic model.
//
// This is deliberately a *minimal* stand-in for the real scheduler (Part B), so the cache can be
// measured before the scheduler exists:
//   * FCFS admission, head-of-line blocking, optional max_batch.
//   * A request is admitted only if the cache can hold its full length (prompt + output) on top
//     of what every running request may still grow to. This is an oracle reservation (it knows
//     output_len in advance), so the driver never needs preemption. It is equally fair to every
//     cache: the contiguous cache always needs 1 block; a paged cache needs ceil(len / B) blocks.
//   * Each engine step: newly admitted requests run their whole prompt (prefill), every other
//     running request decodes one token, finished requests are released.
// When the real scheduler lands, the run loop becomes plan_step() / forward / commit_step().

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bench/synthetic_model.hpp"
#include "bench/workload.hpp"
#include "kvcache/kv_cache.hpp"
#include "kvcache/scheduler.hpp"

namespace kvbench {

struct driver_config {
    std::size_t max_batch = 0;  ///< 0 = limited only by memory
    bool record_steps = true;
};

struct step_record {
    std::size_t step = 0;
    std::size_t running = 0;
    std::size_t waiting = 0;
    std::size_t finished = 0;
    std::size_t prefill_tokens = 0;
    std::size_t decode_tokens = 0;
    double step_ms = 0;
    kvcache::memory_stats mem;
};

struct request_record {
    std::size_t id = 0;
    std::size_t prompt_len = 0;
    std::size_t output_len = 0;
    std::size_t arrival_step = 0;
    std::size_t admit_step = 0;
    std::size_t finish_step = 0;
    bool rejected = false;
    std::size_t preemption_count = 0;
    double prefill_ms = 0;
    double checksum = 0;  ///< sum of per-token model checksums (bit-identical across caches)
};

struct run_result {
    std::size_t steps = 0;
    std::size_t prefill_tokens = 0;
    std::size_t decode_tokens = 0;
    std::size_t rejected = 0;
    std::size_t preemptions = 0;
    std::size_t peak_running = 0;
    double compute_s = 0;  ///< time inside model forwards and cache calls (excludes stats sampling)
    double peak_fragmentation = 0;
    double mean_fragmentation = 0;  ///< averaged over steps with live sequences
    double mean_utilization = 0;    ///< averaged over steps with live sequences
    std::size_t peak_allocated_bytes = 0;
    std::size_t peak_used_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t metadata_bytes = 0;
    std::vector<double> decode_token_us;  ///< latency of every decode forward
    std::vector<step_record> steps_log;
    std::vector<request_record> requests;
};

template <kvcache::kv_cache Cache>
run_result run_workload(Cache& cache, synthetic_model& model,
                        const std::vector<request_spec>& workload, const driver_config& cfg) {
    using clock = std::chrono::steady_clock;

    struct running_req {
        std::size_t idx;  // into workload / result.requests
        kvcache::seq_id seq;
        std::size_t pos = 0;  // tokens processed so far
        std::size_t reserved_blocks = 0;
        bool prefilled = false;
    };

    run_result res;
    res.requests.resize(workload.size());
    for (std::size_t i = 0; i < workload.size(); ++i) {
        auto& r = res.requests[i];
        r.id = workload[i].id;
        r.prompt_len = workload[i].prompt_len;
        r.output_len = workload[i].output_len;
        r.arrival_step = workload[i].arrival_step;
    }

    std::vector<std::size_t> order(workload.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::ranges::stable_sort(order, {}, [&](std::size_t i) { return workload[i].arrival_step; });

    std::deque<std::size_t> waiting;
    std::vector<running_req> running;
    std::size_t next_arrival = 0;
    std::size_t done = 0;
    std::size_t step = 0;
    std::size_t reserved = 0;  // blocks promised to running requests
    std::size_t frag_samples = 0;
    double frag_sum = 0, util_sum = 0;

    auto fail = [](kvcache::cache_error e) {
        throw std::runtime_error("cache error during benchmark: " +
                                 std::string(kvcache::to_string(e)));
    };

    while (done < workload.size()) {
        // Arrivals.
        while (next_arrival < order.size() && workload[order[next_arrival]].arrival_step <= step) {
            waiting.push_back(order[next_arrival++]);
        }
        // Nothing to do until the next arrival: jump ahead.
        if (waiting.empty() && running.empty()) {
            step = workload[order[next_arrival]].arrival_step;
            continue;
        }

        step_record rec;
        rec.step = step;
        const auto t0 = clock::now();

        // Admission (FCFS, head-of-line blocking).
        while (!waiting.empty() && (cfg.max_batch == 0 || running.size() < cfg.max_batch)) {
            const std::size_t idx = waiting.front();
            const std::size_t need = cache.blocks_needed_for_new(workload[idx].total_len());
            if (need > cache.total_blocks()) {  // can never fit
                waiting.pop_front();
                res.requests[idx].rejected = true;
                ++res.rejected;
                ++done;
                continue;
            }
            if (reserved + need > cache.total_blocks()) {
                break;
            }
            auto seq = cache.create();
            if (!seq) {
                fail(seq.error());
            }
            waiting.pop_front();
            reserved += need;
            res.requests[idx].admit_step = step;
            running.push_back({idx, *seq, 0, need, false});
        }

        // Execute: prefill new requests, decode one token for the rest.
        for (auto& rr : running) {
            const auto& spec = workload[rr.idx];
            auto& rq = res.requests[rr.idx];
            if (!rr.prefilled) {
                const auto p0 = clock::now();
                for (; rr.pos < spec.prompt_len; ++rr.pos) {
                    auto c = model.forward(cache, rr.seq, spec.id, rr.pos);
                    if (!c) {
                        fail(c.error());
                    }
                    rq.checksum += *c;
                }
                rq.prefill_ms =
                    std::chrono::duration<double, std::milli>(clock::now() - p0).count();
                rr.prefilled = true;
                rec.prefill_tokens += spec.prompt_len;
            } else {
                const auto d0 = clock::now();
                auto c = model.forward(cache, rr.seq, spec.id, rr.pos);
                const auto d1 = clock::now();
                if (!c) {
                    fail(c.error());
                }
                rq.checksum += *c;
                ++rr.pos;
                ++rec.decode_tokens;
                res.decode_token_us.push_back(
                    std::chrono::duration<double, std::micro>(d1 - d0).count());
            }
        }

        // Sample memory at peak occupancy for this step (after execution, before retirement).
        // stats() is excluded from the timed region.
        const auto t_exec = clock::now();
        rec.mem = cache.stats();
        rec.running = running.size();
        const auto t_retire = clock::now();

        // Retire finished requests.
        std::erase_if(running, [&](const running_req& rr) {
            if (rr.pos < workload[rr.idx].total_len()) {
                return false;
            }
            if (auto r = cache.destroy(rr.seq); !r) {
                fail(r.error());
            }
            reserved -= rr.reserved_blocks;
            res.requests[rr.idx].finish_step = step;
            ++done;
            return true;
        });

        const auto t1 = clock::now();
        const double step_s = std::chrono::duration<double>((t_exec - t0) + (t1 - t_retire)).count();
        res.compute_s += step_s;

        rec.step_ms = step_s * 1e3;
        rec.waiting = waiting.size();
        rec.finished = done;
        res.prefill_tokens += rec.prefill_tokens;
        res.decode_tokens += rec.decode_tokens;
        res.peak_running = std::max(res.peak_running, rec.running);
        res.peak_allocated_bytes = std::max(res.peak_allocated_bytes, rec.mem.allocated_bytes);
        res.peak_used_bytes = std::max(res.peak_used_bytes, rec.mem.used_bytes);
        res.total_bytes = rec.mem.total_bytes;
        res.metadata_bytes = std::max(res.metadata_bytes, rec.mem.metadata_bytes);
        if (rec.mem.live_sequences > 0) {
            const double f = rec.mem.internal_fragmentation();
            res.peak_fragmentation = std::max(res.peak_fragmentation, f);
            frag_sum += f;
            util_sum += rec.mem.utilization();
            ++frag_samples;
        }
        if (cfg.record_steps) {
            res.steps_log.push_back(rec);
        }
        ++step;
    }

    res.steps = step;
    if (frag_samples > 0) {
        res.mean_fragmentation = frag_sum / static_cast<double>(frag_samples);
        res.mean_utilization = util_sum / static_cast<double>(frag_samples);
    }
    return res;
}

/// Replay a workload through the real `kvcache::scheduler<Cache, Policy>` using the
/// plan_step() -> model.forward() -> commit_step() engine loop.
template <kvcache::kv_cache Cache, kvcache::scheduling_policy Policy = kvcache::fcfs_policy>
run_result run_scheduled_workload(Cache& cache, synthetic_model& model,
                                  const std::vector<request_spec>& workload,
                                  const kvcache::scheduler_config& sched_cfg,
                                  Policy policy = {}, bool record_steps = true) {
    using clock = std::chrono::steady_clock;

    run_result res;
    res.requests.resize(workload.size());
    for (std::size_t i = 0; i < workload.size(); ++i) {
        auto& r = res.requests[i];
        r.id = workload[i].id;
        r.prompt_len = workload[i].prompt_len;
        r.output_len = workload[i].output_len;
        r.arrival_step = workload[i].arrival_step;
    }

    std::vector<std::size_t> order(workload.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::ranges::stable_sort(order, {}, [&](std::size_t i) { return workload[i].arrival_step; });

    kvcache::scheduler<Cache, Policy> sched(cache, sched_cfg, std::move(policy));
    std::unordered_map<kvcache::request_id, std::size_t> active_index;
    std::vector<std::vector<float>> per_pos_checksums(workload.size());
    // Admit/finish steps are stamped with the driver's clock (`step`), the same clock as
    // arrival_step. The scheduler's own step counter does not advance over idle gaps, so its
    // timestamps cannot be compared with arrivals.
    std::vector<bool> admitted(workload.size(), false);

    auto fail_cache = [](kvcache::cache_error e) {
        throw std::runtime_error("cache error during benchmark: " +
                                 std::string(kvcache::to_string(e)));
    };
    auto fail_sched = [](kvcache::scheduler_error e) {
        throw std::runtime_error("scheduler error during benchmark: " +
                                 std::string(kvcache::to_string(e)));
    };

    std::size_t next_arrival = 0;
    std::size_t done = 0;
    std::size_t step = 0;
    std::size_t frag_samples = 0;
    double frag_sum = 0, util_sum = 0;

    auto retire_finished = [&]() {
        std::vector<kvcache::request_id> finished_ids;
        for (const auto& [rid, idx] : active_index) {
            const kvcache::request& req = sched.get(rid);
            if (req.state == kvcache::request_state::finished) {
                auto& rq = res.requests[idx];
                if (!admitted[idx]) {  // rejected after being queued: never ran
                    rq.admit_step = step;
                }
                rq.finish_step = step;
                rq.preemption_count = req.preemption_count;
                double sum = 0.0;
                for (float v : per_pos_checksums[idx]) {
                    sum += static_cast<double>(v);
                }
                rq.checksum = sum;
                finished_ids.push_back(rid);
                ++done;
            }
        }
        for (const kvcache::request_id rid : finished_ids) {
            active_index.erase(rid);
        }
    };

    while (done < workload.size()) {
        // Submit arriving requests for the current engine step.
        while (next_arrival < order.size() && workload[order[next_arrival]].arrival_step <= step) {
            const std::size_t idx = order[next_arrival++];
            const auto& spec = workload[idx];
            std::vector<kvcache::token> prompt(spec.prompt_len, static_cast<kvcache::token>(idx));
            auto submitted = sched.submit(prompt, {.max_new_tokens = spec.output_len});
            if (!submitted) {
                res.requests[idx].rejected = true;
                ++res.rejected;
                ++done;
                continue;
            }
            active_index.emplace(*submitted, idx);
            per_pos_checksums[idx].assign(spec.prompt_len + spec.output_len - 1, 0.0f);
        }

        if (sched.idle()) {
            if (next_arrival < order.size()) {
                step = workload[order[next_arrival]].arrival_step;
                continue;
            }
            break;
        }

        step_record rec;
        rec.step = step;
        const auto t0 = clock::now();

        const kvcache::step_plan plan = sched.plan_step();
        std::vector<kvcache::step_result> results;
        results.reserve(plan.prefill_items.size() + plan.decode_items.size());

        for (const auto& item : plan.prefill_items) {
            const std::size_t idx = active_index.at(item.req_id);
            const auto& spec = workload[idx];
            if (!admitted[idx]) {  // first admission (re-prefills after preemption don't count)
                admitted[idx] = true;
                res.requests[idx].admit_step = step;
            }
            const auto p0 = clock::now();
            for (std::size_t j = 0; j < item.tokens.size(); ++j) {
                const std::size_t pos = item.start_pos + j;
                auto c = model.forward(cache, item.seq, spec.id, pos);
                if (!c) {
                    fail_cache(c.error());
                }
                if (pos < per_pos_checksums[idx].size()) {
                    per_pos_checksums[idx][pos] = *c;
                }
            }
            res.requests[idx].prefill_ms +=
                std::chrono::duration<double, std::milli>(clock::now() - p0).count();
            rec.prefill_tokens += item.tokens.size();
            results.push_back({.req_id = item.req_id,
                               .next_token = static_cast<kvcache::token>(
                                   item.start_pos + item.tokens.size())});
        }

        for (const auto& item : plan.decode_items) {
            const std::size_t idx = active_index.at(item.req_id);
            const auto& spec = workload[idx];
            const auto d0 = clock::now();
            auto c = model.forward(cache, item.seq, spec.id, item.pos);
            const auto d1 = clock::now();
            if (!c) {
                fail_cache(c.error());
            }
            if (item.pos < per_pos_checksums[idx].size()) {
                per_pos_checksums[idx][item.pos] = *c;
            }
            ++rec.decode_tokens;
            res.decode_token_us.push_back(
                std::chrono::duration<double, std::micro>(d1 - d0).count());
            results.push_back({.req_id = item.req_id,
                               .next_token = static_cast<kvcache::token>(item.pos + 1)});
        }

        // Sample memory at peak occupancy before commit_step() retires finished sequences.
        const auto t_exec = clock::now();
        rec.mem = cache.stats();
        rec.running = sched.num_running();
        const auto t_retire = clock::now();

        if (!results.empty()) {
            if (auto r = sched.commit_step(results); !r) {
                fail_sched(r.error());
            }
        }
        retire_finished();

        const auto t1 = clock::now();
        const double step_s = std::chrono::duration<double>((t_exec - t0) + (t1 - t_retire)).count();
        res.compute_s += step_s;

        rec.step_ms = step_s * 1e3;
        rec.waiting = sched.num_waiting();
        rec.finished = done;
        res.prefill_tokens += rec.prefill_tokens;
        res.decode_tokens += rec.decode_tokens;
        res.peak_running = std::max(res.peak_running, rec.running);
        res.peak_allocated_bytes = std::max(res.peak_allocated_bytes, rec.mem.allocated_bytes);
        res.peak_used_bytes = std::max(res.peak_used_bytes, rec.mem.used_bytes);
        res.total_bytes = rec.mem.total_bytes;
        res.metadata_bytes = std::max(res.metadata_bytes, rec.mem.metadata_bytes);
        if (rec.mem.live_sequences > 0) {
            const double f = rec.mem.internal_fragmentation();
            res.peak_fragmentation = std::max(res.peak_fragmentation, f);
            frag_sum += f;
            util_sum += rec.mem.utilization();
            ++frag_samples;
        }
        if (record_steps) {
            res.steps_log.push_back(rec);
        }
        ++step;
    }

    res.steps = step;
    res.preemptions = sched.stats().preemptions;
    if (frag_samples > 0) {
        res.mean_fragmentation = frag_sum / static_cast<double>(frag_samples);
        res.mean_utilization = util_sum / static_cast<double>(frag_samples);
    }
    return res;
}

}  // namespace kvbench
