#pragma once
// Generic batching scheduler parameterized by any `kv_cache` and `scheduling_policy`
// (Proposal-2, Part B).
//
// Responsibilities:
//  * Track request lifecycles (waiting -> running -> finished) across steps.
//  * Support both continuous batching (admit whenever capacity allows) and static batching
//    (drain the current batch completely before admitting the next).
//  * Guard KV-cache capacity without knowing cache internals: every memory decision goes through
//    the `kv_cache` concept (`blocks_needed_for_new`, `blocks_needed_for_append`,
//    `available_blocks`, `total_blocks`), handling both eager-allocating caches (contiguous) and
//    lazy-allocating caches (paged) uniformly.
//  * Preempt running requests under memory pressure according to `Policy::pick_victim()` and
//    re-queue them for recomputation when memory becomes available.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ranges>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kvcache/kv_cache.hpp"
#include "kvcache/scheduler_types.hpp"
#include "kvcache/scheduling_policy.hpp"

namespace kvcache {

template <kv_cache Cache, scheduling_policy Policy = fcfs_policy>
class scheduler {
public:
    using cache_type = Cache;
    using policy_type = Policy;

    explicit scheduler(Cache& cache, scheduler_config cfg, Policy policy = {})
        : cache_(cache), cfg_(validated(cfg)), policy_(std::move(policy)) {}

    scheduler(const scheduler&) = delete;
    scheduler& operator=(const scheduler&) = delete;
    scheduler(scheduler&&) = delete;
    scheduler& operator=(scheduler&&) = delete;

    /// RAII cleanup: release any sequences still held in the underlying cache.
    ~scheduler() {
        for (const request_id id : running_) {
            auto it = requests_.find(id);
            if (it != requests_.end() && it->second.seq.has_value() &&
                cache_.contains(*it->second.seq)) {
                (void)cache_.destroy(*it->second.seq);
            }
        }
    }

    /// Queue a new user request. Rejects empty prompts or prompts that can never fit.
    [[nodiscard]] std::expected<request_id, scheduler_error> submit(
        std::span<const token> prompt, generation_params params = {}) {
        if (prompt.empty()) {
            ++stats_.rejections;
            return std::unexpected(scheduler_error::empty_prompt);
        }
        if (prompt.size() > cfg_.max_seq_len) {
            ++stats_.rejections;
            return std::unexpected(scheduler_error::exceeds_max_seq_len);
        }
        if (cache_.blocks_needed_for_new(prompt.size()) > cache_.total_blocks()) {
            ++stats_.rejections;
            return std::unexpected(scheduler_error::exceeds_cache_capacity);
        }

        const request_id id{next_id_++};
        request req{
            .id = id,
            .seq = std::nullopt,
            .state = request_state::waiting,
            .prompt = std::vector<token>(prompt.begin(), prompt.end()),
            .generated = {},
            .params = params,
            .arrival_step = stats_.steps,
            .first_admit_step = std::nullopt,
            .finish_step = std::nullopt,
            .preemption_count = 0,
        };
        requests_.emplace(id, std::move(req));
        waiting_.push_back(id);
        return id;
    }

    /// Decide this step's prefills, decodes, and preemptions.
    [[nodiscard]] step_plan plan_step() {
        step_plan plan;
        if (idle()) {
            return plan;
        }

        // Phase A: keep running sequences within cache capacity, preempting if necessary.
        const std::size_t decode_blocks = prepare_running_decodes(plan);

        // Sort surviving running requests in policy priority order and emit decode items.
        sort_by_priority(running_);
        plan.decode_items.reserve(running_.size());
        for (const request_id id : running_) {
            const request& req = requests_.at(id);
            assert(req.seq.has_value());
            plan.decode_items.push_back(decode_item{
                .req_id = req.id,
                .seq = *req.seq,
                .input_token = req.last_token(),
                .pos = cache_.num_tokens(*req.seq),
            });
        }

        // Blocks committed for this step's appends that the cache has not yet deducted.
        std::size_t pending_blocks = decode_blocks;
        std::size_t token_budget = cfg_.max_tokens_per_step > plan.decode_items.size()
                                       ? cfg_.max_tokens_per_step - plan.decode_items.size()
                                       : 0;

        // Phase B: admit waiting requests when mode and pressure allow.
        // Static batching waits until the current batch drains completely; continuous batching
        // skips admission only on a step that already suffered preemption (prevents thrashing).
        const bool can_admit =
            !waiting_.empty() && plan.preempted.empty() &&
            (cfg_.mode == batching_mode::continuous || running_.empty());

        if (can_admit) {
            admit_waiting(plan, pending_blocks, token_budget);
        }

        // Phase C: update step accounting.
        stats_.peak_batch_size = std::max(stats_.peak_batch_size, running_.size());
        if (!plan.empty() || !plan.preempted.empty()) {
            ++stats_.steps;
        }
        return plan;
    }

    /// Record the model's generated tokens for the current step and retire finished requests.
    /// All-or-nothing validation: if any entry is invalid, no request state is modified.
    [[nodiscard]] std::expected<void, scheduler_error> commit_step(
        std::span<const step_result> results) {
        std::unordered_set<request_id> seen;
        seen.reserve(results.size());
        for (const step_result& res : results) {
            const auto it = requests_.find(res.req_id);
            if (it == requests_.end()) {
                return std::unexpected(scheduler_error::unknown_request);
            }
            if (it->second.state != request_state::running || !it->second.seq.has_value()) {
                return std::unexpected(scheduler_error::request_not_running);
            }
            if (!seen.insert(res.req_id).second) {
                return std::unexpected(scheduler_error::duplicate_result);
            }
        }

        const std::size_t completed_step = stats_.steps > 0 ? stats_.steps - 1 : 0;
        for (const step_result& res : results) {
            request& req = requests_.at(res.req_id);
            if (req.remaining_tokens() > 0) {
                req.generated.push_back(res.next_token);
                ++stats_.tokens_generated;
            }

            const bool hit_max_new = req.generated.size() >= req.params.max_new_tokens;
            const bool hit_eos =
                req.params.eos_token.has_value() && res.next_token == *req.params.eos_token;
            const bool hit_max_seq = req.total_tokens() >= cfg_.max_seq_len;

            if (hit_max_new || hit_eos || hit_max_seq) {
                if (auto r = finish_running(req, completed_step); !r) {
                    return r;
                }
            }
        }
        return {};
    }

    [[nodiscard]] bool idle() const noexcept { return waiting_.empty() && running_.empty(); }
    [[nodiscard]] bool contains(request_id id) const noexcept { return requests_.contains(id); }
    [[nodiscard]] const request& get(request_id id) const { return requests_.at(id); }
    [[nodiscard]] const scheduler_stats& stats() const noexcept { return stats_; }
    [[nodiscard]] const scheduler_config& config() const noexcept { return cfg_; }
    [[nodiscard]] const Policy& policy() const noexcept { return policy_; }
    [[nodiscard]] std::size_t num_waiting() const noexcept { return waiting_.size(); }
    [[nodiscard]] std::size_t num_running() const noexcept { return running_.size(); }

private:
    static const scheduler_config& validated(const scheduler_config& cfg) {
        cfg.validate();
        return cfg;
    }

    void sort_by_priority(std::vector<request_id>& ids) const {
        std::ranges::stable_sort(
            ids, {}, [this](request_id id) { return policy_.priority(requests_.at(id)); });
    }

    [[nodiscard]] std::size_t total_decode_blocks_needed() const noexcept {
        std::size_t total = 0;
        for (const request_id id : running_) {
            const request& req = requests_.at(id);
            assert(req.seq.has_value());
            total += cache_.blocks_needed_for_append(*req.seq, 1);
        }
        return total;
    }

    [[nodiscard]] std::expected<void, scheduler_error> finish_running(request& req,
                                                                      std::size_t step_idx) {
        assert(req.seq.has_value());
        if (auto r = cache_.destroy(*req.seq); !r) {
            return std::unexpected(scheduler_error::cache_failure);
        }
        req.seq = std::nullopt;
        req.state = request_state::finished;
        req.finish_step = step_idx;
        std::erase(running_, req.id);
        return {};
    }

    /// Ensure every surviving running sequence can append one token.
    /// Returns the total extra blocks those decodes will require from the cache.
    [[nodiscard]] std::size_t prepare_running_decodes(step_plan& plan) {
        // Retire any sequence that hit a hard per-sequence cache limit (e.g. contiguous slot size).
        std::vector<request_id> maxed_out;
        for (const request_id id : running_) {
            const request& req = requests_.at(id);
            assert(req.seq.has_value());
            if (cache_.blocks_needed_for_append(*req.seq, 1) > cache_.total_blocks()) {
                maxed_out.push_back(id);
            }
        }
        for (const request_id id : maxed_out) {
            auto r = finish_running(requests_.at(id), stats_.steps);
            assert(r.has_value());
            (void)r;
        }

        // Preempt victims chosen by Policy until all remaining decodes fit in available blocks.
        std::size_t needed = total_decode_blocks_needed();
        while (!running_.empty() && needed > cache_.available_blocks()) {
            if (running_.size() == 1) {
                // Even as the sole resident, this sequence cannot grow further without exceeding
                // the entire cache pool; retire it instead of livelocking.
                auto r = finish_running(requests_.at(running_.front()), stats_.steps);
                assert(r.has_value());
                (void)r;
                needed = 0;
                break;
            }

            std::vector<const request*> candidates;
            candidates.reserve(running_.size());
            for (const request_id id : running_) {
                candidates.push_back(&requests_.at(id));
            }
            const request_id victim_id = policy_.pick_victim(candidates);
            preempt_running(victim_id, plan);
            needed = total_decode_blocks_needed();
        }
        return needed;
    }

    void preempt_running(request_id victim_id, step_plan& plan) {
        request& victim = requests_.at(victim_id);
        assert(victim.state == request_state::running && victim.seq.has_value());
        auto destroyed = cache_.destroy(*victim.seq);
        assert(destroyed.has_value());
        (void)destroyed;

        victim.seq = std::nullopt;
        victim.state = request_state::waiting;
        ++victim.preemption_count;
        ++stats_.preemptions;

        std::erase(running_, victim_id);
        waiting_.push_back(victim_id);
        plan.preempted.push_back(victim_id);
    }

    void admit_waiting(step_plan& plan, std::size_t& pending_blocks, std::size_t& token_budget) {
        sort_by_priority(waiting_);

        std::size_t processed = 0;
        for (const request_id id : waiting_) {
            request& req = requests_.at(id);
            const std::size_t tokens_needed = req.total_tokens();
            const std::size_t blocks_needed = cache_.blocks_needed_for_new(tokens_needed);

            // Defensive guard: if a previously preempted request can no longer fit even in an
            // empty cache, retire it rather than blocking the queue forever.
            if (blocks_needed > cache_.total_blocks()) {
                req.state = request_state::finished;
                req.finish_step = stats_.steps;
                ++stats_.rejections;
                ++processed;
                continue;
            }

            if (running_.size() >= cfg_.max_batch) {
                break;
            }

            // Allow a single oversized prompt when the engine is completely idle to avoid deadlock.
            if (tokens_needed > token_budget && !running_.empty()) {
                break;
            }

            const std::size_t avail = cache_.available_blocks();
            const std::size_t watermark = running_.empty() ? 0 : cfg_.watermark_blocks;
            const std::size_t reserved = pending_blocks + watermark;
            if (avail < reserved || blocks_needed > avail - reserved) {
                break;  // head-of-line blocking prevents starving larger high-priority requests
            }

            // Account for caches that allocate blocks eagerly in create() (contiguous) as well
            // as caches that defer allocation until append() (paged).
            const std::size_t avail_before = cache_.available_blocks();
            auto seq_res = cache_.create();
            if (!seq_res) {
                break;
            }
            const std::size_t taken_now = avail_before - cache_.available_blocks();
            if (blocks_needed > taken_now) {
                pending_blocks += (blocks_needed - taken_now);
            }
            token_budget = token_budget > tokens_needed ? token_budget - tokens_needed : 0;

            req.seq = *seq_res;
            req.state = request_state::running;
            if (!req.first_admit_step.has_value()) {
                req.first_admit_step = stats_.steps;
            }

            std::vector<token> prefill_tokens;
            prefill_tokens.reserve(tokens_needed);
            prefill_tokens.insert(prefill_tokens.end(), req.prompt.begin(), req.prompt.end());
            prefill_tokens.insert(prefill_tokens.end(), req.generated.begin(), req.generated.end());

            plan.prefill_items.push_back(prefill_item{
                .req_id = req.id,
                .seq = *req.seq,
                .tokens = std::move(prefill_tokens),
                .start_pos = 0,
            });
            running_.push_back(id);
            ++processed;
        }

        if (processed > 0) {
            waiting_.erase(waiting_.begin(),
                           waiting_.begin() + static_cast<std::ptrdiff_t>(processed));
        }
    }

    Cache& cache_;
    scheduler_config cfg_;
    [[no_unique_address]] Policy policy_{};

    std::unordered_map<request_id, request> requests_;
    std::vector<request_id> waiting_;
    std::vector<request_id> running_;
    std::uint64_t next_id_ = 1;
    scheduler_stats stats_{};
};

}  // namespace kvcache
