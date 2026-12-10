#pragma once
// Vocabulary types for the batching scheduler (Proposal-2, Part B).
// Kept separate from types.hpp so the KV-cache layer has no dependency on scheduler state.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "kvcache/types.hpp"

namespace kvcache {

/// Lifecycle state of a user request inside the scheduler.
enum class request_state : std::uint8_t {
    waiting,
    running,
    finished,
};

[[nodiscard]] constexpr std::string_view to_string(request_state s) noexcept {
    switch (s) {
        case request_state::waiting: return "waiting";
        case request_state::running: return "running";
        case request_state::finished: return "finished";
    }
    return "unknown";
}

/// How the scheduler forms batches across steps.
/// (`static` is a C++ keyword, so the baseline mode is named `static_batch`.)
enum class batching_mode : std::uint8_t {
    continuous,    ///< admit waiting requests whenever capacity allows
    static_batch,  ///< admit a new batch only after the current batch drains completely
};

[[nodiscard]] constexpr std::string_view to_string(batching_mode m) noexcept {
    switch (m) {
        case batching_mode::continuous: return "continuous";
        case batching_mode::static_batch: return "static_batch";
    }
    return "unknown";
}

/// Expected, recoverable errors returned by scheduler operations.
enum class scheduler_error : std::uint8_t {
    empty_prompt,            ///< submitted prompt has zero tokens
    exceeds_max_seq_len,     ///< prompt length exceeds scheduler_config::max_seq_len
    exceeds_cache_capacity,  ///< prompt cannot fit even in an empty cache
    unknown_request,         ///< request_id does not correspond to any submitted request
    request_not_running,     ///< commit_step received a result for a non-running request
    duplicate_result,        ///< commit_step received multiple results for the same request
    cache_failure,           ///< underlying kv_cache returned an unexpected cache_error
};

[[nodiscard]] constexpr std::string_view to_string(scheduler_error e) noexcept {
    switch (e) {
        case scheduler_error::empty_prompt: return "empty_prompt";
        case scheduler_error::exceeds_max_seq_len: return "exceeds_max_seq_len";
        case scheduler_error::exceeds_cache_capacity: return "exceeds_cache_capacity";
        case scheduler_error::unknown_request: return "unknown_request";
        case scheduler_error::request_not_running: return "request_not_running";
        case scheduler_error::duplicate_result: return "duplicate_result";
        case scheduler_error::cache_failure: return "cache_failure";
    }
    return "unknown";
}

/// Per-request generation limits and stopping criteria.
struct generation_params {
    std::size_t max_new_tokens = 16;
    std::optional<token> eos_token = std::nullopt;
    int user_priority = 0;  ///< optional hook for custom priority policies (smaller runs first)
};

/// Full scheduler-side state of one user request.
struct request {
    request_id id{};
    std::optional<seq_id> seq{};  ///< present iff state == request_state::running
    request_state state = request_state::waiting;

    std::vector<token> prompt;
    std::vector<token> generated;
    generation_params params{};

    std::size_t arrival_step = 0;
    std::optional<std::size_t> first_admit_step{};
    std::optional<std::size_t> finish_step{};
    std::size_t preemption_count = 0;

    /// Total tokens produced or provided so far (prompt + generated).
    [[nodiscard]] std::size_t total_tokens() const noexcept {
        return prompt.size() + generated.size();
    }

    /// Upper bound on how many tokens this request may still generate.
    [[nodiscard]] std::size_t remaining_tokens() const noexcept {
        return params.max_new_tokens > generated.size()
                   ? params.max_new_tokens - generated.size()
                   : 0;
    }

    /// True while the request has not finished.
    [[nodiscard]] bool is_active() const noexcept {
        return state == request_state::waiting || state == request_state::running;
    }

    /// Most recent token of the sequence (fed as the next decode input).
    [[nodiscard]] token last_token() const noexcept {
        assert(!prompt.empty() && "request invariant violated: empty prompt");
        return generated.empty() ? prompt.back() : generated.back();
    }
};

/// Work item for a sequence whose KV cache must be populated from scratch
/// (either initial prompt prefill or recomputation after preemption).
struct prefill_item {
    request_id req_id{};
    seq_id seq{};
    std::vector<token> tokens;
    std::size_t start_pos = 0;
};

/// Work item for a sequence advancing by one newly generated token.
struct decode_item {
    request_id req_id{};
    seq_id seq{};
    token input_token = 0;
    std::size_t pos = 0;
};

/// Execution plan emitted by scheduler::plan_step() for one engine iteration.
struct step_plan {
    std::vector<prefill_item> prefill_items;
    std::vector<decode_item> decode_items;
    std::vector<request_id> preempted;

    [[nodiscard]] bool empty() const noexcept {
        return prefill_items.empty() && decode_items.empty();
    }

    /// Total number of tokens the model will process in this step.
    [[nodiscard]] std::size_t scheduled_tokens() const noexcept {
        const std::size_t prefill_tokens = std::ranges::fold_left(
            prefill_items, std::size_t{0},
            [](std::size_t acc, const prefill_item& item) { return acc + item.tokens.size(); });
        return prefill_tokens + decode_items.size();
    }
};

/// Model output for one planned prefill or decode item, passed back to commit_step().
struct step_result {
    request_id req_id{};
    token next_token = 0;
};

/// Configuration knobs controlling scheduler admission, batching, and safety margins.
struct scheduler_config {
    std::size_t max_batch = 32;
    std::size_t max_tokens_per_step = 2048;
    std::size_t max_seq_len = 512;
    std::size_t watermark_blocks = 0;  ///< reserved free blocks kept as headroom during admission
    batching_mode mode = batching_mode::continuous;

    /// Throws std::invalid_argument if any required limit is zero.
    void validate() const {
        if (max_batch == 0) {
            throw std::invalid_argument("scheduler_config: max_batch must be > 0");
        }
        if (max_tokens_per_step == 0) {
            throw std::invalid_argument("scheduler_config: max_tokens_per_step must be > 0");
        }
        if (max_seq_len == 0) {
            throw std::invalid_argument("scheduler_config: max_seq_len must be > 0");
        }
    }
};

/// Cumulative scheduler metrics returned by scheduler::stats().
struct scheduler_stats {
    std::size_t steps = 0;
    std::size_t preemptions = 0;
    std::size_t rejections = 0;
    std::size_t peak_batch_size = 0;
    std::size_t tokens_generated = 0;
};

}  // namespace kvcache
