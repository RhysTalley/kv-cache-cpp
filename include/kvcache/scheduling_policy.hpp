#pragma once
// Pluggable scheduling policy concept and built-in policies (Proposal-2, Part B).
//
// Policies separate *policy* (which request to run or evict) from *mechanism* (how the
// scheduler manages queues, budgets, and KV-cache lifetimes). Policies are bound at compile
// time via the `scheduling_policy` concept rather than virtual dispatch.

#include <algorithm>
#include <cassert>
#include <concepts>
#include <span>
#include <tuple>
#include <type_traits>

#include "kvcache/scheduler_types.hpp"

namespace kvcache {

/// Contract every scheduling policy satisfies.
///
/// Semantics:
///  * priority(req) returns any totally ordered key; smaller values have higher priority
///    (admitted and scheduled earlier).
///  * pick_victim(running) selects one request_id to preempt from a non-empty span of
///    currently running requests when cache memory is exhausted.
template <class P>
concept scheduling_policy =
    std::movable<P> &&
    requires(const P& policy, const request& req, std::span<const request* const> running) {
        { policy.priority(req) } -> std::totally_ordered;
        { policy.pick_victim(running) } -> std::same_as<request_id>;
    };

/// First-Come, First-Served policy: oldest request runs first; newest request is evicted first.
struct fcfs_policy {
    [[nodiscard]] constexpr auto priority(const request& req) const noexcept {
        return std::tuple{req.arrival_step, req.id.value};
    }

    [[nodiscard]] request_id pick_victim(std::span<const request* const> running) const noexcept {
        assert(!running.empty() && "pick_victim(): running candidates must not be empty");
        const auto it = std::ranges::max_element(
            running, {}, [this](const request* req) noexcept { return priority(*req); });
        return (*it)->id;
    }
};

/// Shortest-Job-First policy: shortest expected total length runs first; when memory runs out,
/// evicts the running request with the most remaining work.
struct shortest_first_policy {
    [[nodiscard]] constexpr auto priority(const request& req) const noexcept {
        const std::size_t expected_total = req.prompt.size() + req.params.max_new_tokens;
        return std::tuple{expected_total, req.arrival_step, req.id.value};
    }

    [[nodiscard]] request_id pick_victim(std::span<const request* const> running) const noexcept {
        assert(!running.empty() && "pick_victim(): running candidates must not be empty");
        const auto it = std::ranges::max_element(running, {}, [](const request* req) noexcept {
            return std::tuple{req->remaining_tokens(), req->arrival_step, req->id.value};
        });
        return (*it)->id;
    }
};

static_assert(scheduling_policy<fcfs_policy>);
static_assert(scheduling_policy<shortest_first_policy>);
static_assert(std::is_empty_v<fcfs_policy>);
static_assert(std::is_empty_v<shortest_first_policy>);

}  // namespace kvcache
