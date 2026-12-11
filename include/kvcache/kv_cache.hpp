#pragma once
// The kv_cache concept (Proposal-2, Part A): the contract every cache satisfies. The scheduler,
// the attention kernel and the benchmark driver are written against this concept only.
//
// Semantics every implementation must follow (tested by tests/kv_cache_conformance.cpp):
//
//  * Handles. seq_id is opaque: callers may copy, compare and hash it, nothing else. A handle
//    is valid from create() until destroy(); afterwards contains() is false and it is never
//    reused for another sequence.
//  * Layers fill in order. For a sequence with per-layer lengths len[0..L-1], the invariant
//    len[0] >= len[1] >= ... >= len[L-1] always holds. append(s, l, k, v) fails with
//    cache_error::layer_order if it would break it.
//  * create() may or may not reserve memory
//  * num_tokens(s) == len[L-1]: the number of tokens fully stored in every layer.
//  * keys(s, l) / values(s, l) return a random-access range of len[l] rows; row t is a
//    std::span<const Elem> of kv_dim() elements laid out [kv_head][head_dim]. The range is a
//    view into the cache: valid until sequence or cache are destroyed. Its
//    row count is fixed when it is created.
//  * blocks_needed_for_new(n) / blocks_needed_for_append(s, n) report how many more blocks the
//    cache would have to claim, under its own rules, for a new sequence of n tokens / for every
//    layer of s to hold num_tokens(s) + n tokens. They ignore how many blocks are free; a
//    request that can never fit returns a value > total_blocks(), so
//    `blocks_needed_for_new(n) <= available_blocks()` rejects it.
//  * Calling keys/values/num_tokens/can_append/blocks_needed_for_append with an invalid seq_id
//    is a precondition violation: debug builds assert, release builds return an empty/zero
//    result,  (blocks_needed_for_append returns a value > total_blocks()).

#include <concepts>
#include <cstddef>
#include <expected>
#include <ranges>
#include <span>

#include "kvcache/types.hpp"

namespace kvcache {

/// A random-access range whose elements are K (or V) rows convertible to span<const Elem>.
// (range of spans, each span is a K or V row)
template <class R, class Elem>
concept kv_row_range =
    std::ranges::random_access_range<R> && std::ranges::sized_range<R> &&
    std::convertible_to<std::ranges::range_reference_t<R>, std::span<const Elem>>;

template <class C>
concept kv_cache = requires(C& c, const C& cc, seq_id s, std::size_t layer, std::size_t n,
                            std::span<const typename C::element_type> row) {
    typename C::element_type;

    requires std::constructible_from<C, cache_config>;
    { c.create() } -> std::same_as<std::expected<seq_id, cache_error>>;
    { c.destroy(s) } -> std::same_as<std::expected<void, cache_error>>;
    { c.append(s, layer, row, row) } -> std::same_as<std::expected<void, cache_error>>;

    { cc.keys(s, layer) } -> kv_row_range<typename C::element_type>;
    { cc.values(s, layer) } -> kv_row_range<typename C::element_type>;

    { cc.num_tokens(s) } -> std::same_as<std::size_t>;
    { cc.contains(s) } -> std::same_as<bool>;
    { cc.can_append(s, n) } -> std::same_as<bool>;
    { cc.blocks_needed_for_new(n) } -> std::same_as<std::size_t>;
    { cc.blocks_needed_for_append(s, n) } -> std::same_as<std::size_t>;
    { cc.available_blocks() } -> std::same_as<std::size_t>;
    { cc.total_blocks() } -> std::same_as<std::size_t>;
    { cc.stats() } -> std::same_as<memory_stats>;
    { cc.config() } -> std::same_as<const cache_config&>;
};

}  // namespace kvcache
