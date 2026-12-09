#pragma once
// Shared vocabulary types for the KV-cache library (Proposal-2 "Shared data types").
// See docs/open-questions.md for decisions here that the team has not yet signed off on.

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <stdexcept>

namespace kvcache {

/// Integer id of a vocabulary entry.
using token = std::int32_t;

/// Handle of one sequence stored in a KV cache.
///
/// `index` is cache-internal (a slot or sequence-table index); `incarnation` is bumped every time
/// the index is reused, so a stale handle held after destroy() is detected instead of silently
/// aliasing a new sequence. Treat it as opaque outside the cache that issued it.
struct seq_id {
    std::uint32_t index = 0;
    std::uint32_t incarnation = 0;
    // TODO: Consider if this representation of a seq_id makes sense
    // Currently, contiguous treats index as meaning the actual block index 
    // and so it needs incarnation to distinguish block reuse.

    // But for paged, the ID can just be a counter as there's no explicit correspondence
    // to the physical id, so it doesn't need incarnation
    // If incarnation is something implementation specific, it shouldn't be in the general concept
    // Perhaps have seq_id just hold an ID, and then Contiguous can manually handle assigning an ID
    // that captures both the physical index and the incarnation?

    friend constexpr bool operator==(seq_id, seq_id) = default;
    friend constexpr auto operator<=>(seq_id, seq_id) = default;
};

/// Handle of one user request in the scheduler.
struct request_id {
    std::uint64_t value = 0;

    friend constexpr bool operator==(request_id, request_id) = default;
    friend constexpr auto operator<=>(request_id, request_id) = default;
};

/// Cache shape and size
struct cache_config {
    // cache storage settings
    std::size_t tokens_per_block = 0;
    std::size_t num_blocks = 0;

    // model info
    std::size_t num_layers = 0;
    std::size_t num_kv_heads = 0;
    std::size_t head_dim = 0;

    /// Width of one token's K (or V) vector for one layer: num_kv_heads * head_dim.
    [[nodiscard]] constexpr std::size_t kv_dim() const noexcept { return num_kv_heads * head_dim; }

    /// Bytes to store one token's K *and* V across every layer.
    [[nodiscard]] constexpr std::size_t bytes_per_token(std::size_t elem_size) const noexcept {
        return 2 * num_layers * kv_dim() * elem_size;
    }

    [[nodiscard]] constexpr std::size_t bytes_per_block(std::size_t elem_size) const noexcept {
        return tokens_per_block * bytes_per_token(elem_size);
    }

    /// Throws std::invalid_argument if any size is zero.
    void validate() const {
        if (num_blocks == 0) {
            throw std::invalid_argument("cache_config: num_blocks must be > 0");
        }
        if (tokens_per_block == 0) {
            throw std::invalid_argument("cache_config: tokens per block must be > 0");
        }
        if (num_layers == 0) {
            throw std::invalid_argument("cache_config: num_layers must be > 0");
        }
        if (kv_dim() == 0) {
            throw std::invalid_argument("cache_config: num_kv_heads and head_dim must be > 0");
        }
    }
};

/// Why a cache operation failed.
enum class cache_error : std::uint8_t {
    out_of_blocks,     ///< no free block / slot to satisfy the request
    invalid_sequence,  ///< seq_id unknown or already released
    invalid_layer,     ///< layer >= num_layers
    bad_shape,         ///< K or V span has the wrong length (must be kv_dim())
    sequence_full,     ///< sequence hit a per-sequence limit (contiguous: max_seq_len)
    layer_order,       ///< append to layer l would put it ahead of layer l-1
};

[[nodiscard]] constexpr std::string_view to_string(cache_error e) noexcept {
    switch (e) {
        case cache_error::out_of_blocks: return "out_of_blocks";
        case cache_error::invalid_sequence: return "invalid_sequence";
        case cache_error::invalid_layer: return "invalid_layer";
        case cache_error::bad_shape: return "bad_shape";
        case cache_error::sequence_full: return "sequence_full";
        case cache_error::layer_order: return "layer_order";
    }
    return "unknown";
}

/// Memory accounting snapshot returned by every cache's stats().
///
/// Definitions (all in bytes of K/V payload unless noted):
///   total_bytes      the whole pool the cache reserved at construction
///   allocated_bytes  the part of the pool currently assigned to live sequences
///   used_bytes       the part of allocated_bytes that actually holds K/V written by append()
///   metadata_bytes   bookkeeping outside the pool (block tables, free lists, lengths, ...)
struct memory_stats {
    std::size_t total_bytes = 0;
    std::size_t allocated_bytes = 0;
    std::size_t used_bytes = 0;
    std::size_t metadata_bytes = 0;
    std::size_t live_sequences = 0;
    std::size_t total_blocks = 0;
    std::size_t free_blocks = 0;

    /// Fraction of memory handed to sequences that is not holding data (0 = no waste).
    [[nodiscard]] constexpr double internal_fragmentation() const noexcept {
        return allocated_bytes == 0
                   ? 0.0
                   : 1.0 - static_cast<double>(used_bytes) / static_cast<double>(allocated_bytes);
    }

    /// Fraction of the whole pool that is holding data.
    [[nodiscard]] constexpr double utilization() const noexcept {
        return total_bytes == 0 ? 0.0
                                : static_cast<double>(used_bytes) / static_cast<double>(total_bytes);
    }
};

}  // namespace kvcache

template <>
struct std::hash<kvcache::seq_id> {
    std::size_t operator()(kvcache::seq_id s) const noexcept {
        return std::hash<std::uint64_t>{}((std::uint64_t{s.incarnation} << 32) | s.index);
    }
};

template <>
struct std::hash<kvcache::request_id> {
    std::size_t operator()(kvcache::request_id r) const noexcept {
        return std::hash<std::uint64_t>{}(r.value);
    }
};
