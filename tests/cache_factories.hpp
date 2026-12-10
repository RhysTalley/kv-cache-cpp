#pragma once
// How the generic tests build each cache under test. To run the conformance suite against a new
// cache, add a cache_factory specialization and append the type to `all_cache_types` below.
//
// Each factory receives only the model shape (num_layers, num_kv_heads, head_dim) and fills in
// the storage settings (tokens_per_block, num_blocks) that its cache needs.

#include <cstddef>
#include <tuple>

#include "kvcache/contiguous_kv_cache.hpp"
#include "kvcache/paged_kv_cache.hpp"
#include "kvcache/types.hpp"

namespace kvcache::test {

/// Builds a cache that can hold at least `max_sequences` sequences of `max_tokens` tokens each.
template <class Cache>
struct cache_factory;

template <class Elem>
struct cache_factory<contiguous_kv_cache<Elem>> {
    static contiguous_kv_cache<Elem> make(cache_config shape, std::size_t max_sequences,
                                          std::size_t max_tokens) {
        shape.tokens_per_block = max_tokens;  // one block per sequence, sized for the longest
        shape.num_blocks = max_sequences;
        return contiguous_kv_cache<Elem>(shape);
    }
};

/// Block size for paged caches under test. Deliberately small and not a divisor of the token
/// counts the tests use (16, 32, 48, 64), so appends regularly start mid-block, span several
/// blocks, and leave a partly filled last block.
inline constexpr std::size_t kTestTokensPerBlock = 5;

template <class Elem>
struct cache_factory<paged_kv_cache<Elem>> {
    static paged_kv_cache<Elem> make(cache_config shape, std::size_t max_sequences,
                                     std::size_t max_tokens) {
        shape.tokens_per_block = kTestTokensPerBlock;
        const std::size_t blocks_per_sequence =
            (max_tokens + kTestTokensPerBlock - 1) / kTestTokensPerBlock;  // ceil
        shape.num_blocks = max_sequences * blocks_per_sequence;
        return paged_kv_cache<Elem>(shape);
    }
};

using all_cache_types = std::tuple<contiguous_kv_cache<float>, paged_kv_cache<float>>;

}  // namespace kvcache::test