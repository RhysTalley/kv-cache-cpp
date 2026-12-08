#pragma once
// How the generic tests build each cache under test. To run the conformance suite against a new
// cache (e.g. paged_kv_cache<float, 16>), add a cache_factory specialization and append the type
// to `all_cache_types` below.

#include <cstddef>
#include <tuple>

#include "kvcache/contiguous_kv_cache.hpp"
#include "kvcache/types.hpp"

namespace kvcache::test {

/// Builds a cache that can hold at least `max_sequences` sequences of `max_tokens` tokens each.
template <class Cache>
struct cache_factory;

template <class Elem>
struct cache_factory<contiguous_kv_cache<Elem>> {
    static contiguous_kv_cache<Elem> make(cache_config shape, std::size_t max_sequences,
                                          std::size_t max_tokens) {
        shape.num_blocks = max_sequences;
        return contiguous_kv_cache<Elem>(shape, max_tokens);
    }
};

// template <class Elem, std::size_t B>
// struct cache_factory<paged_kv_cache<Elem, B>> {
//     static paged_kv_cache<Elem, B> make(cache_config shape, std::size_t max_sequences,
//                                         std::size_t max_tokens) {
//         shape.num_blocks = max_sequences * ((max_tokens + B - 1) / B);
//         return paged_kv_cache<Elem, B>(shape);
//     }
// };

using all_cache_types = std::tuple<contiguous_kv_cache<float>>;

}  // namespace kvcache::test
