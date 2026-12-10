// Tests specific to the contiguous baseline (behaviour beyond the generic kv_cache contract).

#include <cstddef>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kvcache/contiguous_kv_cache.hpp"

using namespace kvcache;

namespace {

constexpr cache_config kShape{.num_blocks = 4, .num_layers = 2, .num_kv_heads = 1, .head_dim = 8};

/// kShape with a given block size. For the contiguous cache, tokens_per_block is each
/// sequence's maximum length.
constexpr cache_config with_tokens_per_block(std::size_t tokens) {
    cache_config cfg = kShape;
    cfg.tokens_per_block = tokens;
    return cfg;
}

}  // namespace

TEST_CASE("contiguous: one block per sequence, regardless of length", "[contiguous]") {
    contiguous_kv_cache<float> cache(with_tokens_per_block(16));
    REQUIRE(cache.total_blocks() == 4);
    REQUIRE(cache.blocks_needed_for_new(1) == 1);
    REQUIRE(cache.blocks_needed_for_new(16) == 1);
    REQUIRE(cache.blocks_needed_for_new(17) > cache.total_blocks());

    seq_id s = *cache.create();
    REQUIRE(cache.available_blocks() == 3);
    REQUIRE(cache.blocks_needed_for_append(s, 16) == 0);
    REQUIRE(cache.blocks_needed_for_append(s, 17) > cache.total_blocks());
}

TEST_CASE("contiguous: sequence_full at max_seq_len", "[contiguous]") {
    contiguous_kv_cache<float> cache(with_tokens_per_block(4));
    seq_id s = *cache.create();
    std::vector<float> r(kShape.kv_dim(), 0.5f);
    for (int t = 0; t < 4; ++t) {
        for (std::size_t l = 0; l < kShape.num_layers; ++l) {
            REQUIRE(cache.append(s, l, r, r).has_value());
        }
    }
    REQUIRE_FALSE(cache.can_append(s, 1));
    REQUIRE(cache.append(s, 0, r, r).error() == cache_error::sequence_full);
}

TEST_CASE("contiguous: out_of_blocks when every block is taken", "[contiguous]") {
    contiguous_kv_cache<float> cache(with_tokens_per_block(8));
    for (int i = 0; i < 4; ++i) {
        REQUIRE(cache.create().has_value());
    }
    REQUIRE(cache.available_blocks() == 0);
    REQUIRE(cache.create().error() == cache_error::out_of_blocks);
}

TEST_CASE("contiguous: fragmentation reflects the unused tail of each block", "[contiguous]") {
    contiguous_kv_cache<float> cache(with_tokens_per_block(100));
    seq_id s = *cache.create();
    std::vector<float> r(kShape.kv_dim(), 1.0f);
    for (int t = 0; t < 25; ++t) {
        for (std::size_t l = 0; l < kShape.num_layers; ++l) {
            REQUIRE(cache.append(s, l, r, r).has_value());
        }
    }
    const memory_stats st = cache.stats();
    REQUIRE(st.allocated_bytes == 100 * kShape.bytes_per_token(sizeof(float)));
    REQUIRE(st.used_bytes == 25 * kShape.bytes_per_token(sizeof(float)));
    REQUIRE(st.internal_fragmentation() == 0.75);
}

TEST_CASE("contiguous: blocks_for_budget", "[contiguous]") {
    // bytes_per_token = 2 * 2 layers * 8 * 4 B = 128 B; block of 16 tokens = 2048 B.
    constexpr cache_config cfg = with_tokens_per_block(16);
    REQUIRE(contiguous_kv_cache<float>::blocks_for_budget(cfg, 2048) == 1);
    REQUIRE(contiguous_kv_cache<float>::blocks_for_budget(cfg, 10'000) == 4);
    REQUIRE(contiguous_kv_cache<float>::blocks_for_budget(cfg, 100) == 0);
}