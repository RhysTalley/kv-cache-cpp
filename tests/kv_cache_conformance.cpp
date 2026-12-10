// Behavioural contract tests that every kv_cache implementation must pass.
// See include/kvcache/kv_cache.hpp for the semantics under test.

#include <cstddef>
#include <cstdint>
#include <random>
#include <ranges>
#include <span>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "tests/cache_factories.hpp"

using namespace kvcache;
using kvcache::test::cache_factory;

namespace {

// Model shape only: each cache_factory fills in tokens_per_block and num_blocks.
constexpr cache_config kShape{.num_layers = 3, .num_kv_heads = 2, .head_dim = 4};

/// Deterministic, distinguishable row contents for (seq tag, token, layer, K/V).
std::vector<float> row(std::size_t tag, std::size_t t, std::size_t layer, int kind) {
    std::vector<float> r(kShape.kv_dim());
    for (std::size_t i = 0; i < r.size(); ++i) {
        r[i] = static_cast<float>(tag * 100000 + t * 1000 + layer * 100 + i * 2) +
               static_cast<float>(kind);
    }
    return r;
}

/// Rows for tokens t0 .. t0+n-1 of one layer, back to back ([token][kv_dim]), matching row().
std::vector<float> rows(std::size_t tag, std::size_t t0, std::size_t n, std::size_t layer,
                        int kind) {
    std::vector<float> out;
    out.reserve(n * kShape.kv_dim());
    for (std::size_t t = t0; t < t0 + n; ++t) {
        const auto r = row(tag, t, layer, kind);
        out.insert(out.end(), r.begin(), r.end());
    }
    return out;
}

template <class Cache>
void append_token(Cache& c, seq_id s, std::size_t tag, std::size_t t) {
    for (std::size_t l = 0; l < kShape.num_layers; ++l) {
        auto k = row(tag, t, l, 0);
        auto v = row(tag, t, l, 1);
        REQUIRE(c.append(s, l, std::span<const float>(k), std::span<const float>(v)).has_value());
    }
}

/// Appends tokens t0 .. t0+n-1 layer by layer, one multi-row append per layer (prefill style).
template <class Cache>
void append_tokens(Cache& c, seq_id s, std::size_t tag, std::size_t t0, std::size_t n) {
    for (std::size_t l = 0; l < kShape.num_layers; ++l) {
        auto k = rows(tag, t0, n, l, 0);
        auto v = rows(tag, t0, n, l, 1);
        REQUIRE(c.append(s, l, std::span<const float>(k), std::span<const float>(v)).has_value());
    }
}

template <class Cache>
void check_contents(const Cache& c, seq_id s, std::size_t tag, std::size_t n) {
    REQUIRE(c.num_tokens(s) == n);
    for (std::size_t l = 0; l < kShape.num_layers; ++l) {
        auto ks = c.keys(s, l);
        auto vs = c.values(s, l);
        REQUIRE(std::ranges::size(ks) == n);
        REQUIRE(std::ranges::size(vs) == n);
        for (std::size_t t = 0; t < n; ++t) {
            std::span<const float> kr = ks[static_cast<std::ptrdiff_t>(t)];
            std::span<const float> vr = vs[static_cast<std::ptrdiff_t>(t)];
            auto ek = row(tag, t, l, 0);
            auto ev = row(tag, t, l, 1);
            REQUIRE(std::vector<float>(kr.begin(), kr.end()) == ek);
            REQUIRE(std::vector<float>(vr.begin(), vr.end()) == ev);
        }
    }
}

}  // namespace

TEMPLATE_LIST_TEST_CASE("kv_cache: round-trips K/V across sequences and layers", "[conformance]",
                        kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 4, 64);
    auto a = cache.create();
    auto b = cache.create();
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    REQUIRE(*a != *b);

    for (std::size_t t = 0; t < 37; ++t) {
        append_token(cache, *a, 1, t);
        if (t < 5) {
            append_token(cache, *b, 2, t);
        }
    }
    check_contents(cache, *a, 1, 37);
    check_contents(cache, *b, 2, 5);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: layer-by-layer prefill and the layer-order invariant",
                        "[conformance]", kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 2, 64);
    seq_id s = *cache.create();
    auto k = row(0, 0, 0, 0);
    std::span<const float> ks(k);

    // Layer 1 cannot get ahead of layer 0.
    REQUIRE(cache.append(s, 1, ks, ks).error() == cache_error::layer_order);

    // Fill layer 0 with 10 tokens before touching layer 1 (prefill style).
    for (int t = 0; t < 10; ++t) {
        REQUIRE(cache.append(s, 0, ks, ks).has_value());
    }
    REQUIRE(cache.num_tokens(s) == 0);  // last layer has nothing yet
    REQUIRE(std::ranges::size(cache.keys(s, 0)) == 10);
    for (int t = 0; t < 10; ++t) {
        REQUIRE(cache.append(s, 1, ks, ks).has_value());
    }
    REQUIRE(cache.append(s, 1, ks, ks).error() == cache_error::layer_order);
    for (int t = 0; t < 10; ++t) {
        REQUIRE(cache.append(s, 2, ks, ks).has_value());
    }
    REQUIRE(cache.num_tokens(s) == 10);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: rejects bad input", "[conformance]",
                        kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 2, 16);
    seq_id s = *cache.create();
    std::vector<float> good(kShape.kv_dim(), 1.0f);
    std::vector<float> bad(kShape.kv_dim() + 1, 1.0f);
    std::vector<float> two_rows(2 * kShape.kv_dim(), 1.0f);

    REQUIRE(cache.append(s, kShape.num_layers, good, good).error() == cache_error::invalid_layer);
    REQUIRE(cache.append(s, 0, bad, good).error() == cache_error::bad_shape);
    REQUIRE(cache.append(s, 0, good, bad).error() == cache_error::bad_shape);
    // K and V must hold the same number of rows.
    REQUIRE(cache.append(s, 0, two_rows, good).error() == cache_error::bad_shape);
    REQUIRE(std::ranges::size(cache.keys(s, 0)) == 0);  // none of the above wrote anything

    // seq_id is opaque; this value is never issued by any cache (all bits set).
    const seq_id bogus{.value = ~std::uint64_t{0}};
    REQUIRE_FALSE(cache.contains(bogus));
    REQUIRE(cache.append(bogus, 0, good, good).error() == cache_error::invalid_sequence);
    REQUIRE(cache.destroy(bogus).error() == cache_error::invalid_sequence);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: destroy frees memory and invalidates the handle",
                        "[conformance]", kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 2, 32);
    const std::size_t total = cache.total_blocks();
    REQUIRE(cache.available_blocks() == total);

    seq_id s = *cache.create();
    for (std::size_t t = 0; t < 20; ++t) {
        append_token(cache, s, 7, t);
    }
    REQUIRE(cache.available_blocks() < total);
    REQUIRE(cache.destroy(s).has_value());
    REQUIRE(cache.available_blocks() == total);

    // The old handle is stale even if the same storage is reused.
    REQUIRE_FALSE(cache.contains(s));
    REQUIRE(cache.destroy(s).error() == cache_error::invalid_sequence);
    seq_id s2 = *cache.create();
    REQUIRE(s2 != s);
    REQUIRE_FALSE(cache.contains(s));
    REQUIRE(cache.num_tokens(s2) == 0);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: admission accounting is consistent", "[conformance]",
                        kvcache::test::all_cache_types) {
    constexpr std::size_t kSeqs = 3;
    constexpr std::size_t kTokens = 32;
    auto cache = cache_factory<TestType>::make(kShape, kSeqs, kTokens);

    // A request that can never fit is rejected by the standard admission check.
    REQUIRE(cache.blocks_needed_for_new(cache.total_blocks() * 1'000'000) >
            cache.available_blocks());

    // Each sequence is filled completely before the next is created, so caches that claim blocks
    // lazily (on append) have claimed them by the time the loop condition is checked again.
    std::vector<seq_id> seqs;
    while (cache.blocks_needed_for_new(kTokens) <= cache.available_blocks()) {
        auto s = cache.create();
        REQUIRE(s.has_value());
        for (std::size_t t = 0; t < kTokens; ++t) {
            REQUIRE(cache.can_append(*s, 1));
            append_token(cache, *s, seqs.size(), t);
        }
        seqs.push_back(*s);
    }
    REQUIRE(seqs.size() >= kSeqs);
    for (std::size_t i = 0; i < seqs.size(); ++i) {
        check_contents(cache, seqs[i], i, kTokens);
    }
    for (auto s : seqs) {
        REQUIRE(cache.destroy(s).has_value());
    }
    REQUIRE(cache.available_blocks() == cache.total_blocks());
}

TEMPLATE_LIST_TEST_CASE("kv_cache: stats account for every stored byte", "[conformance]",
                        kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 4, 64);
    REQUIRE(cache.stats().used_bytes == 0);
    REQUIRE(cache.stats().allocated_bytes == 0);

    seq_id a = *cache.create();
    seq_id b = *cache.create();
    for (std::size_t t = 0; t < 10; ++t) {
        append_token(cache, a, 1, t);
    }
    for (std::size_t t = 0; t < 3; ++t) {
        append_token(cache, b, 2, t);
    }
    const memory_stats st = cache.stats();
    REQUIRE(st.used_bytes == 13 * kShape.bytes_per_token(sizeof(float)));
    REQUIRE(st.allocated_bytes >= st.used_bytes);
    REQUIRE(st.total_bytes >= st.allocated_bytes);
    REQUIRE(st.live_sequences == 2);
    REQUIRE(st.internal_fragmentation() >= 0.0);
    REQUIRE(st.internal_fragmentation() < 1.0);

    REQUIRE(cache.destroy(a).has_value());
    REQUIRE(cache.destroy(b).has_value());
    REQUIRE(cache.stats().used_bytes == 0);
    REQUIRE(cache.stats().allocated_bytes == 0);
    REQUIRE(cache.stats().live_sequences == 0);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: randomized operations match a reference model",
                        "[conformance][randomized]", kvcache::test::all_cache_types) {
    constexpr std::size_t kMaxSeqs = 6;
    constexpr std::size_t kMaxTokens = 48;
    auto cache = cache_factory<TestType>::make(kShape, kMaxSeqs, kMaxTokens);

    struct live_seq {
        seq_id id;
        std::size_t tag;
        std::size_t len;
    };
    std::vector<live_seq> live;
    std::size_t next_tag = 0;
    std::mt19937_64 rng(12345);

    for (int step = 0; step < 4000; ++step) {
        const auto op = rng() % 10;
        // Limit by count, not by available_blocks(): a cache may claim nothing at create(), so
        // free blocks alone would let more sequences in than the factory sized the cache for.
        if (op < 2 && live.size() < kMaxSeqs) {
            auto s = cache.create();
            REQUIRE(s.has_value());
            live.push_back({*s, next_tag++, 0});
        } else if (op < 3 && !live.empty()) {
            const std::size_t i = rng() % live.size();
            check_contents(cache, live[i].id, live[i].tag, live[i].len);
            REQUIRE(cache.destroy(live[i].id).has_value());
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(i));
        } else if (!live.empty()) {
            auto& s = live[rng() % live.size()];
            if (s.len < kMaxTokens) {
                REQUIRE(cache.can_append(s.id, 1));
                append_token(cache, s.id, s.tag, s.len);
                ++s.len;
            }
        }
    }
    for (const auto& s : live) {
        check_contents(cache, s.id, s.tag, s.len);
        REQUIRE(cache.destroy(s.id).has_value());
    }
    REQUIRE(cache.available_blocks() == cache.total_blocks());
    REQUIRE(cache.stats().used_bytes == 0);
}

// Add to the includes at the top:
#include <concepts>

// ---- construction ------------------------------------------------------------------------------
// Every cache is built from a cache_config, and reports that config back unchanged.

TEMPLATE_LIST_TEST_CASE("kv_cache: constructs from a cache_config and reports it back",
                        "[conformance][construct]", kvcache::test::all_cache_types) {
    STATIC_REQUIRE(kv_cache<TestType>);
    STATIC_REQUIRE(std::constructible_from<TestType, cache_config>);

    // Take a config the factory considers valid, then build a second cache straight from it.
    const auto made = cache_factory<TestType>::make(kShape, 2, 32);
    const cache_config cfg = made.config();
    TestType fresh(cfg);

    const cache_config& got = fresh.config();
    REQUIRE(got.num_layers == cfg.num_layers);
    REQUIRE(got.num_kv_heads == cfg.num_kv_heads);
    REQUIRE(got.head_dim == cfg.head_dim);
    REQUIRE(got.tokens_per_block == cfg.tokens_per_block);
    REQUIRE(got.num_blocks == cfg.num_blocks);

    // Same config, same capacity, and it starts empty.
    REQUIRE(fresh.total_blocks() == made.total_blocks());
    REQUIRE(fresh.available_blocks() == fresh.total_blocks());
    REQUIRE(fresh.stats().used_bytes == 0);
    REQUIRE(fresh.stats().allocated_bytes == 0);
    REQUIRE(fresh.stats().live_sequences == 0);

    // And it is actually usable, not just constructible.
    seq_id s = *fresh.create();
    append_token(fresh, s, 9, 0);
    check_contents(fresh, s, 9, 1);
}

// ---- multi-row append --------------------------------------------------------------------------
// append(s, layer, k, v) accepts n rows (n * kv_dim() elements) and is all-or-nothing.

TEMPLATE_LIST_TEST_CASE("kv_cache: multi-row appends prefill and compose with single-row appends",
                        "[conformance][append]", kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 2, 64);
    seq_id s = *cache.create();

    append_tokens(cache, s, 3, 0, 20);  // prefill: 20 tokens, one append per layer
    check_contents(cache, s, 3, 20);

    append_tokens(cache, s, 3, 20, 5);  // a second chunk continues after the first
    check_contents(cache, s, 3, 25);

    append_token(cache, s, 3, 25);  // then ordinary one-token decode
    check_contents(cache, s, 3, 26);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: an append that does not fit fails and changes nothing",
                        "[conformance][append]", kvcache::test::all_cache_types) {
    constexpr std::size_t kTokens = 16;
    constexpr std::size_t kStored = 10;
    auto cache = cache_factory<TestType>::make(kShape, 1, kTokens);
    seq_id s = *cache.create();
    append_tokens(cache, s, 4, 0, kStored);

    // Smallest n the cache refuses. Start from where the limit is if the cache holds exactly
    // kTokens; a cache that rounds up to whole blocks may have a little more room.
    std::size_t n = kTokens - kStored + 1;
    while (cache.can_append(s, n) && n < 4 * kTokens) {
        ++n;
    }
    REQUIRE_FALSE(cache.can_append(s, n));
    // n - 1 rows still fit, so a cache that wrote rows until it ran out of room would write
    // some of them. Needs n > 1, otherwise there is no room to partially fill.
    REQUIRE(n > 1);

    // Which error is reported is cache-specific (sequence_full, out_of_blocks), so only check
    // that it fails.
    const auto k = rows(4, kStored, n, 0, 0);
    const auto v = rows(4, kStored, n, 0, 1);
    REQUIRE_FALSE(cache.append(s, 0, std::span<const float>(k), std::span<const float>(v))
                      .has_value());
    check_contents(cache, s, 4, kStored);  // nothing partially written

    append_tokens(cache, s, 4, kStored, n - 1);  // the room really was there
    check_contents(cache, s, 4, kStored + n - 1);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: a multi-row append cannot put a layer ahead of the one before",
                        "[conformance][append]", kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 2, 64);
    seq_id s = *cache.create();

    const auto k0 = rows(5, 0, 2, 0, 0);
    const auto v0 = rows(5, 0, 2, 0, 1);
    REQUIRE(cache.append(s, 0, std::span<const float>(k0), std::span<const float>(v0))
                .has_value());

    // Layer 1 would hold 3 rows while layer 0 holds 2: rejected as a whole.
    const auto k1 = rows(5, 0, 3, 1, 0);
    const auto v1 = rows(5, 0, 3, 1, 1);
    REQUIRE(cache.append(s, 1, std::span<const float>(k1), std::span<const float>(v1)).error() ==
            cache_error::layer_order);
    REQUIRE(std::ranges::size(cache.keys(s, 1)) == 0);

    // Catching up exactly is fine.
    const auto k1_ok = rows(5, 0, 2, 1, 0);
    const auto v1_ok = rows(5, 0, 2, 1, 1);
    REQUIRE(cache.append(s, 1, std::span<const float>(k1_ok), std::span<const float>(v1_ok))
                .has_value());
    REQUIRE(std::ranges::size(cache.keys(s, 1)) == 2);
}

TEMPLATE_LIST_TEST_CASE("kv_cache: appending zero rows succeeds and changes nothing",
                        "[conformance][append]", kvcache::test::all_cache_types) {
    auto cache = cache_factory<TestType>::make(kShape, 2, 16);
    seq_id s = *cache.create();
    const std::span<const float> empty;
    REQUIRE(cache.append(s, 0, empty, empty).has_value());
    REQUIRE(std::ranges::size(cache.keys(s, 0)) == 0);
    REQUIRE(cache.num_tokens(s) == 0);
}