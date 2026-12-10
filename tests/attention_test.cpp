// Tests for the reference attention kernel.

#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "kvcache/attention.hpp"
#include "tests/cache_factories.hpp"

using namespace kvcache;
using Catch::Matchers::WithinAbs;

namespace {

/// Straightforward double-precision attention over plain vectors, written independently of the
/// kernel, used as the numerical reference.
std::vector<double> naive_attention(const std::vector<float>& q,
                                    const std::vector<std::vector<float>>& k,
                                    const std::vector<std::vector<float>>& v,
                                    attention_shape shape) {
    const std::size_t d = shape.head_dim;
    const std::size_t group = shape.n_heads / shape.n_kv_heads;
    std::vector<double> out(shape.q_dim(), 0.0);
    for (std::size_t h = 0; h < shape.n_heads; ++h) {
        const std::size_t g = h / group;
        std::vector<double> s(k.size());
        double m = -1e300;
        for (std::size_t t = 0; t < k.size(); ++t) {
            double dot = 0;
            for (std::size_t i = 0; i < d; ++i) {
                dot += double{q[h * d + i]} * double{k[t][g * d + i]};
            }
            s[t] = dot / std::sqrt(static_cast<double>(d));
            m = std::max(m, s[t]);
        }
        double sum = 0;
        for (auto& x : s) {
            x = std::exp(x - m);
            sum += x;
        }
        for (std::size_t t = 0; t < k.size(); ++t) {
            for (std::size_t i = 0; i < d; ++i) {
                out[h * d + i] += (s[t] / sum) * double{v[t][g * d + i]};
            }
        }
    }
    return out;
}

}  // namespace

TEMPLATE_LIST_TEST_CASE("attend matches a double-precision reference through every cache",
                        "[attention]", kvcache::test::all_cache_types) {
    const auto [n_heads, n_kv_heads, head_dim] = GENERATE(table<std::size_t, std::size_t, std::size_t>({
        {1, 1, 8},
        {6, 6, 48},  // stories15M shape
        {8, 2, 16},  // grouped-query attention
    }));
    const std::size_t n_ctx = GENERATE(1u, 7u, 64u);
    const attention_shape shape{n_heads, n_kv_heads, head_dim};

    // Model shape only; the factory picks tokens_per_block and num_blocks for its cache.
    const cache_config model{.num_layers = 1, .num_kv_heads = n_kv_heads, .head_dim = head_dim};
    auto cache = kvcache::test::cache_factory<TestType>::make(model, 1, n_ctx);
    seq_id s = *cache.create();

    std::mt19937 rng(static_cast<unsigned>(n_ctx * 31 + n_heads));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    auto rand_vec = [&](std::size_t n) {
        std::vector<float> x(n);
        for (auto& e : x) {
            e = dist(rng);
        }
        return x;
    };

    std::vector<std::vector<float>> ks, vs;
    for (std::size_t t = 0; t < n_ctx; ++t) {
        ks.push_back(rand_vec(shape.kv_dim()));
        vs.push_back(rand_vec(shape.kv_dim()));
        REQUIRE(cache.append(s, 0, ks.back(), vs.back()).has_value());
    }
    const auto q = rand_vec(shape.q_dim());

    std::vector<float> scratch(n_ctx), out(shape.q_dim());
    attend<float>(q, cache.keys(s, 0), cache.values(s, 0), n_ctx, shape, scratch, out);

    const auto expected = naive_attention(q, ks, vs, shape);
    for (std::size_t i = 0; i < out.size(); ++i) {
        REQUIRE_THAT(out[i], WithinAbs(expected[i], 1e-4));
    }
}

TEST_CASE("attend with one token returns that token's V", "[attention]") {
    const attention_shape shape{2, 1, 4};
    cache_config cfg{.tokens_per_block = 4, .num_blocks = 1, .num_layers = 1,
                     .num_kv_heads = 1, .head_dim = 4};
    contiguous_kv_cache<float> cache(cfg);
    seq_id s = *cache.create();
    std::vector<float> k{1, 2, 3, 4}, v{5, 6, 7, 8};
    REQUIRE(cache.append(s, 0, k, v).has_value());

    std::vector<float> q(shape.q_dim(), 0.3f), scratch(1), out(shape.q_dim());
    attend<float>(q, cache.keys(s, 0), cache.values(s, 0), 1, shape, scratch, out);
    REQUIRE(out == std::vector<float>{5, 6, 7, 8, 5, 6, 7, 8});
}
