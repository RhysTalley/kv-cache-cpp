#pragma once
// A fake transformer that exercises a kv_cache the way a real decoder does, without weights.
//
// For each token at position `pos` of a request, and for each layer:
//   1. derive K and V deterministically from (request tag, pos, layer) and append them,
//   2. build the query from a deterministic term plus the previous layer's output,
//   3. run attention over all cached tokens of that layer.
// The final layer's output is reduced to a checksum. Because K/V depend only on (tag, pos, layer),
// the checksum of a request must be bit-identical no matter which cache stores it or how requests
// are batched: that is the synthetic stand-in for the "golden output" test.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "kvcache/attention.hpp"
#include "kvcache/kv_cache.hpp"

namespace kvbench {

struct model_shape {
    std::size_t n_layers = 6;
    std::size_t n_heads = 6;
    std::size_t n_kv_heads = 6;
    std::size_t head_dim = 48;  // defaults: stories15M

    [[nodiscard]] kvcache::attention_shape attention() const noexcept {
        return {n_heads, n_kv_heads, head_dim};
    }
    [[nodiscard]] kvcache::cache_config cache_shape(std::size_t num_blocks) const noexcept {
        return {.num_blocks = num_blocks,
                .num_layers = n_layers,
                .num_kv_heads = n_kv_heads,
                .head_dim = head_dim};
    }
};

namespace detail {
[[nodiscard]] constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
/// Uniform float in [-1, 1) from a 64-bit hash.
[[nodiscard]] constexpr float unit(std::uint64_t h) noexcept {
    return static_cast<float>(h >> 40) * (1.0f / 8388608.0f) - 1.0f;
}
}  // namespace detail

class synthetic_model {
public:
    explicit synthetic_model(model_shape shape, std::size_t max_ctx)
        : shape_(shape),
          k_(shape.n_kv_heads * shape.head_dim),
          v_(k_.size()),
          q_(shape.n_heads * shape.head_dim),
          x_(q_.size()),
          scratch_(max_ctx) {}

    [[nodiscard]] const model_shape& shape() const noexcept { return shape_; }

    /// Process the token at position `pos` of the request tagged `tag` (stored in `seq`).
    /// Returns a checksum of the final hidden state.
    template <kvcache::kv_cache Cache>
    std::expected<float, kvcache::cache_error> forward(Cache& cache, kvcache::seq_id seq,
                                                       std::uint64_t tag, std::size_t pos) {
        using Elem = typename Cache::element_type;
        static_assert(std::is_same_v<Elem, float>, "synthetic_model generates float K/V");
        if (scratch_.size() < pos + 1) {
            scratch_.resize(pos + 1);
        }
        std::ranges::fill(x_, 0.0f);

        for (std::size_t l = 0; l < shape_.n_layers; ++l) {
            const std::uint64_t base = detail::splitmix64(
                tag * 0x100000001b3ULL ^ (pos << 20) ^ (static_cast<std::uint64_t>(l) << 8));
            for (std::size_t i = 0; i < k_.size(); ++i) {
                k_[i] = detail::unit(detail::splitmix64(base + 2 * i));
                v_[i] = detail::unit(detail::splitmix64(base + 2 * i + 1));
            }
            auto r = cache.append(seq, l, std::span<const float>(k_),
                                      std::span<const float>(v_));
            if (!r) {
                return std::unexpected(r.error());
            }
            for (std::size_t i = 0; i < q_.size(); ++i) {
                q_[i] = detail::unit(detail::splitmix64(~base + i)) + 0.5f * x_[i];
            }
            const std::size_t n_ctx = pos + 1;
            kvcache::attend<float>(q_, cache.keys(seq, l), cache.values(seq, l), n_ctx,
                                   shape_.attention(), scratch_, x_);
        }

        float sum = 0.0f;
        for (float xi : x_) {
            sum += xi;
        }
        return sum;
    }

private:
    model_shape shape_;
    std::vector<float> k_, v_, q_, x_, scratch_;
};

}  // namespace kvbench
