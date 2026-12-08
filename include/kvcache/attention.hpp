#pragma once
// Reference single-query attention kernel (Proposal-2 `attend`, "given").
//
// Works with K/V row ranges from *any* kv_cache. attend_paged_raw (Part A) must produce the same
// output bit for bit, which means it must perform the same floating-point operations in the same
// order. The exact order is:
//
//   for each query head h (kv head g = h / (n_heads / n_kv_heads)):
//     for t in [0, n_ctx):  score[t] = (sum_{i=0..head_dim-1} q[h][i] * k[t][g][i]) / sqrt(head_dim)
//                           (the dot product accumulates left-to-right into a float)
//     m = max_t score[t];  score[t] = exp(score[t] - m);  s = sum_t score[t] (left-to-right)
//     score[t] = score[t] / s
//     out[h][:] = 0;  for t in [0, n_ctx): out[h][i] += score[t] * v[t][g][i]
//
// Everything accumulates in float, matching llama2.c's run.c.

#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>

#include "kvcache/kv_cache.hpp"

namespace kvcache {

/// Head layout of the model the cache serves. n_heads must be a multiple of n_kv_heads (GQA).
struct attention_shape {
    std::size_t n_heads = 0;
    std::size_t n_kv_heads = 0;
    std::size_t head_dim = 0;

    [[nodiscard]] constexpr std::size_t q_dim() const noexcept { return n_heads * head_dim; }
    [[nodiscard]] constexpr std::size_t kv_dim() const noexcept { return n_kv_heads * head_dim; }
};

namespace detail {

/// Softmax in place over x, in the order documented above.
inline void softmax_inplace(std::span<float> x) noexcept {
    if (x.empty()) {
        return;
    }
    float max_val = x[0];
    for (std::size_t i = 1; i < x.size(); ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    float sum = 0.0f;
    for (float& xi : x) {
        xi = std::exp(xi - max_val);
        sum += xi;
    }
    for (float& xi : x) {
        xi /= sum;
    }
}

}  // namespace detail

/// out = softmax(q K^T / sqrt(d)) V over the first n_ctx cached tokens, per query head.
///
/// q:       n_heads * head_dim floats, [head][dim]
/// keys:    a kv_row_range (from cache.keys(seq, layer)); needs at least n_ctx rows
/// values:  a kv_row_range (from cache.values(seq, layer)); needs at least n_ctx rows
/// scratch: at least n_ctx floats (attention scores; reused per head)
/// out:     n_heads * head_dim floats, overwritten
template <class Elem, kv_row_range<Elem> K, kv_row_range<Elem> V>
void attend(std::span<const float> q, const K& keys, const V& values, std::size_t n_ctx,
            attention_shape shape, std::span<float> scratch, std::span<float> out) {
    assert(shape.n_kv_heads > 0 && shape.n_heads % shape.n_kv_heads == 0);
    assert(q.size() >= shape.q_dim() && out.size() >= shape.q_dim());
    assert(scratch.size() >= n_ctx);
    assert(std::ranges::size(keys) >= n_ctx && std::ranges::size(values) >= n_ctx);

    const std::size_t d = shape.head_dim;
    const std::size_t group = shape.n_heads / shape.n_kv_heads;
    const float sqrt_d = std::sqrt(static_cast<float>(d));
    auto k_begin = std::ranges::begin(keys);
    auto v_begin = std::ranges::begin(values);

    for (std::size_t h = 0; h < shape.n_heads; ++h) {
        const float* qh = q.data() + h * d;
        const std::size_t g_off = (h / group) * d;
        std::span<float> score = scratch.first(n_ctx);

        for (std::size_t t = 0; t < n_ctx; ++t) {
            const std::span<const Elem> krow = k_begin[static_cast<std::ptrdiff_t>(t)];
            const Elem* kh = krow.data() + g_off;
            float dot = 0.0f;
            for (std::size_t i = 0; i < d; ++i) {
                dot += qh[i] * static_cast<float>(kh[i]);
            }
            score[t] = dot / sqrt_d;
        }

        detail::softmax_inplace(score);

        float* oh = out.data() + h * d;
        for (std::size_t i = 0; i < d; ++i) {
            oh[i] = 0.0f;
        }
        for (std::size_t t = 0; t < n_ctx; ++t) {
            const std::span<const Elem> vrow = v_begin[static_cast<std::ptrdiff_t>(t)];
            const Elem* vh = vrow.data() + g_off;
            const float a = score[t];
            for (std::size_t i = 0; i < d; ++i) {
                oh[i] += a * static_cast<float>(vh[i]);
            }
        }
    }
}

}  // namespace kvcache
