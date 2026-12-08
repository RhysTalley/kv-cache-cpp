#pragma once
// contiguous_kv_cache<Elem>: the baseline cache (Proposal-2, "given").
//
// Each sequence reserves one fixed slot of max_seq_len tokens up front, the way a naive serving
// engine does. The pool is allocated once at construction:
//
//   pool[slot][layer][K|V][token][kv_head][head_dim]
//
// so for a given (sequence, layer) the K rows (and the V rows) are one contiguous array. In
// kv_cache terms a "block" is a whole slot: total_blocks() == number of slots and
// blocks_for_new(n) == 1 for any n <= max_seq_len.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <ranges>
#include <span>
#include <vector>

#include "kvcache/kv_cache.hpp"
#include "kvcache/types.hpp"

namespace kvcache {

namespace detail {

/// Random-access view over `count` rows of width `dim` starting at `base`. Row t is a span.
template <class Elem>
[[nodiscard]] inline auto strided_rows(const Elem* base, std::size_t count, std::size_t dim) {
    return std::views::iota(std::size_t{0}, count) |
           std::views::transform([base, dim](std::size_t t) {
               return std::span<const Elem>(base + t * dim, dim);
           });
}

}  // namespace detail

template <class Elem = float>
class contiguous_kv_cache {
public:
    using element_type = Elem;

    /// `cfg.num_blocks` is the number of sequence slots; each slot holds `max_seq_len` tokens.
    contiguous_kv_cache(cache_config cfg, std::size_t max_seq_len)
        : cfg_(cfg),
          max_seq_len_(max_seq_len),
          slot_stride_(cfg.num_layers * 2 * max_seq_len * cfg.kv_dim()),
          pool_(std::make_unique_for_overwrite<Elem[]>(cfg.num_blocks * slot_stride_)),
          lens_(cfg.num_blocks * cfg.num_layers, 0),
          slots_(cfg.num_blocks) {
        assert(cfg.num_layers > 0 && cfg.kv_dim() > 0 && max_seq_len > 0);
        free_list_.reserve(cfg.num_blocks);
        // Hand out slot 0 first: push in reverse so pop_back() yields ascending indices.
        for (std::size_t i = cfg.num_blocks; i-- > 0;) {
            free_list_.push_back(static_cast<std::uint32_t>(i));
        }
    }

    /// Largest number of slots of `max_seq_len` tokens that fit in `budget_bytes`.
    [[nodiscard]] static constexpr std::size_t slots_for_budget(const cache_config& shape,
                                                                std::size_t max_seq_len,
                                                                std::size_t budget_bytes) noexcept {
        const std::size_t slot_bytes = shape.bytes_per_token(sizeof(Elem)) * max_seq_len;
        return slot_bytes == 0 ? 0 : budget_bytes / slot_bytes;
    }

    contiguous_kv_cache(const contiguous_kv_cache&) = delete;
    contiguous_kv_cache& operator=(const contiguous_kv_cache&) = delete;
    contiguous_kv_cache(contiguous_kv_cache&&) noexcept = default;
    contiguous_kv_cache& operator=(contiguous_kv_cache&&) noexcept = default;
    ~contiguous_kv_cache() = default;

    // ---- kv_cache ------------------------------------------------------------------------

    [[nodiscard]] std::expected<seq_id, cache_error> create() {
        if (free_list_.empty()) {
            return std::unexpected(cache_error::out_of_blocks);
        }
        const std::uint32_t idx = free_list_.back();
        free_list_.pop_back();
        slot& s = slots_[idx];
        s.live = true;
        std::fill_n(lens_.begin() + static_cast<std::ptrdiff_t>(idx * cfg_.num_layers),
                    cfg_.num_layers, std::size_t{0});
        ++live_count_;
        return seq_id{idx, s.generation};
    }

    std::expected<void, cache_error> release(seq_id id) {
        if (!contains(id)) {
            return std::unexpected(cache_error::invalid_sequence);
        }
        slot& s = slots_[id.index];
        s.live = false;
        ++s.generation;  // invalidates every outstanding copy of `id`
        free_list_.push_back(id.index);
        --live_count_;
        return {};
    }

    [[nodiscard]] std::expected<void, cache_error> append(seq_id id, std::size_t layer,
                                                          std::span<const Elem> k,
                                                          std::span<const Elem> v) {
        if (!contains(id)) {
            return std::unexpected(cache_error::invalid_sequence);
        }
        if (layer >= cfg_.num_layers) {
            return std::unexpected(cache_error::invalid_layer);
        }
        const std::size_t dim = cfg_.kv_dim();
        if (k.size() != dim || v.size() != dim) {
            return std::unexpected(cache_error::bad_shape);
        }
        std::size_t& len = lens_[id.index * cfg_.num_layers + layer];
        if (layer > 0 && len >= lens_[id.index * cfg_.num_layers + layer - 1]) {
            return std::unexpected(cache_error::layer_order);
        }
        if (len >= max_seq_len_) {
            return std::unexpected(cache_error::sequence_full);
        }
        std::ranges::copy(k, key_ptr(id.index, layer) + len * dim);
        std::ranges::copy(v, value_ptr(id.index, layer) + len * dim);
        ++len;
        return {};
    }

    [[nodiscard]] auto keys(seq_id id, std::size_t layer) const {
        return rows(id, layer, /*kind=*/0);
    }

    [[nodiscard]] auto values(seq_id id, std::size_t layer) const {
        return rows(id, layer, /*kind=*/1);
    }

    [[nodiscard]] std::size_t size(seq_id id) const noexcept {
        if (!contains(id)) {
            assert(false && "size(): invalid seq_id");
            return 0;
        }
        return lens_[id.index * cfg_.num_layers + cfg_.num_layers - 1];
    }

    [[nodiscard]] bool contains(seq_id id) const noexcept {
        return id.index < slots_.size() && slots_[id.index].live &&
               slots_[id.index].generation == id.generation;
    }

    [[nodiscard]] bool can_append(seq_id id, std::size_t n) const noexcept {
        return contains(id) && size(id) + n <= max_seq_len_;
    }

    [[nodiscard]] std::size_t blocks_for_new(std::size_t n) const noexcept {
        return n <= max_seq_len_ ? 1 : total_blocks() + 1;
    }

    /// The slot is reserved in full at create(), so growth never needs more blocks.
    [[nodiscard]] std::size_t blocks_for_append(seq_id id, std::size_t n) const noexcept {
        return can_append(id, n) ? 0 : total_blocks() + 1;
    }

    [[nodiscard]] std::size_t free_blocks() const noexcept { return free_list_.size(); }
    [[nodiscard]] std::size_t total_blocks() const noexcept { return cfg_.num_blocks; }
    [[nodiscard]] const cache_config& config() const noexcept { return cfg_; }
    [[nodiscard]] std::size_t max_seq_len() const noexcept { return max_seq_len_; }

    [[nodiscard]] memory_stats stats() const noexcept {
        const std::size_t row_bytes = cfg_.kv_dim() * sizeof(Elem);
        const std::size_t slot_bytes = slot_stride_ * sizeof(Elem);

        std::size_t used_rows = 0;  // (token, layer) pairs written, over live sequences
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].live) {
                continue;
            }
            for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
                used_rows += lens_[i * cfg_.num_layers + l];
            }
        }

        memory_stats st;
        st.total_bytes = cfg_.num_blocks * slot_bytes;
        st.allocated_bytes = live_count_ * slot_bytes;
        st.used_bytes = used_rows * 2 * row_bytes;  // K and V
        st.metadata_bytes = lens_.capacity() * sizeof(std::size_t) +
                            slots_.capacity() * sizeof(slot) +
                            free_list_.capacity() * sizeof(std::uint32_t) + sizeof(*this);
        st.live_sequences = live_count_;
        st.total_blocks = total_blocks();
        st.free_blocks = free_blocks();
        return st;
    }

private:
    struct slot {
        std::uint32_t generation = 0;
        bool live = false;
    };

    [[nodiscard]] Elem* base_ptr(std::uint32_t idx, std::size_t layer, int kind) const noexcept {
        return pool_.get() + idx * slot_stride_ +
               (layer * 2 + static_cast<std::size_t>(kind)) * max_seq_len_ * cfg_.kv_dim();
    }
    [[nodiscard]] Elem* key_ptr(std::uint32_t idx, std::size_t l) const noexcept {
        return base_ptr(idx, l, 0);
    }
    [[nodiscard]] Elem* value_ptr(std::uint32_t idx, std::size_t l) const noexcept {
        return base_ptr(idx, l, 1);
    }

    [[nodiscard]] auto rows(seq_id id, std::size_t layer, int kind) const {
        if (!contains(id) || layer >= cfg_.num_layers) {
            assert(false && "keys()/values(): invalid seq_id or layer");
            return detail::strided_rows<Elem>(nullptr, 0, cfg_.kv_dim());
        }
        return detail::strided_rows<Elem>(base_ptr(id.index, layer, kind),
                                          lens_[id.index * cfg_.num_layers + layer],
                                          cfg_.kv_dim());
    }

    cache_config cfg_;
    std::size_t max_seq_len_;
    std::size_t slot_stride_;  // elements per slot
    std::unique_ptr<Elem[]> pool_;
    std::vector<std::size_t> lens_;  // [slot][layer] -> tokens stored
    std::vector<slot> slots_;
    std::vector<std::uint32_t> free_list_;
    std::size_t live_count_ = 0;
};

static_assert(kv_cache<contiguous_kv_cache<float>>);

}  // namespace kvcache
