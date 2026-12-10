#pragma once
// contiguous_kv_cache<Elem>: the baseline cache
//
// Each sequence reserves one fixed block of cfg.tokens_per_block tokens up front, 
// the way a naive serving engine does. The pool is allocated once at construction:
//
//   pool[block][layer][K|V][token][kv_head][head_dim]
//
// so for a given (sequence, layer) the K rows (and the V rows) are one contiguous array.
// blocks_needed_for_new(n) == 1 for any n <= tokens_per_block.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "kvcache/kv_cache.hpp"
#include "kvcache/types.hpp"
#include "kvcache/detail.hpp"

namespace kvcache {

template <class Elem = float>
class contiguous_kv_cache {
public:
    using element_type = Elem;

    explicit contiguous_kv_cache(cache_config cfg)
        : cfg_(validated(cfg)),
          max_seq_len_(cfg.tokens_per_block),
          block_stride_(cfg.num_layers * 2 * cfg.tokens_per_block * cfg.kv_dim()),
          pool_(std::make_unique_for_overwrite<Elem[]>(cfg.num_blocks * block_stride_)),
          token_counts_(cfg.num_blocks * cfg.num_layers, 0),
          blocks_(cfg.num_blocks) {

        free_list_.reserve(cfg.num_blocks);
        // Hand out block 0 first: push in reverse so pop_back() yields ascending indices.
        for (std::size_t i = cfg.num_blocks; i-- > 0;) {
            free_list_.push_back(static_cast<std::uint32_t>(i));
        }
    }

    /// Largest number of blocks of `cfg.tokens_per_block` tokens that fit in `budget_bytes`.
    [[nodiscard]] static constexpr std::size_t blocks_for_budget(const cache_config& cfg,
                                                                std::size_t budget_bytes) noexcept {
        const std::size_t block_bytes = cfg.bytes_per_block(sizeof(Elem));
        return block_bytes == 0 ? 0 : budget_bytes / block_bytes;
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
        block& b = blocks_[idx];
        b.live = true;
        std::fill_n(token_counts_.begin() + static_cast<std::ptrdiff_t>(idx * cfg_.num_layers),
                    cfg_.num_layers, std::size_t{0});
        ++live_count_;
        return encode(idx, b.incarnation);
    }

    std::expected<void, cache_error> destroy(seq_id id) {
        if (!contains(id)) {
            return std::unexpected(cache_error::invalid_sequence);
        }
        const std::uint32_t idx = index_of(id);
        block& b = blocks_[idx];
        b.live = false;
        ++b.incarnation;  // invalidates every outstanding copy of `id`
        free_list_.push_back(idx);
        --live_count_;
        return {};
    }

    /// `k_rows` and `v_rows` each hold n * kv_dim() elements, laid out [token][kv_head][head_dim].
    /// All-or-nothing: on any error, no rows written.
    [[nodiscard]] std::expected<void, cache_error> append(seq_id id, std::size_t layer,
                                                        std::span<const Elem> k_rows,
                                                        std::span<const Elem> v_rows) {
        if (!contains(id)) {
            return std::unexpected(cache_error::invalid_sequence);
        }
        const std::uint32_t idx = index_of(id);
        if (layer >= cfg_.num_layers) {
            return std::unexpected(cache_error::invalid_layer);
        }
        const std::size_t dim = cfg_.kv_dim();
        if (k_rows.size() != v_rows.size() || k_rows.size() % dim != 0) {
            return std::unexpected(cache_error::bad_shape);
        }
        const std::size_t n = k_rows.size() / dim;  // number of tokens being appended

        std::size_t& token_count = token_counts_[idx * cfg_.num_layers + layer];
        // enforces that layers must be added in order
        if (layer > 0 && token_count + n > token_counts_[idx * cfg_.num_layers + layer - 1]) {
            return std::unexpected(cache_error::layer_order);
        }
        if (token_count + n > max_seq_len_) {
            return std::unexpected(cache_error::sequence_full);
        }

        // Copy all n rows into the contiguous array
        std::ranges::copy(k_rows, key_ptr(idx, layer) + token_count * dim);
        std::ranges::copy(v_rows, value_ptr(idx, layer) + token_count * dim);
        token_count += n;
        return {};
    }

    [[nodiscard]] auto keys(seq_id id, std::size_t layer) const {
        return rows(id, layer, detail::kv_kind::key);
    }

    [[nodiscard]] auto values(seq_id id, std::size_t layer) const {
        return rows(id, layer, detail::kv_kind::value);
    }

    [[nodiscard]] std::size_t num_tokens(seq_id id) const noexcept {
        if (!contains(id)) {
            assert(false && "num_tokens(): invalid seq_id");
            return 0;
        }
        return token_counts_[index_of(id) * cfg_.num_layers + cfg_.num_layers - 1];
    }

    [[nodiscard]] bool contains(seq_id id) const noexcept {
        const std::uint32_t idx = index_of(id);
        return idx < blocks_.size() && blocks_[idx].live &&
               blocks_[idx].incarnation == incarnation_of(id);
    }

    [[nodiscard]] bool can_append(seq_id id, std::size_t n) const noexcept {
        return contains(id) && num_tokens(id) + n <= max_seq_len_;
    }

    [[nodiscard]] std::size_t blocks_needed_for_new(std::size_t n) const noexcept {
        return n <= max_seq_len_ ? 1 : total_blocks() + 1;
    }

    /// The block is reserved in full at create(), so growth never needs more blocks.
    [[nodiscard]] std::size_t blocks_needed_for_append(seq_id id, std::size_t n) const noexcept {
        return can_append(id, n) ? 0 : total_blocks() + 1;
    }

    [[nodiscard]] std::size_t available_blocks() const noexcept { return free_list_.size(); }
    [[nodiscard]] std::size_t total_blocks() const noexcept { return cfg_.num_blocks; }
    [[nodiscard]] const cache_config& config() const noexcept { return cfg_; }
    [[nodiscard]] std::size_t max_seq_len() const noexcept { return max_seq_len_; }

    [[nodiscard]] memory_stats stats() const noexcept {
        const std::size_t row_bytes = cfg_.kv_dim() * sizeof(Elem);
        const std::size_t block_bytes = cfg_.bytes_per_block(sizeof(Elem));

        std::size_t used_rows = 0;  // (token, layer) pairs written, over live sequences
        for (std::size_t i = 0; i < blocks_.size(); ++i) {
            if (!blocks_[i].live) {
                continue;
            }
            for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
                used_rows += token_counts_[i * cfg_.num_layers + l];
            }
        }

        memory_stats st;
        st.total_bytes = cfg_.num_blocks * block_bytes;
        st.allocated_bytes = live_count_ * block_bytes;
        st.used_bytes = used_rows * 2 * row_bytes;  // K and V
        st.metadata_bytes = token_counts_.capacity() * sizeof(std::size_t) +
                            blocks_.capacity() * sizeof(block) +
                            free_list_.capacity() * sizeof(std::uint32_t) + sizeof(*this);
        st.live_sequences = live_count_;
        st.total_blocks = total_blocks();
        st.free_blocks = available_blocks();
        return st;
    }

private:
    // in contiguous kv cache, each sequence has exactly one block
    struct block {
        std::uint32_t incarnation = 0;
        bool live = false;
    };

    [[nodiscard]] Elem* base_ptr(std::uint32_t idx, std::size_t layer, detail::kv_kind kind) const noexcept {
        return pool_.get() + idx * block_stride_ +
               (layer * 2 + static_cast<std::size_t>(kind)) * max_seq_len_ * cfg_.kv_dim();
    }
    [[nodiscard]] Elem* key_ptr(std::uint32_t idx, std::size_t l) const noexcept {
        return base_ptr(idx, l, detail::kv_kind::key);
    }
    [[nodiscard]] Elem* value_ptr(std::uint32_t idx, std::size_t l) const noexcept {
        return base_ptr(idx, l, detail::kv_kind::value);
    }

    [[nodiscard]] auto rows(seq_id id, std::size_t layer, detail::kv_kind kind) const {
        if (!contains(id) || layer >= cfg_.num_layers) {
            assert(false && "keys()/values(): invalid seq_id or layer");
            return detail::strided_rows<Elem>(nullptr, 0, cfg_.kv_dim());
        }
        const std::uint32_t idx = index_of(id);
        return detail::strided_rows<Elem>(base_ptr(idx, layer, kind),
                                          token_counts_[idx * cfg_.num_layers + layer],
                                          cfg_.kv_dim());
    }

    static constexpr seq_id encode(std::uint32_t index, std::uint32_t incarnation) noexcept {
        return seq_id{.value = (std::uint64_t{incarnation} << 32) | index};
    }
    static constexpr std::uint32_t index_of(seq_id id) noexcept {
        return static_cast<std::uint32_t>(id.value);          // low 32 bits
    }
    static constexpr std::uint32_t incarnation_of(seq_id id) noexcept {
        return static_cast<std::uint32_t>(id.value >> 32);    // high 32 bits
    }

    /// Runs the config's checks; used as the first member initializer
    static const cache_config& validated(const cache_config& cfg) {
        cfg.validate();
        return cfg;
    }

    cache_config cfg_;
    std::size_t max_seq_len_; // == cfg_.tokens_per_block
    std::size_t block_stride_;  // elements per block
    std::unique_ptr<Elem[]> pool_;
    std::vector<std::size_t> token_counts_;  // [block][layer] -> tokens stored
    std::vector<block> blocks_;
    std::vector<std::uint32_t> free_list_;
    std::size_t live_count_ = 0;
};

static_assert(kv_cache<contiguous_kv_cache<float>>);

}  // namespace kvcache
