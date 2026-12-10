#pragma once
// paged_kv_cache<Elem>: a sequence's blocks need not be contiguous, are assigned as needed 
//
//   pool[block][layer][K|V][token_in_block][kv_head][head_dim]
//
// Each sequence is mapped to its physical blocks. create() claims nothing;
// append() on layer 0 claims blocks as the sequence grows, and later layers write into claimed blocks.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <ranges>
#include <span>
#include <unordered_map>
#include <vector>

#include "kvcache/kv_cache.hpp"
#include "kvcache/types.hpp"
#include "kvcache/detail.hpp"

namespace kvcache {

template <typename Elem = float>
class paged_kv_cache {
public:
    using element_type = Elem;

    // constructor
    explicit paged_kv_cache(cache_config cfg)
        :   cfg_(validated(cfg)),
            block_stride_(cfg.tokens_per_block * cfg.num_layers * 2 * cfg.kv_dim()),
            pool_(std::make_unique_for_overwrite<Elem[]>(cfg.num_blocks * block_stride_)) {
        
        free_list_.reserve(cfg.num_blocks);
        for (std::size_t i = cfg.num_blocks; i-- > 0;) {
            free_list_.push_back(static_cast<std::uint32_t>(i));
        }
    }

    // delete copy
    paged_kv_cache(const paged_kv_cache&) = delete;
    paged_kv_cache& operator=(const paged_kv_cache&) = delete;
    // default move and destructor
    paged_kv_cache(paged_kv_cache&&) noexcept = default;
    paged_kv_cache& operator=(paged_kv_cache&&) noexcept = default;
    ~paged_kv_cache() = default;

    [[nodiscard]] std::expected<seq_id, cache_error> create() {
        // does not claim any physical blocks, just gets a new sequence handle
        seq_id sid{next_id_++};
        sequence_table_.emplace(sid, sequence{
            .block_indices{},
            .tokens_per_layer = std::vector<std::size_t>(cfg_.num_layers, 0),
        });
        return sid;
    }

    std::expected<void, cache_error> destroy(seq_id id) {
        const auto& it = sequence_table_.find(id);
        if (it == sequence_table_.end()) {
            return std::unexpected(cache_error::invalid_sequence);
        }
        const auto& seq_blocks = it->second.block_indices;
        for (const auto idx : seq_blocks) {
            free_list_.push_back(idx);
        }
        sequence_table_.erase(it);
        return {};
    }

    /// `k_rows` and `v_rows` each hold n * kv_dim() elements, laid out [token][kv_head][head_dim].
    /// all or nothing
    [[nodiscard]] std::expected<void, cache_error> append(seq_id id, std::size_t layer,
                                                        std::span<const Elem> k_rows,
                                                        std::span<const Elem> v_rows) {
        const std::size_t dim = cfg_.kv_dim();
        const std::size_t n_per_b = cfg_.tokens_per_block;
        const std::size_t n = k_rows.size() / dim;  // number of tokens to appended
        // validate
        const auto it = sequence_table_.find(id);
        if (it == sequence_table_.end()) {
            return std::unexpected(cache_error::invalid_sequence);
        }
        if (layer >= cfg_.num_layers) {
            return std::unexpected(cache_error::invalid_layer);
        }
        if (k_rows.size() != v_rows.size() || k_rows.size() % dim != 0) {
            return std::unexpected(cache_error::bad_shape);
        }
        auto& tok_layer = it->second.tokens_per_layer;
        auto& block_inds = it->second.block_indices;
        // enforces that layers must be added in order
        std::size_t& layer_n_tokens = tok_layer[layer];
        if (layer > 0 && layer_n_tokens + n > tok_layer[layer - 1]) {
            return std::unexpected(cache_error::layer_order);
        }
        
        // if layer 0, may need to claim new blocks (if later layer, can fit in same block as layer 0's)
        if (layer == 0) {
            const std::size_t all_blocks = ceil_blocks_needed(layer_n_tokens + n);
            const std::size_t new_blocks = (all_blocks > block_inds.size()) ? all_blocks - block_inds.size() : 0;

            if (new_blocks > free_list_.size()) {
                return std::unexpected(cache_error::out_of_blocks);
            }
            block_inds.reserve(all_blocks); // prevent throw partway in pushback
            for (std::size_t i = 0; i < new_blocks; ++i) {
                block_inds.push_back(free_list_.back());
                free_list_.pop_back();
            }
        }

        // fill. [k,v]_rows is [token][kv_dim]
        std::size_t n_copied = 0;
        while (n_copied < n) {
            const std::size_t seq_pos = layer_n_tokens + n_copied;
            const std::size_t b_offset = seq_pos % n_per_b; //  =0 for all after first block 
            const std::size_t n_to_copy = std::min(n_per_b - b_offset, n - n_copied); // =n_per_b for non first/last block
            const std::uint32_t b_idx   = block_inds[seq_pos / n_per_b];

            std::ranges::copy(k_rows.subspan(n_copied * dim, n_to_copy * dim),
                            key_ptr(b_idx, layer) + b_offset * dim);
            std::ranges::copy(v_rows.subspan(n_copied * dim, n_to_copy * dim),
                            value_ptr(b_idx, layer) + b_offset * dim);
            n_copied += n_to_copy;
        }
        layer_n_tokens += n;
        return {};
    }

    [[nodiscard]] auto keys(seq_id id, std::size_t layer) const {
        return rows(id, layer, detail::kv_kind::key);
    }

    [[nodiscard]] auto values(seq_id id, std::size_t layer) const {
        return rows(id, layer, detail::kv_kind::value);
    }

    [[nodiscard]] std::size_t num_tokens(seq_id id) const noexcept {
        const auto it = sequence_table_.find(id);
        if (it == sequence_table_.end()) {
            assert(false && "num_tokens(): invalid seq_id");
            return 0;
        }
        return it->second.tokens_per_layer[cfg_.num_layers - 1];
    }

    [[nodiscard]] bool contains(seq_id id) const noexcept {
        return sequence_table_.contains(id);
    }

    [[nodiscard]] bool can_append(seq_id id, std::size_t n) const noexcept {
        if (!contains(id)) {
            return false;
        }
        return (blocks_needed_for_append(id, n) <= free_list_.size());
    }

    [[nodiscard]] std::size_t blocks_needed_for_new(std::size_t n) const noexcept {
        return ceil_blocks_needed(n);
    }

    [[nodiscard]] std::size_t blocks_needed_for_append(seq_id id, std::size_t n) const noexcept {
        const auto it = sequence_table_.find(id);
        if (it == sequence_table_.end()) {
            assert(false && "blocks_needed_for_append(): invalid seq_id");
            return total_blocks() + 1; // sentinel for error
        }
        const std::size_t all_tokens = it->second.tokens_per_layer[cfg_.num_layers - 1] + n;
        const std::size_t all_blocks = ceil_blocks_needed(all_tokens);
        const std::size_t curr_blocks = it->second.block_indices.size();
        const std::size_t new_blocks = (all_blocks > curr_blocks) ? all_blocks - curr_blocks : 0;

        return new_blocks;
    }

    [[nodiscard]] std::size_t available_blocks() const noexcept { return free_list_.size(); }
    [[nodiscard]] std::size_t total_blocks() const noexcept { return cfg_.num_blocks; }
    [[nodiscard]] const cache_config& config() const noexcept { return cfg_; }

    [[nodiscard]] memory_stats stats() const noexcept {
        const std::size_t row_bytes = cfg_.kv_dim() * sizeof(Elem);
        const std::size_t block_bytes = cfg_.bytes_per_block(sizeof(Elem));
        std::size_t seq_table_bytes = sequence_table_.bucket_count() * sizeof(void*);
        std::size_t used_rows = 0;  // (token, layer) pairs written, over live sequences
        for (const auto& [sid, seq] : sequence_table_) {
            for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
                used_rows += seq.tokens_per_layer[l];
            }
            seq_table_bytes += sizeof(std::pair<const seq_id, sequence>)
                            + seq.block_indices.capacity() * sizeof(std::uint32_t)
                            + seq.tokens_per_layer.capacity() * sizeof(std::size_t);
        }

        memory_stats st;
        st.total_bytes = cfg_.num_blocks * block_bytes;
        st.allocated_bytes = (total_blocks() - available_blocks()) * block_bytes;
        st.used_bytes = used_rows * 2 * row_bytes;  // K and V
        
        // approximate
        st.metadata_bytes = seq_table_bytes +
                            free_list_.capacity() * sizeof(std::uint32_t) + 
                            sizeof(*this);
        
        st.live_sequences = sequence_table_.size();
        st.total_blocks = total_blocks();
        st.free_blocks = available_blocks();
        return st;
    }

private:
    struct sequence {
        std::vector<std::uint32_t> block_indices;
        std::vector<std::size_t> tokens_per_layer;
    };

    [[nodiscard]] Elem* base_ptr(std::uint32_t idx, std::size_t layer, detail::kv_kind kind) const noexcept {
        return pool_.get() + idx * block_stride_ +
               (layer * 2 + static_cast<std::size_t>(kind)) * cfg_.tokens_per_block * cfg_.kv_dim();
    }
    [[nodiscard]] Elem* key_ptr(std::uint32_t idx, std::size_t l) const noexcept {
        return base_ptr(idx, l, detail::kv_kind::key);
    }
    [[nodiscard]] Elem* value_ptr(std::uint32_t idx, std::size_t l) const noexcept {
        return base_ptr(idx, l, detail::kv_kind::value);
    }

    // views are valid only insofar as sequence, or cache, haven't been destroyed,
    // and can only get rows present in cache at time of view's creation
    [[nodiscard]] auto rows(seq_id id, std::size_t layer, detail::kv_kind kind) const {
        const auto it = sequence_table_.find(id);
        const bool valid = (it != sequence_table_.end() && layer < cfg_.num_layers);
        assert(valid && "keys()/values(): invalid seq_id or layer");

        static const std::vector<std::uint32_t> no_blocks; // in case of invalid input
        const std::vector<std::uint32_t>* b_indices = valid ? &it->second.block_indices : &no_blocks;
        const std::size_t n = valid ? it->second.tokens_per_layer[layer] : 0;
        const std::size_t n_per_b = cfg_.tokens_per_block;
        const std::size_t dim = cfg_.kv_dim();

        return std::views::iota(std::size_t{0}, n) |
            std::views::transform([this, b_indices, layer, kind, n_per_b, dim](std::size_t token) {
                const std::size_t logical_idx = token / n_per_b;
                const std::size_t b_offset = (token % n_per_b) * dim;
                const Elem* row = base_ptr((*b_indices)[logical_idx], layer, kind) + b_offset;
                return std::span<const Elem>(row, dim);
            });
    }

    [[nodiscard]] std::size_t ceil_blocks_needed(std::size_t n) const noexcept {
        return n / (cfg_.tokens_per_block) + (n % cfg_.tokens_per_block != 0);
    }

    /// Runs the config's checks; used as the first member initializer
    static const cache_config& validated(const cache_config& cfg) {
        cfg.validate();
        return cfg;
    }

    cache_config cfg_;
    std::uint64_t next_id_ = 0;
    std::size_t block_stride_;  // block layout is [layer][K|V][token][kv_head][head_dim]
    std::unique_ptr<Elem[]> pool_;
    std::vector<std::uint32_t> free_list_;
    std::unordered_map<seq_id, sequence> sequence_table_;
};

static_assert(kv_cache<paged_kv_cache<float>>);

} // namespace kvcache