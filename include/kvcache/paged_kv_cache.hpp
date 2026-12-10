#include <vector>
#include <map>
#include "kvcache/kv_cache.hpp"
#include "kvcache/types.hpp"

namespace kvcache {

template <typename Elem = float>
class paged_kv_cache {
public:
    using element_type = Elem;

    // constructor
    explicit paged_kv_cache(cache_config cfg)
        :   cfg_(validated(cfg)),
            block_stride_(cfg.num_layers * cfg.kv_dim() * max_seq_len * 2),
            pool_(std::make_unique_for_overwrite<Elem[]>(cfg.num_blocks * block_stride_)) {
        
        free_list_.reserve(cfg.num_blocks);
        for (std::size_t i = cfg.num_blocks; i-- > 0;) {
            free_list_.push_back(static_cast<std::uint32_t>(i));
        }
    }

    // delete copy
    contiguous_kv_cache(const contiguous_kv_cache&) = delete;
    contiguous_kv_cache& operator=(const contiguous_kv_cache&) = delete;
    // default move and destructor
    contiguous_kv_cache(contiguous_kv_cache&&) noexcept = default;
    contiguous_kv_cache& operator=(contiguous_kv_cache&&) noexcept = default;
    ~contiguous_kv_cache() = default;

    [[nodiscard]] std::expected<seq_id, cache_error> create() {
        // does not claim any physical blocks, just gets a new sequence handle
        seq_id sid{idx, 0};  // see comment on types.hpp: perhaps modify the seq_id type to not have second field
        sequence_table_.emplace(id, sequence{
            .block_indices = {},
            .tokens_per_layer = std::vector<std::size_t>(cfg_.num_layers, 0),
        });
        ++live_sequences_count;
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
        --live_sequences_count;
        sequence_table_.erase(it);
        return {};
    }

    [[nodiscard]] bool contains(seq_id id) const noexcept {
        return sequence_table_.contains(id);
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
        auto& num_tokens = it->second.tokens_per_layer;
        auto& block_inds = it->second.block_indices;
        // enforces that layers must be added in order
        std::size_t& layer_n_tokens = num_tokens[layer];
        if (layer > 0 && layer_n_tokens + n > num_tokens[layer - 1]) {
            return std::unexpected(cache_error::layer_order);
        }
        
        // if layer 0, may need to claim new blocks (if later layer, can fit in same block as layer 0's)
        if (layer == 0) {
            const std::size_t all_blocks = (n + layer_n_tokens) / (n_per_b) + ((n + layer_n_tokens) % n_per_b != 0); // ceil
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


private:

    struct sequence {
        std::vector<std::uint32_t> block_indices;
        std::vector<std::size_t> tokens_per_layer;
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

    /// Runs the config's checks; used as the first member initializer
    static const cache_config& validated(const cache_config& cfg) {
        cfg.validate();
        return cfg;
    }

    cache_config cfg_;
    std::size_t max_seq_len_;
    std::size_t block_stride_;  // block layout is [layer][K|V][token][kv_head][head_dim]
    std::unique_ptr<Elem[]> pool_;
    std::vector<std::uint32_t> free_list_;
    std::size_t live_sequences_count_ = 0;
    std::unordered_map<seq_id, sequence>> sequence_table_;
};

} // namespace kvcache