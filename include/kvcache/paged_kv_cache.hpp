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
        // does not claim any physical blocks, just gets a new sequence
        const sid = seq_id{idx, 0} // see comment on types.hpp: perhaps modify the seq_id type to not have second field
        sequences_.emplace(id, sequence{
            .physical_blocks = {},
            .tokens_per_layer = std::vector<std::size_t>(cfg_.num_layers, 0),
        });
        return sid;
    }

private:
    struct block {
        bool live = false;
        // later add ref count to allow seqs to reuse blocks
    } 

    struct sequence {
        std::vector<std::uint32_t> physical_blocks;
        std::vector<std::size_t> tokens_per_layer;
    };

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
    std::size_t live_blocks_count_ = 0;
    std::unordered_map<seq_id, sequence>> sequences_;
};

} // namespace kvcache