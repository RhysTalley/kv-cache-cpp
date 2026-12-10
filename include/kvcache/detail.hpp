#pragma once
#include <ranges>
#include <span>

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

/// Which half of a layer's cache: keys or values
enum class kv_kind : std::size_t { key = 0, value = 1 };

}  // namespace detail

} // namespace kvcache