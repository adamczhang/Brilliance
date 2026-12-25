#pragma once
#include "transport_scope.h"
#include "mm/processor.h"
#include <array>
#include <memory>
namespace rad::ds41vision {
using Scope = std::array<unsigned char, 32>;

// Preserve the shared ownership of the original item. This metadata travels
// only with requests from the HTTP handler. It never changes the plugin ABI.
struct Tag {
    std::shared_ptr<mm::Item> owner;
    Scope scope;
    void operator()(mm::Item*) noexcept { owner.reset(); }
};
inline bool muse_grid(const mm::Item& it) {
    // A single image with start/end tokens and one placeholder per merged row.
    return it.kind == mm::Kind::Image && it.types.empty() && it.row_tokens.empty() &&
           it.seg_at.size() == 1 && it.seg_at.front() == 1 && it.seg_rows > 0 &&
           it.expand.size() == static_cast<size_t>(it.seg_rows) + 2 &&
           (it.patch_dim == 1176 || it.patch_dim == 1536);
}
inline bool cache_candidate(const mm::Item& it) {
    return (it.kind == mm::Kind::Image && !it.types.empty() && it.patch_dim == 592) ||
           muse_grid(it);
}
inline void attach(std::shared_ptr<mm::Item>& image, const Scope& token) {
    if (image && cache_candidate(*image) &&
        !std::get_deleter<Tag>(image))
        image = std::shared_ptr<mm::Item>(image.get(), Tag{image, token});
}
}
