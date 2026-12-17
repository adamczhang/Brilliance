#pragma once
#include <cstdint>
#include <string_view>

// The Windows reference gather submits one bulk request for both Engram
// planes. Keep its size cutoff and the engine's choice of owner identical.
// Compare by division so even a malformed geometry cannot overflow V * rb.
namespace brl {
inline bool bulk_plane_rows(int64_t rows, int64_t row_bytes) {
    return rows > 0 && row_bytes > 0 && rows > ((int64_t{1} << 30) - 1) / row_bytes;
}

inline bool reference_prefetch(std::string_view plugin, std::string_view kernel,
                               int64_t rows, int64_t row_bytes) {
    return plugin == "libref" && kernel == "ref_embed_lookup_planes" &&
           bulk_plane_rows(rows, row_bytes);
}
}
