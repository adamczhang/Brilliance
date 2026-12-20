#pragma once
#include <cstdint>

namespace r3d_qsa_union {

constexpr int rows = 7;

// The low seven nibbles are per-query prefix lengths. OR the prefixes as
// bitsets in the spare nibble so V staging sees every slot any query needs.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t page_bits(int row, uint32_t count) {
    return (count << (4 * row)) | (((1u << count) - 1u) << 28);
}

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint32_t guard_v(uint32_t mask, int slot, uint32_t bits) {
    return (mask & (1u << (28 + slot))) ? bits : 0u;
}

}  // namespace r3d_qsa_union
