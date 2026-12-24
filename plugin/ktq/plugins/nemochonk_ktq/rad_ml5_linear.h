// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arch/rad_linear.h>

namespace rad::arch {

/* Whether `base` is stored as rotated int8. A plain int8 layer needs the unrotated input even on an
 * IQ8R trunk, so the fused producers of rotated codes are kept from feeding one. */
inline bool ml5_rotated(RadBuilder* b, Names& nm, const char* base) {
    RadEncoding enc{};
    return weight_enc(b, nm.f("%s.weight", base), &enc) &&
           (linear_is_w8h(enc) || linear_is_wnh(enc));
}

}  // namespace rad::arch
