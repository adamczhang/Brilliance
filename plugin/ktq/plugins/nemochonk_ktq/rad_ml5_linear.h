// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <arch/rad_linear.h>
#include <cstring>

namespace rad::arch {

/* LinearQ adds the scope itself. Old Windows containers may already store the
 * projection under mtp.mtp.blk.*. Prefer the canonical name, including during
 * conversion before a checkpoint mapping exists. Direct weights and expert
 * banks already handle their own scope. */
inline const char* ml5_linear_base(RadBuilder* b, Names& nm, int layer, const char* leaf) {
    const char* bare = nm.ckpt("blk.%d.%s", layer, leaf);
    const char* scoped = nm.f("%s", bare);
    if (std::strcmp(bare, scoped)) {
        RadEncoding enc{};
        if (!weight_enc(b, nm.f("%s.weight", bare), &enc) &&
             weight_enc(b, nm.f("%s.weight", scoped), &enc))
            return scoped;
    }
    return bare;
}

/* A plain int8 layer needs the unrotated input even on an IQ8R trunk. */
inline bool ml5_rotated(RadBuilder* b, Names& nm, const char* base) {
    RadEncoding enc{};
    return weight_enc(b, nm.f("%s.weight", base), &enc) &&
           (linear_is_w8h(enc) || linear_is_wnh(enc));
}

}  // namespace rad::arch
