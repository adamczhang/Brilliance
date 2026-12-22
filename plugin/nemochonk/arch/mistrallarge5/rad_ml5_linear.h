/* rad_ml5_linear.h -- the name a NemoChonk linear is declared under (Brilliance's own header).
 *
 * LinearQ adds the Names scope to the stem it is given. This plugin used to pass stems that already
 * carried it, so under the MTP head's `mtp` scope its containers store eight linears as
 * `mtp.mtp.blk.N.*`; stock Radiance 2.11.0 passes bare stems and stores `mtp.blk.N.*`. */
#ifndef RAD_ML5_LINEAR_H
#define RAD_ML5_LINEAR_H

#include <arch/rad_linear.h>

#include <cstring>

namespace rad {
namespace arch {

/* The stem to give LinearQ for `blk.<layer>.<leaf>`: the bare one (stock's name), or the scoped one
 * where the container holds only the doubled spelling. With no container to ask (a conversion) it is
 * the bare one. Without a scope, as in the trunk, the two are the same. The router, the norms and the
 * expert banks do not come through here: their stored names match stock's. */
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

}  // namespace arch
}  // namespace rad
#endif
