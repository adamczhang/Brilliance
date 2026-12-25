/* r4d_fp8_layout.cpp -- libr4d FP8 / I8 / HC weight layout hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fp8_layout.h. */

#include "r4d_plugin.h"
#include "r4d_fp8_frag.h"
#include "r4d_lm_row.h"
#include "r4d_hc_fp8.h"
#include "r4d_enc.h"
#include "r4d_hsimd.h"

#define RAD_FP8L_PFX    r4d
#define RAD_FP8L_UPFX   R4D
#define RAD_FP8L_IS_R4D 1

#include "../kernelcommon/rad_gpu_fp8_layout.h"

// The fwht128 head has the same row packing as plain int8. Keep a distinct tag
// so no M band can silently skip the activation transform. Never modify the
// container encoding shared by other declarations or ranks.
static bool rotated_lm(const RadEncoding* enc, RadEncoding& plain) {
    if (!i8_codes(enc, "fwht128")) return false;
    plain = *enc;
    plain.transform[0] = 0;
    return true;
}

extern "C" int r4d_rad_layout_i8h_logits(const RadParam* p, int np, int op, const RadEncoding* enc,
        const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    RadEncoding plain{};
    if (!rotated_lm(enc, plain)) return RAD_E_DTYPE;
    const int rc = r4d_rad_layout_i8_logits(p, np, op, &plain, sel, pl, n, out);
    if (rc == RAD_OK) out->tag = "r4d.i8lm.fwht128";
    return rc;
}

extern "C" int r4d_rad_relayout_i8h_logits(const RadParam* p, int np, int op, const RadEncoding* enc,
        const int* sel, const RadTensor* pl, int n, void* dst, int64_t bytes) {
    RadEncoding plain{};
    if (!rotated_lm(enc, plain)) return RAD_E_DTYPE;
    return r4d_rad_relayout_i8_logits(p, np, op, &plain, sel, pl, n, dst, bytes);
}

extern "C" int r4d_rad_unrelayout_i8h_logits(const RadParam* p, int np, int op, const RadEncoding* enc,
        const int* sel, const void* src, int64_t bytes, const RadTensor* pl, int n) {
    RadEncoding plain{};
    if (!rotated_lm(enc, plain)) return RAD_E_DTYPE;
    return r4d_rad_unrelayout_i8_logits(p, np, op, &plain, sel, src, bytes, pl, n);
}
