// Both vocabulary ops read the same lossless row layout. The loader's
// weight_share has already sliced all three planes at the same row boundaries.
#include "r4d_muse_qad.h"
#include "rad_plugin.h"

#include <cstring>

namespace {
using namespace r4d_muse_qad;

// The fractional offset is added before scaling. An affine zero point, a
// transform or a different plane order would give the same bytes other values.
const RadEncoding encoding = [] {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "muse_qad256");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F16, 1, group);
    rad_enc_add_plane(&e, "offset", RAD_F16, 1, group);
    return e;
}();
}  // namespace

extern "C" int r4d_rad_layout_muse_qad(const RadParam* p, int np, int operand,
        const RadEncoding* enc, const int* sel, const RadTensor* planes, int n, RadLayout* out) {
    using namespace r4d_muse_qad;
    if (operand != 1) return RAD_E_UNSUPPORTED;
    if (!out) return RAD_E_INVAL;
    if (!rad_enc_equal(enc, &encoding)) return RAD_E_DTYPE;
    if (!sel || !planes || n != 3) return RAD_E_SHAPE;
    const int64_t rows = rad_param_geti(p, np, "n_vocab", 0);
    if (rows < 1 || rows > max_rows || rad_param_geti(p, np, "n_embd", 0) != cols)
        return RAD_E_SHAPE;
    const RadParam* off = rad_param_find(p, np, "vocab_offset");
    if (off && (off->kind != RAD_P_INT || off->ival < 0 || off->ival > max_rows - rows))
        return RAD_E_SHAPE;
    for (int i = 0; i < n; ++i) {
        if (sel[i] != i) return RAD_E_SHAPE;
        const RadTensor& t = planes[i];
        if (t.dtype != enc->plane[i].dtype) return RAD_E_DTYPE;
        if (t.rank != 2 || t.shape[0] != rows || t.shape[1] != (i == 0 ? cols : cols / group) ||
            !rad_tensor_is_contiguous(&t)) return RAD_E_SHAPE;
    }
    *out = {};
    out->tag = "r4d.muse_qad256";
    out->dtype = RAD_U8;
    out->rank = 2;
    out->shape[0] = rows;
    out->shape[1] = row_bytes;
    out->align = 8;
    out->bytes = rows * row_bytes;
    return RAD_OK;
}

namespace {
// A non-null dst packs into storage. A non-null src recovers the original
// planes for the oracle. Validate every buffer before writing the first row.
int copy_rows(const RadParam* p, int np, int operand, const RadEncoding* enc, const int* sel,
              const RadTensor* planes, int n, uint8_t* dst, const uint8_t* src, int64_t bytes) {
    using namespace r4d_muse_qad;
    RadLayout layout{};
    const int rc = r4d_rad_layout_muse_qad(p, np, operand, enc, sel, planes, n, &layout);
    if (rc != RAD_OK) return rc;
    if ((!dst && !src) || bytes != layout.bytes) return RAD_E_SHAPE;
    for (int i = 0; i < n; ++i)
        if (!planes[i].data) return RAD_E_SHAPE;

    constexpr int widths[] = {code_bytes, scale_bytes, scale_bytes};
    for (int64_t r = 0; r < layout.shape[0]; ++r) {
        int64_t pos = r * row_bytes;
        for (int i = 0; i < 3; ++i) {
            auto* plane = static_cast<uint8_t*>(planes[i].data) + r * widths[i];
            if (dst) std::memcpy(dst + pos, plane, widths[i]);
            else     std::memcpy(plane, src + pos, widths[i]);
            pos += widths[i];
        }
    }
    return RAD_OK;
}
}  // namespace

extern "C" int r4d_rad_relayout_muse_qad(const RadParam* p, int np, int operand,
        const RadEncoding* enc, const int* sel, const RadTensor* planes, int n,
        void* dst, int64_t bytes) {
    return copy_rows(p, np, operand, enc, sel, planes, n, static_cast<uint8_t*>(dst), nullptr, bytes);
}

extern "C" int r4d_rad_unrelayout_muse_qad(const RadParam* p, int np, int operand,
        const RadEncoding* enc, const int* sel, const void* src, int64_t bytes,
        const RadTensor* planes, int n) {
    return copy_rows(p, np, operand, enc, sel, planes, n, nullptr, static_cast<const uint8_t*>(src), bytes);
}
