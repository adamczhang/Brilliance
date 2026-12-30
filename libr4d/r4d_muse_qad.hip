// Muse QAD256 vocabulary edges. The rank's U8 rows stay packed throughout
// lookup and projection. Neither operation needs scratch or a host readback.
#include "r4d_muse_qad.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include <type_traits>

namespace r4d_muse_qad {
namespace {

constexpr int groups = cols / group;
constexpr int waves = 4;
static_assert(group == R4D_WAVE * 8 && groups <= R4D_WAVE);
static_assert(row_bytes % 4 == 0);

// Carry the two FP16 bit patterns in one register for a wave broadcast.
__device__ __forceinline__ uint32_t params(const uint8_t* row, int g) {
    const uint16_t* scales = (const uint16_t*)(row + code_bytes);
    return (uint32_t)scales[g] | ((uint32_t)scales[groups + g] << 16);
}

// One lane owns eight columns, in increasing order from the low nibble.
// Widen both halves before adding the fractional offset. Round only once.
__device__ __forceinline__ r4d_u32x4 decode8(uint32_t codes, uint32_t p, float mult) {
    const float scale = (float)__builtin_bit_cast(_Float16, (uint16_t)p);
    const float offset = (float)__builtin_bit_cast(_Float16, (uint16_t)(p >> 16));
    r4d_u32x4 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pair = codes >> (8 * i);
        const float lo = ((float)(pair & 15u) + offset) * scale;
        const float hi = ((float)((pair >> 4) & 15u) + offset) * scale;
        out[i] = bf16x2_rne_nan(lo * mult, hi * mult);
    }
    return out;
}

// A wave per group, so even a single lookup spreads over multiple blocks.
__global__ void gather(const int32_t* ids, const uint8_t* w, uint16_t* out,
                       int m, int vocab, int offset, long long ld, float mult) {
    const int g = blockIdx.x;
    const int word = g * R4D_WAVE + threadIdx.x;
    for (unsigned t = blockIdx.y; t < (unsigned)m; t += gridDim.y) {
        const int32_t id = ids[t];
        r4d_u32x4 v{};
        if (id >= offset && id < offset + vocab) {
            const uint8_t* row = w + (id - offset) * row_bytes;
            v = decode8(((const uint32_t*)row)[word], params(row, g), mult);
        }
        __builtin_memcpy(out + t * ld + word * 8, &v, sizeof v);
    }
}

// Each wave streams one vocabulary row. The first 26 lanes fetch the two
// metadata planes once. Each step then reads 128 consecutive bytes of codes
// and reuses the decoded weights for every token in a verification tile.
template<int Tile>
__global__ void project(const uint16_t* x, const uint8_t* w, float* y,
                        int m, int vocab, long long xld, long long yld) {
    const int v = blockIdx.x * waves + threadIdx.x / R4D_WAVE;
    if (v >= vocab) return;
    const int lane = threadIdx.x % R4D_WAVE;
    const uint8_t* row = w + v * row_bytes;
    const uint32_t meta = lane < groups ? params(row, lane) : 0;
    for (unsigned base = blockIdx.y * Tile; base < (unsigned)m; base += gridDim.y * Tile) {
        float even[Tile]{}, odd[Tile]{};
        // Pad a partial tile by rereading its first row, dropping padded stores.
        const uint16_t* input[Tile];
#pragma unroll
        for (int t = 0; t < Tile; ++t)
            input[t] = x + (base + t < (unsigned)m ? base + t : base) * xld;

#pragma unroll 2
        for (int g = 0; g < groups; ++g) {
            const int word = g * R4D_WAVE + lane;
            const uint32_t p = (uint32_t)__builtin_amdgcn_readlane((int)meta, g);
            const r4d_u32x4 weight = decode8(((const uint32_t*)row)[word], p, 1.0f);
#pragma unroll
            for (int t = 0; t < Tile; ++t) {
                r4d_u32x4 a;
                __builtin_memcpy(&a, input[t] + word * 8, sizeof a);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    even[t] = __fmaf_rn(bf16w_lo(weight[i]), bf16w_lo(a[i]), even[t]);
                    odd[t] = __fmaf_rn(bf16w_hi(weight[i]), bf16w_hi(a[i]), odd[t]);
                }
            }
        }
        // The column order and reduction tree are independent of Tile and M.
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            const float sum = r4d_wave_sum(even[t] + odd[t]);
            if (lane == 0 && base + t < (unsigned)m) y[(base + t) * yld + v] = sum;
        }
    }
}

int check_weight(const RadArgs* a, const RadTensor* w) {
    if (w->dtype != RAD_U8) return R4D_NO(RAD_E_DTYPE);
    const long long vocab = r4d_geti_or(a, "n_vocab", 0);
    // Ctx::bind_weights keeps the declared width with the stored dtype.
    // A direct caller can pass the layout's physical shape instead. Both
    // describe the same packed rows, with a byte stride fixed by the tag.
    if (r4d_geti_or(a, "n_embd", 0) != cols || vocab < 1 || vocab > max_rows ||
        w->rank != 2 || w->shape[0] != vocab || (w->shape[1] != cols && w->shape[1] != row_bytes))
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(w->data, 4)) return R4D_NO(RAD_E_ALIGN);
    return RAD_OK;
}

// Accept a flat dense buffer or whole rows with a pitch in elements.
int check_rows(const RadTensor* t, int width, int& count, long long& ld) {
    const long long n = r4d_numel(t);
    if (n <= 0 || n % width || n / width > INT32_MAX) return R4D_NO(RAD_E_SHAPE);
    if (t->rank > 1 && t->shape[t->rank - 1] != width) return R4D_NO(RAD_E_SHAPE);
    count = (int)(n / width);
    const int bytes = t->dtype == RAD_F32 ? 4 : 2;
    if (!r4d_aligned(t->data, bytes)) return R4D_NO(RAD_E_ALIGN);
    ld = width;
    if (t->rank == 2) {
        if (width > 1 && t->stride[1] != 1) return R4D_NO(RAD_E_STRIDE);
        if (count > 1) ld = t->stride[0];
    } else if (!r4d_contig(t)) {
        return R4D_NO(RAD_E_STRIDE);
    }
    if (ld < width || ld > INT64_MAX / bytes / count) return R4D_NO(RAD_E_STRIDE);
    return RAD_OK;
}

}  // namespace
}  // namespace r4d_muse_qad

extern "C" int r4d_rad_muse_qad_embed(const RadArgs* a, RadStream s) {
    using namespace r4d_muse_qad;
    const RadTensor *ids = r4d_opt(a, 0), *w = r4d_opt(a, 1), *out = r4d_opt(a, 2);
    if (!ids || !w || !out) return R4D_NO(RAD_E_INVAL);
    if (ids->dtype != RAD_I32 || out->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    int rc = check_weight(a, w);
    if (rc != RAD_OK) return rc;
    const int vocab = (int)w->shape[0];
    const long long offset = r4d_geti_or(a, "vocab_offset", 0);
    if (offset < 0 || offset > max_rows - vocab) return R4D_NO(RAD_E_SHAPE);
    int m;
    long long ld;
    rc = check_rows(out, cols, m, ld);
    if (rc != RAD_OK) return rc;
    if (r4d_numel(ids) < m) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(ids)) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(ids->data, 4)) return R4D_NO(RAD_E_ALIGN);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    return R4D_EMIT(s, gather, dim3(groups, m < 65535 ? m : 65535), dim3(R4D_WAVE), 0,
                    (const int32_t*)ids->data, (const uint8_t*)w->data, (uint16_t*)out->data,
                    m, vocab, (int)offset, ld, mult);
}

extern "C" int r4d_rad_muse_qad_logits(const RadArgs* a, RadStream s) {
    using namespace r4d_muse_qad;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    int rc = check_weight(a, w);
    if (rc != RAD_OK) return rc;
    const int vocab = (int)w->shape[0];
    int m, capacity;
    long long xld, yld;
    rc = check_rows(x, cols, m, xld);
    if (rc != RAD_OK) return rc;
    rc = check_rows(y, vocab, capacity, yld);
    if (rc != RAD_OK) return rc;
    if (capacity < m) return R4D_NO(RAD_E_SHAPE);

    auto launch = [&](auto size) {
        constexpr int tile = decltype(size)::value;
        const int tiles = 1 + (m - 1) / tile;
        const dim3 grid((vocab + waves - 1) / waves, tiles < 65535 ? tiles : 65535);
        return R4D_EMIT(s, project<tile>, grid, dim3(waves * R4D_WAVE), 0,
                        (const uint16_t*)x->data, (const uint8_t*)w->data, (float*)y->data,
                        m, vocab, xld, yld);
    };
    if (m == 1) return launch(std::integral_constant<int, 1>{});
    if (m == 2) return launch(std::integral_constant<int, 2>{});
    if (m <= 4) return launch(std::integral_constant<int, 4>{});
    return launch(std::integral_constant<int, 8>{});
}
