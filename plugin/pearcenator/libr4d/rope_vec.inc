// Pearcenator/RadianceDeepSeek41 6092f338, Windows 64-bit pitches. See ../UPSTREAM.md.
/* Prefill fast path for rope_rows_roundtrip at block 32: one thread handles 8 adjacent bf16
 * columns (one 16-byte load/store), so each gptj pair is local and a 32-column quantization group
 * is four consecutive lanes. Every element's rope and rounding arithmetic is the old kernel's, in
 * the same order; the max over 32 nonnegative finite values is bitwise independent of reduction
 * tree order (fmaxf is exact and the inputs are normalized non-NaN), so the 4-lane local max over
 * 8 values each gives the same scale bits as the old 32-lane xor tree. */
template <class CH>
__global__ __launch_bounds__(256) void rope_rt_vec_kernel(uint16_t* x, long long xp, int n, long long rows,
                                                          FzRope r, int fmt, int sc) {
    if (CH::on) r4d_chain_wait();
    const long long tid = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long col0 = tid * 8;
    const bool in = col0 < n;
    const int hh = (int)(col0 / r.hd), d0 = (int)(col0 - (long long)hh * r.hd - r.off);
    const bool rot = in && d0 >= 0 && d0 < 2 * r.half;
    // One row per workgroup keeps 64- and 128-row passes distributed over the card.
    for (long long m = blockIdx.y; m < rows; m += gridDim.y) {
        uint16_t* row = x + m * xp;
        const long long p = r.pos[m * r.ps];
        if (in) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row + col0);
            const uint16_t h[8] = {
                (uint16_t)(raw.x & 0xffffu), (uint16_t)(raw.x >> 16),
                (uint16_t)(raw.y & 0xffffu), (uint16_t)(raw.y >> 16),
                (uint16_t)(raw.z & 0xffffu), (uint16_t)(raw.z >> 16),
                (uint16_t)(raw.w & 0xffffu), (uint16_t)(raw.w >> 16)};
            float v[8];
            if (rot && p >= 0 && p < r.tab_rows) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = (d0 >> 1) + j;
                    const float c = r.cs[p * r.cp + (long long)i * r.cst];
                    const float sn = r.sign * r.cs[p * r.cp + (long long)(r.half + i) * r.cst];
                    const float va = ds_bf(h[2 * j]), vb = ds_bf(h[2 * j + 1]);
                    v[2 * j] = ds_bf(ds_bf16(va * c - vb * sn));
                    v[2 * j + 1] = ds_bf(ds_bf16(va * sn + vb * c));
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = ds_bf(h[j]);
            }
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float a = fabsf(v[j]);
                a = a == a ? a : 0.0f;
                amax = j == 0 ? a : fmaxf(amax, a);
            }
            amax = fmaxf(amax, r4d_xor_lane<1>(amax));
            amax = fmaxf(amax, r4d_xor_lane<2>(amax));
            const float scale = block_scale(amax, fmt, sc);
            uint16_t o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = ds_bf16(roundtrip(v[j], scale, fmt));
            uint4 out;
            out.x = (uint32_t)o[0] | ((uint32_t)o[1] << 16);
            out.y = (uint32_t)o[2] | ((uint32_t)o[3] << 16);
            out.z = (uint32_t)o[4] | ((uint32_t)o[5] << 16);
            out.w = (uint32_t)o[6] | ((uint32_t)o[7] << 16);
            *reinterpret_cast<uint4*>(row + col0) = out;
        }
    }
    if (CH::on) r4d_chain_done();
}

bool try_rope_vec(RadStream stream, uint16_t* x, long long xp, long long n, long long rows,
                  const FzRope& r, long long block, int fmt, int sc, bool chain, int& status) {
    if (rows < 128 || block != 32 || n % 2048 || r.hd % 8 || r.off % 8 || r.half % 4 ||
        xp % 8 || (reinterpret_cast<uintptr_t>(x) & 15)) return false;
    status = R4D_CH_EMIT(chain, stream, (rope_rt_vec_kernel<CH>),
                         dim3((unsigned)(n / 2048), grid_rows(rows)), dim3(256), 0,
                         x, xp, (int)n, rows, r, fmt, sc);
    return true;
}
