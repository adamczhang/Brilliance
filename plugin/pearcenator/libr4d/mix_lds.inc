// Pearcenator/RadianceDeepSeek41 6092f338, Windows 64-bit pitches. See ../UPSTREAM.md.
/* Prefill fast path for mhc_mix: the same waves, rows, column order and unfused adds as
 * mix_split_kernel, with the chunk's R x 1024 h values converted to float once into LDS instead of
 * every wave reloading and re-converting the same bf16 rows from global. */
template <int HC, int R, int WV, int TS, class CH>
__global__ __launch_bounds__(32 * WV) void mix_split_lds_kernel(const uint16_t* h, long long hp,
                                                                const float* fn, long long fp,
                                                                float* part, int width, int chunks,
                                                                long long rows) {
    if (CH::on) r4d_chain_wait();
    constexpr int MIX = HC * (HC + 2), S = MIX + 1, JW = (MIX + WV - 1) / WV;
    __shared__ float sh[R][kMixCols];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, chunk = blockIdx.x;
    const int c0 = chunk * kMixCols;
    const float* wr[JW];
#pragma unroll
    for (int q = 0; q < JW; ++q) {
        const int j = wave + WV * q;
        wr[q] = fn + (long long)(j < MIX ? j : 0) * fp;
    }
    for (long long g = blockIdx.y; g * R < rows; g += gridDim.y) {
        const long long r0 = g * R;
        const int nr = (int)(rows - r0 < R ? rows - r0 : R);
        constexpr int UNITS = R * (kMixCols / 8);
#pragma unroll 1
        for (int u = threadIdx.x; u < UNITS; u += 32 * WV) {
            const int r = u / (kMixCols / 8);
            const int off = (u - r * (kMixCols / 8)) * 8;
            const int col = c0 + off;
            if (r < nr && col < width) {
                const uint4 raw = *reinterpret_cast<const uint4*>(h + (r0 + r) * hp + col);
                sh[r][off + 0] = ds_bf((uint16_t)(raw.x & 0xffffu));
                sh[r][off + 1] = ds_bf((uint16_t)(raw.x >> 16));
                sh[r][off + 2] = ds_bf((uint16_t)(raw.y & 0xffffu));
                sh[r][off + 3] = ds_bf((uint16_t)(raw.y >> 16));
                sh[r][off + 4] = ds_bf((uint16_t)(raw.z & 0xffffu));
                sh[r][off + 5] = ds_bf((uint16_t)(raw.z >> 16));
                sh[r][off + 6] = ds_bf((uint16_t)(raw.w & 0xffffu));
                sh[r][off + 7] = ds_bf((uint16_t)(raw.w >> 16));
            } else {
                sh[r][off + 0] = 0.0f;
                sh[r][off + 1] = 0.0f;
                sh[r][off + 2] = 0.0f;
                sh[r][off + 3] = 0.0f;
                sh[r][off + 4] = 0.0f;
                sh[r][off + 5] = 0.0f;
                sh[r][off + 6] = 0.0f;
                sh[r][off + 7] = 0.0f;
            }
        }
        __syncthreads();
        float acc[JW + 1][R];
#pragma unroll
        for (int q = 0; q <= JW; ++q)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[q][r] = 0.0f;
        auto walk = [&](auto full, auto sq) {
            constexpr bool FULL = decltype(full)::value, SQ = decltype(sq)::value;
#pragma unroll 1
            for (int t0 = 0; t0 < kMixCols / 32; t0 += TS) {
                float v[TS][R], w[TS][JW];
#pragma unroll
                for (int u = 0; u < TS; ++u) {
                    const int col = c0 + (t0 + u) * 32 + lane;
                    const bool in = FULL || col < width;
                    const int cc = in ? col : 0;
                    const int ri = (t0 + u) * 32 + lane;
#pragma unroll
                    for (int r = 0; r < R; ++r) v[u][r] = sh[r][ri];
#pragma unroll
                    for (int q = 0; q < JW; ++q) {
                        const float x = wr[q][cc];
                        w[u][q] = in ? x : 0.0f;
                    }
                }
#pragma unroll
                for (int u = 0; u < TS; ++u) {
#pragma unroll
                    for (int q = 0; q < JW; ++q)
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[q][r] += v[u][r] * w[u][q];
                    if (SQ)
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[JW][r] += v[u][r] * v[u][r];
                }
            }
        };
        const bool full = c0 + kMixCols <= width, sq = wave == MIX % WV;
        if (full) {
            if (sq) walk(std::true_type{}, std::true_type{});
            else walk(std::true_type{}, std::false_type{});
        } else {
            if (sq) walk(std::false_type{}, std::true_type{});
            else walk(std::false_type{}, std::false_type{});
        }
#pragma unroll
        for (int q = 0; q <= JW; ++q) {
            const int j = q < JW ? wave + WV * q : MIX;
            if (q < JW ? j >= MIX : !sq) continue;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = r4d_wave_sum(acc[q][r]);
                if (!lane && r < nr) part[((r0 + r) * S + j) * chunks + chunk] = s;
            }
        }
        __syncthreads();
    }
    if (CH::on) r4d_chain_done();
}

template <int HC, int RB>
bool try_mix_lds(RadStream stream, const RadTensor& h, const RadTensor& fn, const MixOut& o,
                 long long rows, float* part, int chunks, bool chain, int& rc) {
    if constexpr (HC == 4) {
        if (rows >= 64 && o.width % kMixCols == 0 && h.stride[0] % 8 == 0 &&
            (reinterpret_cast<uintptr_t>(h.data) & 15) == 0) {
            rc = R4D_CH_EMIT(chain, stream, (mix_split_lds_kernel<HC, RB, 8, 4, CH>),
                             dim3((unsigned)chunks, grid_rows((rows + RB - 1) / RB)), dim3(256),
                             0, (const uint16_t*)h.data, h.stride[0], (const float*)fn.data,
                             fn.stride[0], part, o.width, chunks, rows);
            return true;
        }
    }
    return false;
}
