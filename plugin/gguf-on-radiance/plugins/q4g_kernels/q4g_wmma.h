// MODIFIED for Brilliance: use the SDK declaration of RadStream directly.
/* q4g_wmma.h -- the tiled kernels' argument block, and the matrix-core (WMMA) launcher in
 * q4g_wmma.hip. */
#pragma once

#include "rad_abi.h"
#include <cstdint>

struct GgTiledArgs {
    const uint16_t* x;
    long long x_ld;
    const uint8_t* w;
    const uint8_t* const* wtab;
    long long w_ld, w_es;
    void* y;
    long long y_ld;
    const int32_t* sorted;
    const int32_t* off;
    int M, N, K;                         /* MoE: M is T, the output rows */
    int n_expert, top_k, a_sorted, AR, x_al, tab_bytes;
};

/* True when q4g_launch_wm has a kernel for type `ty` at this width. `x` must be 16-byte aligned.
 * Q4G_NO_WMMA=1 in the environment turns the matrix-core rows off. */
bool q4g_wm_ok(int ty, int K);
int q4g_launch_wm(RadStream s, int ty, bool moe, bool f32out, const GgTiledArgs& A);
