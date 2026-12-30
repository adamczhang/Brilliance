// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_gdp_early.h: the two memory trips a step for one user starts with (LEAN in nemo_gdp_anchor_v64_body).
 * First trip: the sequence's integers, the layer's weights, and the step's ROWS (input of the gate projections, q / k / v, the gate's input). Where a sequence's rows lie is known only from the integers,
 * but in a launch of one sequence, or of sequences of one length, sequence s starts at row s * seq_rows; so they are asked for there, and the integers then say whether that was right. If not, they are asked for again.
 * Second trip: the window, the accepted records, the state: what really needs the integers.
 * Every wave has the same loads in both trips, on every path. The compiler waits for a register by counting the loads asked for behind it, and where paths differ it takes the fewest: with a branch around some of
 * the loads, the sums of the gate projections waited for the state. With one number everywhere they run while the second trip is on its way.
 * Included by r4d_gdp_update_rsplit.hip, inside its namespace. */

/* the arguments of the second trip, read before the integers are waited for */
struct GdpTrip { const float* state; const uint16_t* cstate; int64_t ss0, cs0, cs1, cs2; int slots, cslots, cslen; };
__device__ __forceinline__ GdpTrip gdp_trip_args(const NemoGdpFusedKarg k, int h) {
    GdpTrip r;
    r.state = k->state + (int64_t)h * k->ss1; r.cstate = k->cstate; r.ss0 = k->ss0; r.cs0 = k->cs0; r.cs1 = k->cs1; r.cs2 = k->cs2; r.slots = k->slots; r.cslots = k->cslots; r.cslen = k->cslen;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : : "s"(r.state), "s"(r.cstate), "s"(r.ss0), "s"(r.cs0), "s"(r.cs1), "s"(r.cs2), "s"(r.slots), "s"(r.cslots), "s"(r.cslen));
#endif
    return r;
}

/* rows [b, b + nr) of the launch, CT of them asked for (the last one again where there are fewer): col = the lane's first column of the gate projections' input; waves 0 .. n: a key or the query, the others half a value */
template <int CT, int THR>
__device__ __forceinline__ void gdp_rows_ask(GdpAbIn<CT, THR>& ab, GdpQkIn<CT>& q, GdpVIn<CT, 1>& v, uint32_t& z, const NemoGdpFusedKarg k, int b, int nr, int n, int h, int w, int lane, int col) {
    const uint16_t* const x = k->in_x + (int64_t)b * k->in_xp + col;
    const int64_t xp = k->in_xp;
#pragma unroll
    for (int c = 0; c < CT; ++c) ab.x[0][c] = *(const r4d_u32x4*)(x + min(c, nr - 1) * xp);
    if (w <= n) {
        const int64_t pitch = w < n ? k->kp : k->qp;
        const uint16_t* const src = (w < n ? k->k + (int64_t)(h * n + w) * kGkd : k->q + (int64_t)h * kGkd) + lane * 4 + (int64_t)b * pitch;
#pragma unroll
        for (int t = 0; t < CT; ++t) q.tk[t] = *(const uint2*)(src + min(t, nr - 1) * pitch);
    } else {
        const int vl = min(w - (n + 1), 2 * n - 1);
        const int64_t pitch = k->vp;
        const uint16_t* const src = k->v + (int64_t)(h * n + (vl >> 1)) * 64 + (vl & 1) * 32 + lane + (int64_t)b * pitch;
#pragma unroll
        for (int t = 0; t < CT; ++t) v.tk[t] = ldg_u16(src + min(t, nr - 1) * pitch);
    }
    z = *(const uint32_t*)(k->z_gate + (int64_t)(b + min(w, nr - 1)) * k->zp + (int64_t)h * 64 + lane * 2);
}

/* the window's three rows in front of the step; ch = the lane's first channel, four of them a lane for a key or query, one (asked for four times) for a value */
template <int CT>
__device__ __forceinline__ void gdp_window_ask(GdpQkIn<CT>& q, GdpVIn<CT, 1>& v, const GdpTrip& a, int cslot, int coff, int ch, bool four) {
    const uint16_t* const cs = a.cstate + (int64_t)cslot * a.cs0 + (int64_t)ch * a.cs1 + (int64_t)coff * a.cs2;
    const int64_t up = four ? a.cs1 : 0;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) q.win[r][i] = ldg_u16(cs + i * up + r * a.cs2);
        v.old[r][0] = q.win[r][0];
    }
}
