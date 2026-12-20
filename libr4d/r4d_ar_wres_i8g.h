/* r4d_ar_wres_i8g.h -- internal interface between r4d_ar_entry.hip and r4d_ar_wres_i8g.hip for
 * the two-rank exact all-reduce fused with NemoChonk's wide-residual write and 1- or 2-port
 * read + RMSNorm + width-128 FWHT + per-group int8 quantisation.
 *
 * Kept out of r4d.h so editing or adding this fused collective does not recompile libr4d's other
 * HIP translation units. */
#pragma once

#include <cstdint>

struct R4dArWresI8gArgs {
    const void* u;
    const void* u2;
    const void* wl;
    const void* rl;
    uint16_t*   s_buf;
    const void* r[2];
    const void* w[2];
    uint8_t*    q[2];
    float*      sc[2];
    uint16_t*   y[2];
    long long        sld;
    long long        wst;
    long long        rst;
    long long        rst_p[2];
    long long        qld[2];
    long long        scld[2];
    long long        yld[2];
    int         M;
    int         n;
    int         ns;
    int         nkb;
    int         wbf16;
    int         rbf16;
    int         pbf16[2];
    int         wf32;
    int         yvec[2];
    float       mf;
    float       eps;
    float       wadd;
};

extern "C" int r4d_ar_wres_write_read_had_quant_i8g(
    const R4dArWresI8gArgs* args,
    long long peer_scratch, long long my_scratch,
    long long peer_flags, long long my_flags,
    long long seq_ctrs, long long slot_stride16,
    int nblocks, int drain, int acq,
    long long stage, long long gate, long long gate_ctr,
    int ports, int group, int chain, int coded,
    long long stream);
