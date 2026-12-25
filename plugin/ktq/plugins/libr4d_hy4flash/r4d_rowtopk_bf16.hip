// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
// r4d_rowtopk_bf16.hip - r4d_rowtopk_bf16: exact per-row top-R of a wide bf16 matrix.
//
// Purpose: a quantised draft head produces coarse logits over a vocabulary shard, and only the
// best few dozen are rescored exactly. A general top-k costs more than that saves: torch.topk over
// a 15520-wide array takes 132 us at M=64 in three kernels, and several times that over a full
// 124160-wide row.
//
// Two stages, because scanning and selecting want opposite shapes. Reading the matrix wants
// thousands of waves in flight; selection is a chain of dependent cross-lane steps (~300 cycles a
// round), too costly to run thousands of times. On a 15.9 MB matrix with a 25 us roofline:
//
//     256-thread blocks, R=32 rounds, two barriers a round     75.6 us   (chain, plus barriers)
//     one wave per chunk, R=32 rounds, no barrier              68.5 us   (chain, or too few waves)
//
// So stage 1 runs many waves with a short chain (one wave per (row, chunk), keeping the chunk's
// top-RC), and stage 2 runs one wave per row over the nch*RC survivors with the full R-round chain.
//
//   * A lane keeps its own top-PT in registers, sorted. Insertion is guarded by one compare
//     against the tail, so most elements cost one instruction; only a placing element pays the
//     branch-free shift. No LDS candidate array.
//   * A round only removes a list head: the winner is the head of exactly one lane's list, so that
//     lane shifts its own registers. Nothing is re-read per round.
//   * One wave per block, so a round is five xor-butterfly steps and no barrier.
//
// The key is one 64-bit integer, so a round is a plain max. The high 32 bits are the float's
// order-preserving image (invert all bits if negative, set the sign bit if not), the low 32 are
// ~index, so a larger key is a larger value and, on a tie, the lower column (a dense top-k's tie
// rule). The index also makes every key distinct, so a round identifies its winner by equality.
//
// PT bounds how many relevant candidates one lane's slice can hold:
//
//   * Stage 1 gives a lane every 32nd eight-column group, and PT must cover a whole vector load:
//     eight bf16 arrive at once, so PT=4 can lose a candidate to a single load (and does disagree
//     with torch.topk on smooth data). PT=8 places one load in full; beyond that a chunk would need
//     nine of its own top-RC in one of 32 slices.
//   * Stage 2's slice is not random: stage 1 writes chunk-major, so at stride 32 with RC=32 lane 0
//     receives every chunk's maximum, exactly where the row's top-R concentrates. Stage 2 therefore
//     uses PT = 32 >= R: one lane can hold the entire answer, so it is exact for any distribution.
//
// RC is the only possible approximation, and the caller's choice. A chunk hands on its top-RC, so
// the row's top-R survives unless more than RC of it falls in one chunk. RC=R is exact for any
// data; a smaller RC shortens stage 1's chain at a risk that falls fast with the chunk count (at
// R=32, RC=8 and 64 chunks it takes nine of the 32 in one sixty-fourth of the row). A caller that
// rescores exactly then loses a candidate, not correctness.
#include "r4d_emit.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_keyed.h"
#include <hip/hip_bf16.h>
#include <cstdint>

#define R4D_TOPK_WAVE  32
#define R4D_TOPK_PT2   32      // stage 2: >= R, so a lane can hold the whole answer

typedef unsigned u4v_tk __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const u4v_tk* r4d_tk_gv4;

#define R4D_TOPK_WPB 8        // independent waves per block: one chunk each, no barrier between
#define R4D_TOPK_UNROLL 4     // vector loads issued before any of them is consumed

__device__ __forceinline__ unsigned long long tk_key(unsigned short bf, unsigned idx) {
  unsigned u = (unsigned)bf << 16;
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ float tk_val(unsigned long long k) {
  unsigned u = (unsigned)(k >> 32);
  u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
  return __uint_as_float(u);
}

__device__ __forceinline__ int tk_idx(unsigned long long k) {
  return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFull));
}

// The larger of this lane's key and its partner's at lane ^ N, read through DPP or permlanex16
// (see r4d_xor_lane).
template <int N>
__device__ __forceinline__ unsigned long long tk_xor_max(unsigned long long m) {
  const unsigned long long p = r4d_xor_lane_u64<N>(m);
  return p > m ? p : m;
}

// The insert's only guard is its own key compare. A float guard against the tail's value costs
// ~18% at M=64 in stage 1 (a branch breaks the unrolled straight-line body), and it is wrong with
// NaN: the key orders a positive NaN above +inf and a negative one below -inf, while a float
// compare is false, so once a NaN is the tail every later candidate would be dropped. Every stage
// and the merge rank on the key alone, so they agree on one order.
template <int PT>
__device__ __forceinline__ void tk_insert(unsigned long long* t, unsigned long long k) {
  if (k > t[PT - 1]) {
    unsigned long long c = k;
#pragma unroll
    for (int q = 0; q < PT; q++) {
      const unsigned long long hi = t[q] > c ? t[q] : c;
      c = t[q] > c ? c : t[q];
      t[q] = hi;
    }
  }
}

// One reduction round over the wave: every lane gets the winner and its owner drops its head. No
// LDS and no barrier.
template <int PT>
__device__ __forceinline__ unsigned long long tk_round(unsigned long long* t) {
  unsigned long long m = t[0];
  m = tk_xor_max<16>(m);
  m = tk_xor_max<8>(m);
  m = tk_xor_max<4>(m);
  m = tk_xor_max<2>(m);
  m = tk_xor_max<1>(m);
  if (m && t[0] == m) {
#pragma unroll
    for (int q = 0; q < PT - 1; q++) t[q] = t[q + 1];
    t[PT - 1] = 0ull;
  }
  return m;
}

// An f32 plane (cast_row_topk) is rounded to bf16 on read via f32_to_bf16.
__device__ __forceinline__ unsigned short tk_bf(float v) { return f32_to_bf16(v); }

// The R winners of row m over its n stage-1 survivors at P, written by one wave (`lane` 0..31).
// Stage 2's kernel runs it with a wave per row; the fused stage 1 runs it in the row's last wave
// to finish (see r4d_rowtopk_stage1_body). PT is a lane's list, at least R (see the header): 32
// serves every R, and a launch for R <= 8 or R <= 16 takes the shorter list, whose insert and whose
// round's shift are that much shorter. The output is the same for any PT >= R.
//
// `off` is the first global column this rank's plane stands for, and `OP` the optional (id, value)
// pair plane an all-gather moves: eight bytes an entry, an int32 id in the first float slot, the
// layout core/sample/sampler.h holds as buf_pairs_. Both are inert at off = 0 with OP null, which
// is the single-rank launch bit for bit.
//
// An empty slot is not token `off`. A chunk that ran out of candidates leaves a zero key; OI gets
// column 0 for it, without the offset, so a pad cannot look like this rank's first real token. The
// pair plane writes -1, the sentinel the merge drops (not -INFINITY, a valid masked logit).
template <int PT>
__device__ __forceinline__ void r4d_rowtopk_stage2_row(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n, int m, int lane) {
  unsigned long long t[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) t[q] = 0ull;

  // The key decides, as in stage 1 (see tk_insert). A NaN a chunk handed on displaced a real
  // candidate, so dropping it here can leave the row short of R; the pad filling the gap is what
  // the merge reports as id -1. An empty slot's key is 0 and never places.
  // UNROLL keys are loaded before the first is placed, as in stage 1: one load a pass would put a
  // memory latency between consecutive inserts. A lane places its keys in the same order.
  const unsigned long long* p = P + (size_t)m * n;
  int i = lane;
  for (; i + (R4D_TOPK_UNROLL - 1) * R4D_TOPK_WAVE < n; i += R4D_TOPK_UNROLL * R4D_TOPK_WAVE) {
    unsigned long long k[R4D_TOPK_UNROLL];
#pragma unroll
    for (int u = 0; u < R4D_TOPK_UNROLL; u++) k[u] = p[i + u * R4D_TOPK_WAVE];
#pragma unroll
    for (int u = 0; u < R4D_TOPK_UNROLL; u++) tk_insert<PT>(t, k[u]);
  }
  for (; i < n; i += R4D_TOPK_WAVE) tk_insert<PT>(t, p[i]);

  for (int r = 0; r < R; r++) {
    const unsigned long long w = tk_round<PT>(t);
    if (lane == 0) {
      // A zero key is an empty slot, not a real column.
      const float v = w ? tk_val(w) : -INFINITY;
      OV[(size_t)m * R + r] = v;
      OI[(size_t)m * R + r] = w ? (int)tk_idx(w) + off : 0;
      if (OP) {
        float* const q = OP + ((size_t)m * R + r) * 2;
        const int id = w ? (int)tk_idx(w) + off : -1;
        __builtin_memcpy(q, &id, sizeof(int));
        q[1] = v;
      }
    }
  }
}

// Where the fused form's stage 2 writes: the outputs and the row's arrival counters.
struct R4dTopkOut {
  float* OV;
  int* OI;
  float* OP;
  unsigned* ctr;     // one a row, zero at entry and left zero (rowtopk_ctr)
  int off, R;
};

// The body; the plain kernels and their chained forms (r4d_chain.h) wrap it below. A wave past the
// chunks returns early; there is no barrier in it. XT is the plane's element: unsigned short
// (bf16) or float (rounded to bf16 as it is read, tk_bf).
//
// PT2 > 0 is the fused form: stage 2 runs in the row's last wave to finish instead of a launch of
// its own. Each wave publishes its RC candidates (fence, then one arrival on the row's counter);
// the wave that takes the last ticket resets the counter for the next launch and runs stage 2 over
// the row's NCH * RC candidates, exactly as stage 2's kernel would (the same function on the same
// keys), so the outputs are the two-launch form's bytes. The waves of a row are spread over blocks
// that share nothing, so the arrival is a wave's, not a block's: no barrier is added.
template <int PT, int PT2>
__device__ __forceinline__ void r4d_rowtopk_f32_stage1_body(
    const float* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH, const R4dTopkOut& o) {
  // WPB independent waves per block, each on its own chunk, sharing nothing. Grouping them only
  // matters because 32-thread blocks exhaust the CU's workgroup slots before its wave slots.
  const int m = blockIdx.y;
  const int c = blockIdx.x * R4D_TOPK_WPB + (int)(threadIdx.x >> 5);
  if (c >= NCH) return;
  const int lane = threadIdx.x & 31;
  const int c0 = c * CH;
  int c1 = c0 + CH;
  if (c1 > N) c1 = N;

  unsigned long long t[PT];
#pragma unroll
  for (int q = 0; q < PT; q++) t[q] = 0ull;

  const float* row = Y + (size_t)m * N;
  constexpr int NV = 2;   // 16-byte loads per group of eight f32 values
  constexpr int U = R4D_TOPK_UNROLL / NV;
  const int v0 = c0 >> 3, v1 = c1 >> 3;
  const int step = R4D_TOPK_WAVE * U;
  int v = v0 + lane;
  for (; v + step - R4D_TOPK_WAVE < v1; v += step) {
    u4v_tk p[U][NV];
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int h = 0; h < NV; h++)
        p[u][h] = *(r4d_tk_gv4)(row + (size_t)(v + u * R4D_TOPK_WAVE) * 8 + h * 4);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const unsigned base = (unsigned)((v + u * R4D_TOPK_WAVE) * 8);
#pragma unroll
      for (int e = 0; e < 8; e++)
        tk_insert<PT>(t, tk_key(tk_bf(__uint_as_float(p[u][e >> 2][e & 3])), base + e));
    }
  }
  for (; v < v1; v += R4D_TOPK_WAVE) {
    u4v_tk p[NV];
#pragma unroll
    for (int h = 0; h < NV; h++) p[h] = *(r4d_tk_gv4)(row + (size_t)v * 8 + h * 4);
    const unsigned base = (unsigned)(v * 8);
#pragma unroll
    for (int e = 0; e < 8; e++)
      tk_insert<PT>(t, tk_key(tk_bf(__uint_as_float(p[e >> 2][e & 3])), base + e));
  }
  for (int i = (v1 << 3) + lane; i < c1; i += R4D_TOPK_WAVE) {
    tk_insert<PT>(t, tk_key(tk_bf(row[i]), (unsigned)i));
  }

  unsigned long long* out = P + ((size_t)m * NCH + c) * RC;
  for (int r = 0; r < RC; r++) {
    const unsigned long long w = tk_round<PT>(t);
    if (lane == 0) out[r] = w;
  }

  if constexpr (PT2 > 0) {
    // Lane 0 wrote this wave's candidates; they are visible device-wide before its arrival.
    __threadfence();
    unsigned tk = 0;
    if (lane == 0)
      tk = __hip_atomic_fetch_add(&o.ctr[m], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    tk = (unsigned)__builtin_amdgcn_readfirstlane((int)tk);
    if (tk + 1u != (unsigned)NCH) return;
    if (lane == 0) o.ctr[m] = 0u;              // zero for the next launch (launches never overlap)
    __threadfence();                           // acquire the row's other waves' candidates
    r4d_rowtopk_stage2_row<PT2>(P, o.OV, o.OI, o.OP, o.off, o.R, NCH * RC, m, lane);
  }
}
// Stage 1 over an f32 plane, for the two-launch path (R > 16, or no counter block).
template <int PT>
__global__ __launch_bounds__(R4D_TOPK_WAVE * R4D_TOPK_WPB) void r4d_rowtopk_f32_stage1_kernel(
    const float* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
    r4d_rowtopk_f32_stage1_body<PT, 0>(Y, P, N, RC, NCH, CH, R4dTopkOut{});
}
template <int PT>
__global__ __launch_bounds__(R4D_TOPK_WAVE * R4D_TOPK_WPB) void r4dchain_rowtopk_f32_stage1(
    const float* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
    r4d_chain_wait_vec();
    r4d_rowtopk_f32_stage1_body<PT, 0>(Y, P, N, RC, NCH, CH, R4dTopkOut{});
    r4d_chain_done();
}
// The fused form: both stages in one launch (PT2 8 or 16, see rowtopk_sharded_emit).
template <int PT, int PT2>
__global__ __launch_bounds__(R4D_TOPK_WAVE * R4D_TOPK_WPB) void r4d_rowtopk_fused_kernel(
    const float* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH, R4dTopkOut o) {
    r4d_rowtopk_f32_stage1_body<PT, PT2>(Y, P, N, RC, NCH, CH, o);
}
template <int PT, int PT2>
__global__ __launch_bounds__(R4D_TOPK_WAVE * R4D_TOPK_WPB) void r4dchain_rowtopk_fused(
    const float* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH, R4dTopkOut o) {
    r4d_chain_wait_vec();
    r4d_rowtopk_f32_stage1_body<PT, PT2>(Y, P, N, RC, NCH, CH, o);
    r4d_chain_done();
}

// The plain kernel and its chained form (r4d_chain.h), a wave per row.
template <int PT>
__global__ __launch_bounds__(R4D_TOPK_WAVE) void r4d_rowtopk_stage2_kernel(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
    r4d_rowtopk_stage2_row<PT>(P, OV, OI, OP, off, R, n, (int)blockIdx.x, (int)threadIdx.x);
}
template <int PT>
__global__ __launch_bounds__(R4D_TOPK_WAVE) void r4dchain_rowtopk_stage2(
    const unsigned long long* __restrict__ P, float* __restrict__ OV, int* __restrict__ OI,
    float* __restrict__ OP, int off, int R, int n) {
    r4d_chain_wait_vec();
    r4d_rowtopk_stage2_row<PT>(P, OV, OI, OP, off, R, n, (int)blockIdx.x, (int)threadIdx.x);
    r4d_chain_done();
}

// Chunks are a multiple of eight columns so stage 1 stays on the vector load; the last one is
// clamped to N rather than padded (a padded tail would need a mask per element). The caller sizes
// `partial` from r4d_rowtopk_bf16_chunks, so the rounding lives here only.
static int rowtopk_chunk_width(int N, int NCH) {
  const int CH = ((N + NCH - 1) / NCH + 7) & ~7;
  return CH < 8 ? 8 : CH;
}

static int r4d_rowtopk_bf16_chunks(int N, int NCH) {
  const int CH = rowtopk_chunk_width(N, NCH);
  return (N + CH - 1) / CH;
}

// The fused form's arrival counters, one a row (see r4d_rowtopk_stage1_body). A block per (stream,
// output values) (r4d_keyed.h): launches that share one write the same output on one stream, so
// they are ordered and never overlap, and each leaves every counter zero. Taller launches, or no
// block, take the two-launch path, which writes the same bytes.
constexpr int kTopkMaxCtr = 8192;
static unsigned* rowtopk_ctr(RadStream stream, int64_t outv) {
  return r4d::keyed_block(r4d::Keyed::RowTopk, (const void*)stream, (const void*)outv,
                          (size_t)kTopkMaxCtr * sizeof(unsigned));
}

// The top-R over one rank's slice of a wider plane: `off` is the slice's first global column, and
// `outp` (optional, 0 for none) is the M*R (int32 id, float value) pair plane an all-gather moves
// so ranks can agree on a global top-R without gathering the plane. `f32` reads an f32 plane and
// ranks it rounded to bf16 (cast_row_topk).
//
// At R <= 16 stage 2 runs in stage 1's launch (the fused form, one launch); its list of 8 or 16
// keys fits beside stage 1's without costing stage 1 a wave a SIMD. R > 16 (a list of 32, ~140
// VGPRs) keeps its own launch.
static int rowtopk_sharded_emit(int64_t y, int64_t partial, int64_t outv, int64_t outi, int64_t outp,
                                int M, int N, int R, int RC, int NCH, int PT1, int off,
                                RadStream stream, bool chain) {
  int emit_rc = RAD_OK;
  // R <= PT2 is what makes stage 2 exact for any candidates; a real limit, so checked, not
  // clamped.
  if (M < 1 || N < 1 || N % 8 || R < 1 || R > R4D_TOPK_PT2 || RC < 1 ||
      RC > PT1 * R4D_TOPK_WAVE || NCH < 1)
    return R4D_NO(RAD_E_SHAPE);
  if (PT1 != 2 && PT1 != 4 && PT1 != 8 && PT1 != 16) return R4D_NO(RAD_E_INVAL);
  const int CH  = rowtopk_chunk_width(N, NCH);
  const int nch = (N + CH - 1) / CH;
  const dim3 g1((nch + R4D_TOPK_WPB - 1) / R4D_TOPK_WPB, M), b1(R4D_TOPK_WAVE * R4D_TOPK_WPB);

  unsigned* const ctr = (R <= 16 && M <= kTopkMaxCtr) ? rowtopk_ctr(stream, outv) : nullptr;
  if (ctr) {
    const R4dTopkOut o{ (float*)outv, (int*)outi, (float*)outp, ctr, off, R };
#define R4D_TK_F(PT, PT2) R4D_EMIT(stream, (chain ? r4dchain_rowtopk_fused<PT, PT2>                \
                                                  : r4d_rowtopk_fused_kernel<PT, PT2>),            \
                                   g1, b1, 0, (const float*)y, (unsigned long long*)partial, N,    \
                                   RC, nch, CH, o)
#define R4D_TK_FX(PT) (R <= 8 ? R4D_TK_F(PT, 8) : R4D_TK_F(PT, 16))
    switch (PT1) {
      case 2: return R4D_TK_FX(2);
      case 4: return R4D_TK_FX(4);
      case 8: return R4D_TK_FX(8);
      default: return R4D_TK_FX(16);
    }
#undef R4D_TK_FX
#undef R4D_TK_F
  }

#define R4D_TK_S1(PT) emit_rc = R4D_EMIT(                                                          \
    stream, (chain ? r4dchain_rowtopk_f32_stage1<PT> : r4d_rowtopk_f32_stage1_kernel<PT>),         \
    g1, b1, 0, (const float*)y, (unsigned long long*)partial, N, RC, nch, CH)
  switch (PT1) {
    case 2: R4D_TK_S1(2); break;
    case 4: R4D_TK_S1(4); break;
    case 8: R4D_TK_S1(8); break;
    default: R4D_TK_S1(16); break;
  }
#undef R4D_TK_S1
  if (emit_rc != RAD_OK) return emit_rc;
#define R4D_TK_S2(PT) R4D_EMIT(stream, (chain ? r4dchain_rowtopk_stage2<PT>                     \
                                               : r4d_rowtopk_stage2_kernel<PT>), dim3(M),         \
                               dim3(R4D_TOPK_WAVE), 0,                                             \
                               (const unsigned long long*)partial, (float*)outv, (int*)outi,      \
                               (float*)outp, off, R, nch * RC)
  const int rc2 = R <= 8 ? R4D_TK_S2(8) : R <= 16 ? R4D_TK_S2(16) : R4D_TK_S2(R4D_TOPK_PT2);
#undef R4D_TK_S2
  return rc2;
}

// ============================================================== the plugin ABI entry points
/* ------------------------------------------------------------------ cast_row_topk */

enum { T_X = 0, T_IDX, T_VAL, T_PAIRS };

/* Also the scratch sizer's reader, which runs at declare with no tensors and no constraint check, so
 * it repeats the row's R <= 32. */
static int topk_params(const RadArgs* a,
                       const RadTensor** x, const RadTensor** idx, const RadTensor** val,
                       long long* M, long long* N, long long* R, int* RC, int* NCH, int* PT1) {
    *x   = r4d_opt(a, T_X);
    *idx = r4d_opt(a, T_IDX);
    *val = r4d_opt(a, T_VAL);
    /* The scratch sizer runs at declare, with no tensors, through this same function. `M` and `N`
     * are declared parameters of this op for that reason (spec sec. 2.1) and serve as the fallback;
     * when the tensor is present it wins, since a band ceiling is only an upper bound. */
    if (*x) {
        if ((*x)->rank != 2 || !r4d_contig(*x)) return R4D_NO(RAD_E_STRIDE);
        *M = (*x)->shape[0];
        *N = (*x)->shape[1];
    } else {
        *M = r4d_geti_or(a, "M", 0);
        *N = r4d_geti_or(a, "N", 0);
    }
    *R = r4d_geti_or(a, "R", 0);
    if (*M < 1 || *N < 1) return R4D_NO(RAD_E_SHAPE);
    if (*N % 8) return R4D_NO(RAD_E_SHAPE);
    if (*R < 1 || *R > 32) return R4D_NO(RAD_E_SHAPE);

    R4dTopkCfg tk;
    r4d_cfg_topk(a, &tk);
    const R4dTopkCfg* c = &tk;
    *PT1 = c->pt1;
    if (*PT1 != 2 && *PT1 != 4 && *PT1 != 8 && *PT1 != 16) return R4D_NO(RAD_E_INVAL);
    *RC  = c->rc > 0 ? c->rc : (int)*R;
    if (*RC < (int)*R) return R4D_NO(RAD_E_INVAL);          /* a chunk must keep at least R */
    if (*RC > *PT1 * 32) return R4D_NO(RAD_E_SHAPE);
    /* NCH is a requested chunk count. 0 means one chunk per 2048 columns, at least one, the shape
     * the MoE router this kernel serves runs. */
    *NCH = c->nch > 0 ? c->nch : (int)((*N + 2047) / 2048);
    if (*NCH < 1) *NCH = 1;
    return RAD_OK;
}

extern "C" int64_t r4d_rad_rowtopk_scratch(const RadArgs* a) {
    const RadTensor *x, *idx, *val;
    long long M, N, R;
    int RC, NCH, PT1;
    int rc = topk_params(a, &x, &idx, &val, &M, &N, &R, &RC, &NCH, &PT1);
    if (rc != RAD_OK) return rc;
    /* The chunk width is rounded inside libr4d, so the count is asked for, not recomputed. */
    const int nch = r4d_rowtopk_bf16_chunks((int)N, NCH);
    return (int64_t)M * nch * RC * (int64_t)sizeof(unsigned long long);
}

/* cast_row_topk over an f32 plane rounded to bf16 on read (tk_bf). */
extern "C" int r4d_rad_cast_rowtopk(const RadArgs* a, RadStream stream) {
    const RadTensor *x, *idx, *val;
    long long M, N, R;
    int RC, NCH, PT1;
    int rc = topk_params(a, &x, &idx, &val, &M, &N, &R, &RC, &NCH, &PT1);
    if (rc != RAD_OK) return rc;
    if (!x || !idx || !val) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(idx) || !r4d_contig(val)) return R4D_NO(RAD_E_STRIDE);

    const int nch = r4d_rowtopk_bf16_chunks((int)N, NCH);
    const int64_t need = (int64_t)M * nch * RC * (int64_t)sizeof(unsigned long long);
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);

    const RadTensor* pairs = r4d_opt(a, T_PAIRS);
    const long long off = r4d_geti_or(a, "vocab_off", 0);
    if (off < 0) return R4D_NO(RAD_E_SHAPE);
    if (pairs) {
        if (pairs->dtype != RAD_F32 || !r4d_contig(pairs)) return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(pairs) < M * R * 2) return R4D_NO(RAD_E_SHAPE);
    }

    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return rowtopk_sharded_emit(r4d_addr(x), (int64_t)(uintptr_t)a->scratch, r4d_addr(val),
                                r4d_addr(idx), pairs ? r4d_addr(pairs) : 0,
                                (int)M, (int)N, (int)R, RC, NCH, PT1, (int)off, stream, ch);
}
