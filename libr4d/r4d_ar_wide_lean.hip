// r4d_ar_wide_lean.hip: Brilliance (speed-041), the four-rank host-mailbox one-shot without the
// resend's acknowledgement round trip. r4d_ar_wide_host.hip's one-shot launcher launches this when
// BRILLIANCE_AR4_LEAN is on (r4d_ar_entry.hip); a file of its own, so that W1's and W2's code objects
// stay byte for byte what they were.
//
// What the resend (W2, r4d_arw_exchange) buys and what it costs. A one-shot pushes its message to all
// three peers, so every source's block exists three times in pinned host memory, one copy in each
// receiver's mailbox. W2 recovers a wrong copy by asking its writer to push it again, and to be there
// to answer, every writer stays in the kernel until all three readers have acknowledged its block:
// one more host round trip (the reader's ack store, the writer's poll) at the end of every launch,
// 177 times a decode step on Mistral Medium 3.5 at TP4.
//
// This kernel recovers a wrong copy from the other two copies instead. It is W1's kernel (the same
// sequence take, slots, push, check words, bounded handshake, mirror and fp32 ascending-rank fold, so
// the same output bytes) with one change in the check: when the copy in this rank's own mailbox does
// not agree with its check word, the next try reads the same source's block from another peer's
// mailbox, checked against that copy's own check word (the writer stores one per destination, all
// the same sum), and so on round the three copies. A copy that agrees is right whichever mailbox it
// came from; the mirror gets it, and the reduce reads the mirror as in W1. The fault this guards
// against (TP2-HANG-LEDGER: one 64-byte line of one push lost on its way to host memory) damages one
// copy, so the next try finds a good one. Three bad copies past the deadline end as in W1: a CHECK
// fault on record and the engine's loud stop.
//
// Why reading another peer's mailbox is safe: copy (parity, source s) in mailbox d is rewritten only
// by s, two launches later on this instance (the parity alternates). s reaches that launch only after
// every rank, this one included, has published its flag for the launch in between, which this rank
// does only after it has finished reading this one. The mailboxes are one pinned allocation each,
// mapped on every card (every writer already stores into them), read past this card's caches after
// the same system-scope acquire as the own slot.
#include "r4d.h"
#include "r4d_ar_wide_host.h"
#include "r4d_common.h"   // kR4dSumLanes, r4d_lanes_sumsq, r4d_wave_sum: the norm's partition

namespace {

// r4d_arw_handshake (r4d_ar_wide_x.h) with the spin's s_sleep chosen by SPIN: W1 sleeps 2 between
// polls of its peers' flags; SPIN polls back to back (each poll is already a host round trip), which
// a reduction of a few microseconds notices. BRILLIANCE_AR4_LEAN_SPIN=1 picks it (A.pub bit 1).
template <int WS, int NP, bool SPIN>
__device__ __forceinline__ void arw_lean_handshake(const R4DArWidePeers<int4, NP>& peers,
                                                   unsigned int* __restrict__ my_flags, int b,
                                                   int rank, unsigned int val, int drain, int acq,
                                                   int pub, unsigned int op, unsigned int slot) {
  __shared__ unsigned int s_gone, s_fv[NP], s_us[NP];
  constexpr unsigned int nbw = R4D_AR_WIDE_MAX_BLOCKS;
  const int tid = threadIdx.x;
  if (tid == 0) s_gone = 0u;
  r4d_ar_drain(drain);
  __syncthreads();
  if (tid == 0) {
    if (drain == 2) __threadfence_system();
    if (pub & 1) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
      for (int p = 0; p < NP; ++p) r4d_ar_store_sys_rlx(&peers.flags[p][(size_t)b * WS + rank], val);
    } else {
#pragma unroll
      for (int p = 0; p < NP; ++p) r4d_ar_store_sys_rel(&peers.flags[p][(size_t)b * WS + rank], val);
    }
  }
  if (tid < NP) {
    const unsigned int* f = &my_flags[(size_t)b * WS + peers.rank[tid]];
    unsigned long long z = 0, t0 = 0, dl = R4D_AR_FLAG_DEADLINE;
    bool peeked = false;
    unsigned int fv;
    while ((int)((fv = r4d_ar_load_sys_rlx(f)) - val) < 0) {
      if constexpr (!SPIN) __builtin_amdgcn_s_sleep(2);
      if ((++z & 63ull) != 0ull) continue;
      const unsigned long long now = wall_clock64();
      if (t0 == 0ull) { t0 = now; continue; }
      if (!peeked && now - t0 > R4D_AR_FAULT_PEEK) {
        peeked = true;
        if (r4d_arw_faulted(my_flags, WS, nbw)) dl = R4D_AR_FAULT_FAST;
      }
      if (now - t0 > dl) {
        s_fv[tid] = fv;
        s_us[tid] = (unsigned int)((now - t0) / 100ull);
        atomicOr(&s_gone, 1u << tid);
        break;
      }
    }
  }
  __syncthreads();
  if (tid == 0 && s_gone) {
    for (int p = 0; p < NP; ++p)
      if ((s_gone >> p) & 1u)
        (void)r4d_arw_fault_note(my_flags, WS, nbw, R4D_AR_FAULT_FLAG, op, (unsigned)b, val, slot,
                                 0u, 0u, val, s_fv[p], (unsigned long long)s_us[p] * 100ull,
                                 (unsigned)peers.rank[p], 0u);
  }
  r4d_ar_acquire(acq);
}

// The check try over the peer indices in `mask`: for each, words [start, end) of the copy `cp[p]`,
// kept in this rank's mirror of its own slot for that source (`sp[p]` + md), hashed into h[p].
__device__ __forceinline__ void arw_lean_rehash(const int4* const (&cp)[ARW_NP],
                                                const int4* const (&sp)[ARW_NP], long long md,
                                                int start, int end, unsigned int mask, bool own,
                                                unsigned int (&h)[ARW_NP]) {
  const int tid = threadIdx.x, nt = blockDim.x;
  if (mask == 7u && own) {   // the usual try: the three own copies, loaded together
    for (int k = start + tid; k < end; k += nt) {
      const int4 a0 = r4d_archk_keep(sp[0] + k, md);
      const int4 a1 = r4d_archk_keep(sp[1] + k, md);
      const int4 a2 = r4d_archk_keep(sp[2] + k, md);
      h[0] += r4d_archk_u4(a0, 4u * (unsigned)k);
      h[1] += r4d_archk_u4(a1, 4u * (unsigned)k);
      h[2] += r4d_archk_u4(a2, 4u * (unsigned)k);
    }
    return;
  }
#pragma unroll
  for (int p = 0; p < ARW_NP; ++p) {
    if (!((mask >> p) & 1u)) continue;
    int4* const m = const_cast<int4*>(r4d_archk_moved(sp[p], md));
    for (int k = start + tid; k < end; k += nt) {
      const int4 v = cp[p][k];
      if (md) m[k] = v;
      h[p] += r4d_archk_u4(v, 4u * (unsigned)k);
    }
  }
}

// r4d_arw_check (r4d_ar_wide_x.h) with the copy rotation. `c[p]` is the copy peer index p's block is
// read from: 0 this rank's own mailbox, 1 and 2 the other two receivers' (`alt`). Every failed try
// moves that source on to its next copy, so a second try already reads a different mailbox; a late
// landing in the own copy is still found when the rotation comes back to it.
template <int WS, int NP>
__device__ __forceinline__ void arw_lean_check(const ArwArgs& A, unsigned int parity, int b,
                                               unsigned int hs, unsigned int op,
                                               const int4* const (&sp)[NP], int start, int end) {
  __shared__ unsigned int s_cmask, s_copy[NP];
  constexpr unsigned int nbw = R4D_AR_WIDE_MAX_BLOCKS;
  constexpr unsigned int full = (1u << NP) - 1u;
  const unsigned int tid = threadIdx.x;
  unsigned int* const my_flags = A.my_flags;
  unsigned int mask = full;
  unsigned int tries[NP], copy[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) { tries[p] = 0u; copy[p] = 0u; }
  const unsigned long long t0 = tid == 0 ? wall_clock64() : 0ull;
  unsigned long long dl = R4D_ARCHK_DEADLINE;
  bool peeked = false;
  for (;;) {
    // Where each unchecked source's block is read from this try, and that copy's check word.
    const int4* cp[NP];
    unsigned int* ckf[NP];
    bool own = true;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      const unsigned int c = copy[p];
      if (c == 0u) {
        cp[p] = sp[p];
        ckf[p] = my_flags;
      } else {
        // The c-th other receiver of source p: peer indices other than p, in order.
        const int q = (int)c - 1 < p ? (int)c - 1 : (int)c;
        cp[p] = A.peers.scratch[q] + ((size_t)parity * WS + (unsigned)A.peers.rank[p]) *
                                         (size_t)A.slot_stride16;
        ckf[p] = A.peers.flags[q];
        own = false;
      }
    }
    unsigned int want[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) want[p] = 0u;
    if (tid == 0) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
        want[p] = ((mask >> p) & 1u)
                      ? r4d_ar_ld(r4d_arw_ck(ckf[p], WS, nbw, 0u, parity, (unsigned)b,
                                             (unsigned)A.peers.rank[p]))
                      : 0u;
    }
    unsigned int h[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) h[p] = 0u;
    arw_lean_rehash(cp, sp, A.md, start, end, mask, own, h);
    unsigned int t[NP];
    r4d_arw_bsum<NP>(h, t);
    if (tid == 0) {
      const unsigned long long now = wall_clock64(), el = now - t0;
      if (!peeked && el > R4D_AR_FAULT_PEEK) {
        peeked = true;
        if (r4d_arw_faulted(my_flags, WS, nbw)) dl = R4D_AR_FAULT_FAST;
      }
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        if (!((mask >> p) & 1u)) continue;
        const unsigned int got = t[p] + hs * R4D_ARCHK_SALT;
        if (got == want[p]) {
          mask &= ~(1u << p);
          if (tries[p]) r4d_arw_note_late(my_flags, WS, nbw, op, (unsigned)b, (unsigned)A.peers.rank[p], 1u);
        } else {
          ++tries[p];
          copy[p] = (copy[p] + 1u) % 3u;
          if (el > dl) {
            mask &= ~(1u << p);
            (void)r4d_arw_fault_note(my_flags, WS, nbw, R4D_AR_FAULT_CHECK, op, (unsigned)b, hs,
                                     parity, tries[p], got, want[p],
                                     r4d_ar_ld(my_flags + (size_t)b * WS + A.peers.rank[p]), el,
                                     (unsigned)A.peers.rank[p], 0u);
          }
        }
        s_copy[p] = copy[p];
      }
      s_cmask = mask;
    }
    __syncthreads();
    mask = s_cmask;
    if (!mask) return;
#pragma unroll
    for (int p = 0; p < NP; ++p) copy[p] = s_copy[p];
    __syncthreads();   // s_cmask and s_copy are rewritten by the next try
    /* Drop the vector caches (system scope), so the next try reads where the pushes landed. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    __builtin_amdgcn_s_sleep(2);
  }
}

// arw_oneshot_kernel (r4d_ar_wide_host.hip) step for step, with arw_lean_check for r4d_arw_check.
template <typename T, int LANES, bool INJ>
__global__ void arw_oneshot_lean_kernel(const int4* __restrict__ in4, int4* __restrict__ out4,
                                        int n16, ArwArgs A) {
  constexpr int WS = ARW_WS, NP = ARW_NP;
  constexpr unsigned int OP = R4D_AR_OP_W_ONESHOT;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  const int rank = A.rank;
  __shared__ unsigned int s_seq, s_slot;
  r4d_ar_seq_take(A.seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;

  int4* ps[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p)
    ps[p] = A.peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)A.slot_stride16;

  auto msg = [&](int k) { return in4[k]; };
  R4dArwInj ij{ -1, 0, 0, 0, 0, 0, true, 0u };
  if constexpr (INJ)
    ij = r4d_arw_inj_bcast(A.iw, b, 0u, start, end, ps[arw_inj_peer(A.iw)], arw_ctl(A), msg);
  auto put = [&](int p, int k, const int4& v) {
    if constexpr (INJ) r4d_arw_inj_put(ij, p, ps[p], k, v, msg);
    else ps[p][k] = v;
  };

  unsigned int hw = 0u;
  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      const int4 v0 = in4[k], v1 = in4[k + nt], v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        put(p, k, v0); put(p, k + nt, v1); put(p, k + 2 * nt, v2); put(p, k + 3 * nt, v3);
      }
      hw += r4d_archk_u4(v0, 4u * k) + r4d_archk_u4(v1, 4u * (k + nt)) +
            r4d_archk_u4(v2, 4u * (k + 2 * nt)) + r4d_archk_u4(v3, 4u * (k + 3 * nt));
    }
    for (; k < end; k += nt) {
      const int4 v = in4[k];
#pragma unroll
      for (int p = 0; p < NP; ++p) put(p, k, v);
      hw += r4d_archk_u4(v, 4u * k);
    }
  }
  const unsigned int hws[NP] = { hw, hw, hw };
  r4d_arw_put<WS, NP>(A.peers, b, rank, 0u, (unsigned)parity, hws, 2u * s);
  if (INJ || !(A.pub & 2))
    r4d_arw_handshake<WS, NP>(A.peers, A.my_flags, b, rank, 2u * s, A.drain, A.acq, A.pub & 1,
                              INJ ? ij.noflag : 0u, OP, 0u, (unsigned)parity);
  else
    arw_lean_handshake<WS, NP, true>(A.peers, A.my_flags, b, rank, 2u * s, A.drain, A.acq, A.pub,
                                     OP, (unsigned)parity);

  const int4* sp[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) sp[p] = arw_slot(A, parity, A.peers.rank[p]);
  arw_lean_check<WS, NP>(A, (unsigned)parity, b, 2u * s, OP, sp, start, end);

  const int4* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? in4 : r4d_archk_moved(arw_slot(A, parity, r), A.md);
  {
    int k = start + tid;
    for (; k + nt < end; k += 2 * nt) {
      out4[k]      = arw_vsum<T, LANES>(src, k);
      out4[k + nt] = arw_vsum<T, LANES>(src, k + nt);
    }
    for (; k < end; k += nt) out4[k] = arw_vsum<T, LANES>(src, k);
  }
}


// ---------------------------------------------------------------- the junction: ar_rmsnorm at four ranks
// `ar_rmsnorm` (docs/OPS.md) over the four-rank host mailbox: the lean one-shot of row b's message in
// block b, then, in the same kernel, the residual add and the RMS norm that always follow it. The
// bytes are the chain's: all_reduce (W1's fold: fp32 over the ranks in ascending order from 0, one
// rounding to bf16), then add_rmsnorm (the sum rounded to bf16 and stored into the residual, the
// sum of squares of the stored row in kR4dSumLanes' partition, y = bf16(x * rsqrt(ss / n + eps) *
// (w + wadd))), as libr4d's two-rank ar_rmsnorm_bf16 reproduces them (r4d_fused_quant.hip). The
// reduced sum is also stored back into x (the op's `x` is inout); y may alias x.
__device__ __forceinline__ float arn_bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t arn_f2bf(float f) {   // round to nearest even, as add and rmsnorm
  const uint32_t u = __float_as_uint(f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
template <uint32_t NW>
__device__ __forceinline__ float arn_block_sum(float v, float* lds) {
  v = r4d_wave_sum(v);
  const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x / 32u;
  if (lane == 0) lds[wave] = v;
  __syncthreads();
  float s = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < NW; ++w) s += lds[w];
  return s;
}

template <bool WF32, bool RES, uint32_t THR>
__global__ __launch_bounds__(THR) void arw_rmsnorm_lean_kernel(uint16_t* __restrict__ x,
                                                               uint16_t* __restrict__ res,
                                                               const void* __restrict__ wg,
                                                               uint16_t* __restrict__ y, int n,
                                                               int r_ld, int y_ld, float eps,
                                                               float wadd, ArwArgs A) {
  constexpr int WS = ARW_WS, NP = ARW_NP;
  constexpr unsigned int OP = R4D_AR_OP_W_NORM;
  const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
  const int rank = A.rank;
  __shared__ unsigned int s_seq, s_slot;
  __shared__ float lds[THR / 32u];
  r4d_ar_seq_take(A.seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;
  const int n16 = n / 8;                 // 16-byte words a row
  const int start = b * n16, end = start + n16;
  const int4* const in4 = reinterpret_cast<const int4*>(x);

  int4* ps[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p)
    ps[p] = A.peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)A.slot_stride16;
  unsigned int hw = 0u;
  for (int k = start + tid; k < end; k += nt) {
    const int4 v = in4[k];
#pragma unroll
    for (int p = 0; p < NP; ++p) ps[p][k] = v;
    hw += r4d_archk_u4(v, 4u * k);
  }
  const unsigned int hws[NP] = { hw, hw, hw };
  r4d_arw_put<WS, NP>(A.peers, b, rank, 0u, (unsigned)parity, hws, 2u * s);
  if (A.pub & 2)
    arw_lean_handshake<WS, NP, true>(A.peers, A.my_flags, b, rank, 2u * s, A.drain, A.acq, A.pub,
                                     OP, (unsigned)parity);
  else
    arw_lean_handshake<WS, NP, false>(A.peers, A.my_flags, b, rank, 2u * s, A.drain, A.acq, A.pub,
                                      OP, (unsigned)parity);
  const int4* sp[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) sp[p] = arw_slot(A, parity, A.peers.rank[p]);
  arw_lean_check<WS, NP>(A, (unsigned)parity, b, 2u * s, OP, sp, start, end);

  // The row's sources in ascending rank: this rank's own input, the peers' mirror copies.
  const uint16_t* src[WS];
#pragma unroll
  for (int r = 0; r < WS; ++r)
    src[r] = (r == rank) ? x + (size_t)b * n
                         : reinterpret_cast<const uint16_t*>(r4d_archk_moved(arw_slot(A, parity, r), A.md)) +
                               (size_t)b * n;
  uint16_t* __restrict__ xr = x + (size_t)b * n;
  uint16_t* __restrict__ rr = RES ? res + (size_t)b * r_ld : nullptr;
  const uint16_t* nr = RES ? rr : xr;
  float ss = 0.0f;
  for (int i = tid; i < n; i += (int)THR) {
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) acc += r4d_ar_to_f(reinterpret_cast<const __hip_bfloat16*>(src[r])[i]);
    __hip_bfloat16 ab;
    r4d_ar_from_f(acc, ab);
    const uint16_t a = reinterpret_cast<const uint16_t&>(ab);
    float v;
    if constexpr (RES) {
      const uint16_t h = arn_f2bf(arn_bf2f(rr[i]) + arn_bf2f(a));
      rr[i] = h;
      v = arn_bf2f(h);
    } else {
      v = arn_bf2f(a);
    }
    xr[i] = a;   // after this thread's own read of xr[i] (src[rank]); peers' words are in the mirror
    if constexpr (THR == kR4dSumLanes) ss += v * v;
    else (void)v;
  }
  if constexpr (THR != kR4dSumLanes) {
    __syncthreads();
    ss = r4d_lanes_sumsq(nr, (uint32_t)n, [](uint16_t h) { return arn_bf2f(h); });
  }
  const float rs = rsqrtf(arn_block_sum<THR / 32u>(ss, lds) / (float)n + eps);
  uint16_t* __restrict__ yr = y + (size_t)b * y_ld;
  for (int i = tid; i < n; i += (int)THR) {
    const float g = WF32 ? ((const float*)wg)[i] : arn_bf2f(((const uint16_t*)wg)[i]);
    yr[i] = arn_f2bf(arn_bf2f(nr[i]) * rs * (g + wadd));
  }
}

}  // namespace

void arw_lean_oneshot(int dtype, int nb, int nt, hipStream_t st, const int4* in4, int4* out4, int n16,
                      const ArwArgs& A) {
#define ARW_L(T, LN)                                                                              \
  do {                                                                                            \
    if (A.iw) arw_oneshot_lean_kernel<T, LN, true><<<nb, nt, 0, st>>>(in4, out4, n16, A);         \
    else arw_oneshot_lean_kernel<T, LN, false><<<nb, nt, 0, st>>>(in4, out4, n16, A);             \
  } while (0)
  if (dtype == 0) ARW_L(__hip_bfloat16, 8);
  else if (dtype == 1) ARW_L(__half, 8);
  else ARW_L(float, 4);
#undef ARW_L
}

void arw_lean_rmsnorm(int M, int thr, hipStream_t st, unsigned short* x, unsigned short* res,
                      const void* w, bool w_f32, unsigned short* y, int n, int r_ld, int y_ld,
                      float eps, float wadd, const ArwArgs& A) {
#define ARN_L(WF, RS, T)                                                                         \
  arw_rmsnorm_lean_kernel<WF, RS, T><<<M, T, 0, st>>>((uint16_t*)x, (uint16_t*)res, w,          \
                                                      (uint16_t*)y, n, r_ld, y_ld, eps, wadd, A)
#define ARN_T(WF, RS)                                                                            \
  do { if (thr == 1024) ARN_L(WF, RS, 1024u); else if (thr == 512) ARN_L(WF, RS, 512u);         \
       else ARN_L(WF, RS, 256u); } while (0)
  if (w_f32) { if (res) ARN_T(true, true); else ARN_T(true, false); }
  else       { if (res) ARN_T(false, true); else ARN_T(false, false); }
#undef ARN_T
#undef ARN_L
}
