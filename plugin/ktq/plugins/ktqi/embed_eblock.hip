// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Dyluhn
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* embed_eblock.hip -- device / zero-copy pinned gather for `embed_lookup_eblock` (ktq_eblock.h).
 *
 * Each 128-thread workgroup runs 4 Wave32 warps (`4` gathered rows per workgroup). One warp
 * decodes one `engram-block-v1` row into BF16 or F32 using 3 KiB of shared LDS per warp
 * (12 KiB total per workgroup, 0 bytes of private scratch) and Wave32 ballot prefix compaction,
 * matching `embed_eblock_host_launch` bit for bit across normal, exception, and negative rows.
 * Supports ABI kernel chaining (`r4dchain`) up to 96 workgroups (384 gathered rows). */
#include <hip/hip_runtime.h>

#include "embed_eblock.h"
#include "ktq_eblock_codec.h"
#include "ktqi_chain.hip.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstring>
#include <mutex>

static_assert(sizeof(EmbedEblockCall) <= RAD_CHAIN_KARG_OFF,
              "EmbedEblockCall must fit before RAD_CHAIN_KARG_OFF");

namespace {

constexpr uint32_t kEblockChainMaxBlocks = 96u; /* 96 * 4 = 384 waves <= gfx12 resident ceiling */
constexpr int kHdrCacheSlots = 32;

struct HdrCacheEntry {
    uintptr_t          ptr = 0;
    int64_t            nv = 0;
    int64_t            ne = 0;
    ktq_eblock::Header h{};
};

std::mutex    g_hdr_mu;
HdrCacheEntry g_hdr_cache[kHdrCacheSlots];
int           g_hdr_rr = 0;

int read_eblock_header(const void* ptr, int64_t nv, int64_t ne, ktq_eblock::Header* out) {
    const uintptr_t key = (uintptr_t)ptr;
    {
        std::lock_guard<std::mutex> lk(g_hdr_mu);
        for (const HdrCacheEntry& e : g_hdr_cache) {
            if (e.ptr == key && e.nv == nv && e.ne == ne) {
                *out = e.h;
                return RAD_OK;
            }
        }
    }

    uint8_t hbuf[KTQ_EBLOCK_HEADER_BYTES];
    hipPointerAttribute_t attr{};
    const hipError_t pe = hipPointerGetAttributes(&attr, ptr);
    if (pe == hipSuccess && attr.type == hipMemoryTypeDevice) {
        if (hipMemcpy(hbuf, ptr, KTQ_EBLOCK_HEADER_BYTES, hipMemcpyDeviceToHost) != hipSuccess)
            return RAD_E_DEVICE;
    } else if (pe == hipSuccess && attr.type == hipMemoryTypeHost && attr.hostPointer != nullptr) {
        std::memcpy(hbuf, attr.hostPointer, KTQ_EBLOCK_HEADER_BYTES);
    } else {
        (void)hipGetLastError();
        std::memcpy(hbuf, ptr, KTQ_EBLOCK_HEADER_BYTES);
    }

    ktq_eblock::Header h{};
    const int rc = ktq_eblock::header_read(hbuf, &h);
    if (rc != RAD_OK) return rc;

    {
        std::lock_guard<std::mutex> lk(g_hdr_mu);
        for (HdrCacheEntry& e : g_hdr_cache) {
            if (e.ptr == 0 || e.ptr == key) {
                e.ptr = key;
                e.nv = nv;
                e.ne = ne;
                e.h = h;
                *out = h;
                return RAD_OK;
            }
        }
        HdrCacheEntry& victim = g_hdr_cache[g_hdr_rr];
        g_hdr_rr = (g_hdr_rr + 1) % kHdrCacheSlots;
        victim.ptr = key;
        victim.nv = nv;
        victim.ne = ne;
        victim.h = h;
    }
    *out = h;
    return RAD_OK;
}

int parse_device_args(const RadArgs* a, EmbedEblockCall* c) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const int64_t ne = rad_param_geti(a->p, a->n_p, "n_embd", 0);
    const int64_t nv = rad_param_geti(a->p, a->n_p, "n_vocab", 0);
    const int64_t voff = rad_param_geti(a->p, a->n_p, "vocab_offset", 0);
    const char* dt = rad_param_gets(a->p, a->n_p, "dtype", "bf16");
    uint32_t out_dt = RAD_BF16;
    if (!dt || std::strcmp(dt, "bf16") == 0) out_dt = RAD_BF16;
    else if (std::strcmp(dt, "f32") == 0) out_dt = RAD_F32;
    else return RAD_E_DTYPE;
    if (!ktq_eblock_width_ok(ne) || nv <= 0 || voff < 0) return RAD_E_SHAPE;

    const RadTensor* tk = rad_arg_in(a, EMBED_EBLOCK_TOKENS);
    const RadTensor* cd = rad_arg_in(a, EMBED_EBLOCK_CODES);
    const RadTensor* hd = rad_arg_in(a, EMBED_EBLOCK_HEADER);
    const RadTensor* ex = rad_arg_in(a, EMBED_EBLOCK_EXC);
    const RadTensor* x  = rad_arg_in(a, EMBED_EBLOCK_X);
    if (!tk || !cd || !hd || !ex || !x ||
        !tk->data || !cd->data || !hd->data || !ex->data || !x->data)
        return RAD_E_INVAL;
    if ((tk->dtype != RAD_I32 && tk->dtype != RAD_I64) || cd->dtype != RAD_U11 ||
        hd->dtype != RAD_U8 || ex->dtype != RAD_U8 ||
        (x->dtype != RAD_BF16 && x->dtype != RAD_F32) || x->dtype != out_dt)
        return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(tk) || !rad_tensor_is_contiguous(cd) ||
        !rad_tensor_is_contiguous(hd) || !rad_tensor_is_contiguous(ex))
        return RAD_E_STRIDE;

    const int64_t xn = rad_tensor_numel(x);
    if (rad_tensor_numel(cd) != nv * ne || rad_tensor_numel(hd) != KTQ_EBLOCK_HEADER_BYTES ||
        xn <= 0 || (xn % ne) != 0)
        return RAD_E_SHAPE;
    const int64_t M = xn / ne;
    if (rad_tensor_numel(tk) < M) return RAD_E_SHAPE;
    const int64_t pitch = (x->rank == 2 && x->shape[1] == ne && x->stride[1] == 1)
                              ? x->stride[0]
                              : (rad_tensor_is_contiguous(x) ? ne : -1);
    if (pitch < ne) return RAD_E_STRIDE;

    ktq_eblock::Header h{};
    const int hrc = read_eblock_header(hd->data, nv, ne, &h);
    if (hrc != RAD_OK) return hrc;
    if ((int64_t)h.width != ne || h.rows != (uint64_t)nv ||
        rad_tensor_numel(ex) != (int64_t)h.exc_cap * (ne + 4))
        return RAD_E_SHAPE;
    if (h.rows_done != h.rows) return RAD_E_FORMAT;

    c->tokens = tk->data;
    c->codes = (const uint8_t*)cd->data;
    c->exc = (const uint8_t*)ex->data;
    c->x = x->data;
    c->M = M;
    c->n_embd = ne;
    c->n_vocab = nv;
    c->vocab_off = voff;
    c->x_pitch = pitch;
    c->row_bytes = ktq_eblock_row_bytes(ne);
    c->n_full = nv / KTQ_EBLOCK_ROWS;
    c->exc_count = (int64_t)h.exceptions;
    c->tok_i64 = tk->dtype == RAD_I64 ? 1u : 0u;
    c->x_f32 = x->dtype == RAD_F32 ? 1u : 0u;
    c->last_rows = (uint32_t)(nv % KTQ_EBLOCK_ROWS);
    std::memcpy(c->tab, h.tab, 12);
    return RAD_OK;
}

/* Read a single byte from global memory via an aligned 32-bit load so LLVM never emits
 * sub-dword global_load_d16_u8 partial-VGPR writes that can alias with ds_load_*_d16_hi. */
__device__ __forceinline__ uint32_t load_u8_global(const uint8_t* p) {
    const uintptr_t addr = (uintptr_t)p;
    const uint32_t w = *(const uint32_t*)(addr & ~uintptr_t(3));
    return (w >> ((addr & 3u) * 8u)) & 0xffu;
}

__device__ __forceinline__ uint32_t load32_ua(const uint8_t* p) {
    const uintptr_t addr = (uintptr_t)p;
    if ((addr & 3u) == 0u) return *(const uint32_t*)addr;
    const uint32_t* w = (const uint32_t*)(addr & ~uintptr_t(3));
    const uint32_t sh = (uint32_t)(addr & 3u) * 8u;
    return (w[0] >> sh) | (w[1] << (32u - sh));
}

__device__ __forceinline__ uint32_t digit_at_dev(const uint8_t* pool, int64_t k) {
    return (load_u8_global(pool + (k >> 2)) >> ((k & 3) * 2)) & 3u;
}

__device__ __forceinline__ void write_zero_row(const EmbedEblockCall& c, int64_t m, uint32_t lane) {
    const uint32_t W = (uint32_t)c.n_embd;
    if (c.x_f32) {
        uint32_t* dst = (uint32_t*)c.x + m * c.x_pitch;
        for (uint32_t j = lane; j < W; j += 32u) dst[j] = 0u;
    } else {
        uint16_t* dst = (uint16_t*)c.x + m * c.x_pitch;
        for (uint32_t j = lane; j < W; j += 32u) dst[j] = 0u;
    }
}

__device__ __forceinline__ void store_bf16_elem(const EmbedEblockCall& c, int64_t m, uint32_t j,
                                                uint16_t bf) {
    if (c.x_f32) {
        ((uint32_t*)c.x)[m * c.x_pitch + j] = (uint32_t)bf << 16;
    } else {
        ((uint16_t*)c.x)[m * c.x_pitch + j] = bf;
    }
}

/* 32-bit LDS slots (32 KiB per 4-wave workgroup; 4 WGs/WGP = 128 WGs > 96 chain limit on gfx12)
 * eliminate all sub-dword ds_load_u8/u16_d16_hi partial-VGPR writes. */
struct EblockLds {
    uint32_t ex[4][KTQ_EBLOCK_MAX_WIDTH];
    uint32_t pos[4][KTQ_EBLOCK_MAX_WIDTH];
};

__device__ __forceinline__ void embed_eblock_work(const EmbedEblockCall& c, EblockLds& L) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    int bx = (int)blockIdx.x;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(bx));
#endif
    const int64_t m = (int64_t)bx * 4 + (int64_t)wave;
    if (m >= c.M) return;

    const int64_t raw_id = c.tok_i64 ? ((const int64_t*)c.tokens)[m]
                                     : (int64_t)((const int32_t*)c.tokens)[m];
    const int64_t id = raw_id - c.vocab_off;
    if (id < 0 || id >= c.n_vocab) {
        write_zero_row(c, m, lane);
        return;
    }

    const uint32_t W = (uint32_t)c.n_embd;
    const uint64_t k = (uint64_t)id / (uint64_t)KTQ_EBLOCK_ROWS;
    const uint32_t slot = (uint32_t)((uint64_t)id % (uint64_t)KTQ_EBLOCK_ROWS);
    const uint32_t b_rows = (k < (uint64_t)c.n_full) ? (uint32_t)KTQ_EBLOCK_ROWS : c.last_rows;
    const uint64_t rec_bytes = (uint64_t)W + (uint64_t)(W / 4u);
    const uint64_t dir_off = (uint64_t)b_rows * rec_bytes;
    const uint64_t pool_off = dir_off + (uint64_t)b_rows;
    const uint8_t* blk = c.codes + k * ((uint64_t)KTQ_EBLOCK_ROWS * (uint64_t)c.row_bytes);
    const uint8_t* rec = blk + (uint64_t)slot * rec_bytes;
    const uint8_t* digits = rec + W;
    const uint32_t d = load_u8_global(blk + dir_off + slot);
    const uint32_t w0 = load32_ua(digits);

    if (d == 0u) {
        if (w0 != engram::kExceptionWord || !c.exc) {
            write_zero_row(c, m, lane);
            return;
        }
        const uint64_t idx = (uint64_t)load32_ua(digits + 4);
        if (idx >= (uint64_t)c.exc_count) {
            write_zero_row(c, m, lane);
            return;
        }
        const uint8_t* e = c.exc + idx * ((uint64_t)W + 4ull);
        for (uint32_t j = lane; j < W; j += 32u) {
            const uint32_t rj = load_u8_global(rec + j);
            const uint32_t ej = load_u8_global(e + j);
            const uint16_t bf =
                (uint16_t)(((rj & 128u) << 8) | (rj & 127u) | (ej << 7));
            store_bf16_elem(c, m, j, bf);
        }
        return;
    }

    const uint32_t share = W / 2u - 4u;
    const uint32_t step = share - 4u;
    const uint32_t pool_digits = b_rows * share - 16u;
    const uint32_t max_extra = 2u * W;
    const int64_t at = (int64_t)slot * (int64_t)step + (int64_t)d - 1 - 64;
    if (w0 == engram::kExceptionWord || at < 0 || at > (int64_t)pool_digits) {
        write_zero_row(c, m, lane);
        return;
    }
    const int64_t rem = (int64_t)pool_digits - at;
    const int lim = (int)(rem < (int64_t)max_extra ? rem : (int64_t)max_extra);
    const uint8_t* pool = blk + pool_off;
    uint32_t* ex = L.ex[wave];
    uint32_t* pos = L.pos[wave];
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t tab_w0 =
        (uint32_t)c.tab[0] | ((uint32_t)c.tab[1] << 8) | ((uint32_t)c.tab[2] << 16);
    const uint32_t tab_w1 =
        (uint32_t)c.tab[3] | ((uint32_t)c.tab[4] << 8) | ((uint32_t)c.tab[5] << 16);
    const uint32_t tab_w2 =
        (uint32_t)c.tab[6] | ((uint32_t)c.tab[7] << 8) | ((uint32_t)c.tab[8] << 16);

    int n = 0;
    for (uint32_t base = 0u; base < W; base += 32u) {
        const uint32_t j = base + lane;
        uint32_t c0 = 0u;
        if (j < W) {
            c0 = (load_u8_global(digits + (j >> 2)) >> ((j & 3u) * 2u)) & 3u;
            ex[j] = (tab_w0 >> (c0 * 8u)) & 0xffu;
        }
        const bool esc = (j < W) && (c0 == 3u);
        const uint32_t mask = (uint32_t)__builtin_amdgcn_ballot_w32(esc);
        const int prefix = __popc(mask & lane_mask);
        if (esc) pos[n + prefix] = j;
        n += __popc(mask);
    }
    __builtin_amdgcn_wave_barrier();

    int cur = 0;
    for (int s = 1; s <= 2; ++s) {
        if (cur + n > lim) {
            write_zero_row(c, m, lane);
            return;
        }
        const uint32_t tab_ws = (s == 1) ? tab_w1 : tab_w2;
        int next = 0;
        for (int base = 0; base < n; base += 32) {
            const int idx = base + lane;
            const bool valid = idx < n;
            const uint32_t pj = valid ? pos[idx] : 0u;
            __builtin_amdgcn_wave_barrier();
            uint32_t cs = 0u;
            if (valid) {
                cs = digit_at_dev(pool, at + cur + idx);
                ex[pj] = (tab_ws >> ((cs & 3u) * 8u)) & 0xffu;
            }
            const bool esc = valid && (cs == 3u);
            const uint32_t mask = (uint32_t)__builtin_amdgcn_ballot_w32(esc);
            const int prefix = __popc(mask & lane_mask);
            if (esc) pos[next + prefix] = pj;
            next += __popc(mask);
            __builtin_amdgcn_wave_barrier();
        }
        cur += n;
        n = next;
    }

    if (cur + 4 * n > lim) {
        write_zero_row(c, m, lane);
        return;
    }
    for (int idx = (int)lane; idx < n; idx += 32) {
        const uint32_t pj = pos[idx];
        const int64_t k0 = at + cur + 4 * (int64_t)idx;
        uint32_t v = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) v |= digit_at_dev(pool, k0 + b) << (2 * b);
        ex[pj] = v & 0xffu;
    }
    __builtin_amdgcn_wave_barrier();

    for (uint32_t j = lane; j < W; j += 32u) {
        const uint32_t rj = load_u8_global(rec + j);
        const uint16_t bf =
            (uint16_t)(((rj & 128u) << 8) | (rj & 127u) | ((ex[j] & 0xffu) << 7));
        store_bf16_elem(c, m, j, bf);
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(128) void embed_eblock_kernel(EmbedEblockCall c) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ EblockLds L;
    embed_eblock_work(c, L);
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" void embed_eblock_freed(const void* base, int64_t bytes) {
    std::lock_guard<std::mutex> lk(g_hdr_mu);
    if (!base || bytes <= 0) {
        for (HdrCacheEntry& e : g_hdr_cache) e.ptr = 0;
        return;
    }
    const uintptr_t lo = (uintptr_t)base;
    const uintptr_t hi = lo + (uintptr_t)bytes;
    for (HdrCacheEntry& e : g_hdr_cache) {
        if (e.ptr >= lo && e.ptr < hi) e.ptr = 0;
    }
}

extern "C" int embed_eblock_device_launch(const RadArgs* a, RadStream stream) {
    EmbedEblockCall c;
    std::memset(&c, 0, sizeof c);
    const int rc = parse_device_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.M <= 0) return RAD_OK;
    if (c.M > 0x7fffffffLL * 4LL) return RAD_E_SHAPE;
    const uint32_t nblk = (uint32_t)((c.M + 3) / 4);
    const bool use_chain = rad_param_geti(a->p, a->n_p, "chain", 0) != 0 &&
                           nblk <= kEblockChainMaxBlocks;
    const void* fn = use_chain ? (const void*)embed_eblock_kernel<r4dchain>
                               : (const void*)embed_eblock_kernel<R4dUnchained>;
    void* kargs[] = { &c };
    return hipLaunchKernel(fn, dim3(nblk), dim3(128), kargs, 0, (hipStream_t)stream) == hipSuccess
               ? RAD_OK
               : RAD_E_DEVICE;
}
