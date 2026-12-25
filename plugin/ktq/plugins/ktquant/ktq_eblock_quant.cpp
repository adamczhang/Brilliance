/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn */
/* ktq_eblock_quant.cpp -- packs a BF16 lookup table losslessly into the ktq_eblock planes
 * (ktq_eblock.h) and decodes them for rad-convert's error report and the oracle.
 *
 * The table streams: rad-convert hands over bands of rows in order, writes the codes plane of each
 * as it is packed, and keeps the two TABLE planes for the whole weight. What one band leaves for the
 * next (the stage table, the rows and exceptions so far) is therefore kept in the header plane, and
 * the plugin itself holds no state. The header is complete after every band, because rad-convert
 * decodes each band as soon as it is packed.
 *
 * The stage table is the first band's nine most frequent exponents. On the four Hy4.1-flash tables
 * that is the same choice, up to order within a stage, as sampling the whole table. It sets the
 * size of a row, never its value: a row the table suits badly becomes an exception vector. */
#include "ktq_eblock_quant.h"
#include "ktq_eblock_codec.h"
#include "rad_plugin.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {

using ktq_eblock::u16;
using ktq_eblock::u32;
using ktq_eblock::u64;
using ktq_eblock::u8;

constexpr int64_t kB = KTQ_EBLOCK_ROWS;
constexpr double  kExcDefault = 1.0 / 4096;   /* of the rows; Hy4.1's tables need under 1 in 100,000 */
constexpr int64_t kMinCap = 1024;

int refuse(const RadQuantWeight* w, int rc, const std::string& why) {
    std::fprintf(stderr, "radiance: ktq: '%s': ktq_eblock: %s\n", w && w->name ? w->name : "?",
                 why.c_str());
    return rc;
}

const RadQuantOption kOptions[] = {
    { "exc", RAD_P_F64, "0.000244140625",
      "room for exception rows (exponents the stage table does not cover), as a fraction of the "
      "table's rows; a table that needs more is refused with the number it needed" },
};

/* Worker threads for a weight: OMP_NUM_THREADS where set, as rad-convert's own loops, else at most
 * six. One for a small weight, since rad-convert packs those side by side. */
int threads_for(int64_t rows, int64_t cols) {
    if (rows * cols < ((int64_t)4 << 20)) return 1;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const char* e = std::getenv("OMP_NUM_THREADS");
    const long n = e ? std::strtol(e, nullptr, 10) : 0;
    return n > 0 ? (int)std::min<long>(n, 64) : (int)std::min(hw, 6u);
}

template <class F>
void parallel_for(int64_t n, int threads, F&& fn) {
    const int64_t t = std::max<int64_t>(1, std::min<int64_t>(threads, n));
    std::vector<std::thread> pool;
    pool.reserve((size_t)t - 1);
    for (int64_t k = 1; k < t; ++k) pool.emplace_back([&fn, n, k, t] { fn(n * k / t, n * (k + 1) / t); });
    fn(0, n / t);
    for (std::thread& th : pool) th.join();
}

int exc_capacity(const RadParam* o, int n_o, const RadQuantWeight* w, int64_t* cap) {
    const double f = rad_param_getf(o, n_o, "exc", kExcDefault);
    if (!(f >= 0.0 && f <= 1.0)) return refuse(w, RAD_E_INVAL, "exc= is a fraction from 0 to 1");
    *cap = std::min(w->rows, std::max(kMinCap, (int64_t)std::ceil((double)w->rows * f)));
    return RAD_OK;
}

int encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    if (!w || !out || (n_o > 0 && !o)) return RAD_E_INVAL;
    if (w->rank < 2) return RAD_E_UNSUPPORTED;
    for (int i = 0; i < n_o; ++i)
        if (!o[i].key || std::strcmp(o[i].key, "exc") != 0)
            return refuse(w, RAD_E_INVAL, std::string("unknown option '") +
                                              (o[i].key ? o[i].key : "<null>") + "' (expected exc)");
    if (w->rows < 1 || !ktq_eblock_width_ok(w->cols))
        return refuse(w, RAD_E_SHAPE, "the row width must be a multiple of 16 from 48 to 1024");
    int64_t cap = 0;
    const int rc = exc_capacity(o, n_o, w, &cap);
    return rc != RAD_OK ? rc : ktq_eblock_encoding_make(w->cols, cap, out);
}

int64_t row_block(const RadParam*, int, const RadQuantWeight*) { return kB; }

/* The nine exponents a band uses most. */
void stage_table(const float* src, int64_t n, int threads, u8 tab[12]) {
    std::vector<std::array<u64, 256>> part((size_t)std::max(1, threads));
    std::atomic<int> slot{0};
    parallel_for(n, threads, [&](int64_t lo, int64_t hi) {
        std::array<u64, 256>& h = part[(size_t)slot.fetch_add(1)];
        for (int64_t i = lo; i < hi; ++i) {
            u32 u;
            std::memcpy(&u, src + i, 4);
            ++h[(u >> 23) & 255u];
        }
    });
    u64 hist[256] = {};
    for (const auto& h : part)
        for (int e = 0; e < 256; ++e) hist[e] += h[(size_t)e];
    ktq_eblock::choose_tab(hist, tab);
}

int quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float* src, int64_t row0,
             int64_t rows, void* const* planes) {
    RadEncoding enc;
    const int erc = encoding(o, n_o, w, &enc);
    if (erc != RAD_OK) return erc;
    if (!src || !planes || !planes[KTQ_EBLOCK_PLANE_CODES] || !planes[KTQ_EBLOCK_PLANE_HEADER] ||
        !planes[KTQ_EBLOCK_PLANE_EXC])
        return RAD_E_INVAL;
    if (row0 < 0 || rows < 1 || rows > w->rows - row0 || row0 % kB ||
        (rows % kB && row0 + rows != w->rows))
        return RAD_E_SHAPE;
    try {
        u8* const codes = static_cast<u8*>(planes[KTQ_EBLOCK_PLANE_CODES]);
        u8* const header = static_cast<u8*>(planes[KTQ_EBLOCK_PLANE_HEADER]);
        u8* const exc = static_cast<u8*>(planes[KTQ_EBLOCK_PLANE_EXC]);
        const u32 W = (u32)w->cols;
        const int threads = threads_for(w->rows, w->cols);

        ktq_eblock::Header h;
        if (row0 == 0) {
            h.width = W;
            h.rows = (u64)w->rows;
            h.exc_cap = (u64)enc.plane[KTQ_EBLOCK_PLANE_EXC].extent[0];
            stage_table(src, rows * w->cols, threads, h.tab);
        } else if (ktq_eblock::header_read(header, &h) != RAD_OK || h.width != W ||
                   h.rows != (u64)w->rows || h.rows_done != (u64)row0) {
            return refuse(w, RAD_E_STATE, "the bands of a table must arrive once each and in order");
        }

        const ktq_eblock::Table t(h, codes, exc, (u64)rows);   /* the band's blocks */
        const engram::Ranks ranks(t.whole);
        const int64_t nb = (rows + kB - 1) / kB;
        std::vector<u32> spilled((size_t)nb, 0);
        std::atomic<int64_t> bad{-1};
        parallel_for(nb, threads, [&](int64_t lo, int64_t hi) {
            std::vector<u16> x((size_t)(kB * W));
            for (int64_t k = lo; k < hi; ++k) {
                const engram::Geom& g = t.geom((u64)k);
                const float* f = src + k * kB * W;
                const int64_t n = (int64_t)g.rows_per_block * W;
                u32 low = 0;
                for (int64_t i = 0; i < n; ++i) {
                    u32 u;
                    std::memcpy(&u, f + i, 4);
                    low |= u;
                    x[(size_t)i] = (u16)(u >> 16);
                }
                if (low & 0xffffu) { bad.store(k); return; }
                u8* blk = codes + k * kB * (int64_t)t.row_bytes;
                spilled[(size_t)k] = (u32)engram::pack_block(g, ranks, x.data(), g.rows_per_block, blk);
                if (!spilled[(size_t)k]) ktq_eblock::seal_block(blk, t.bytes((u64)k));
            }
        });
        if (bad.load() >= 0)
            return refuse(w, RAD_E_DTYPE, "a value near row " +
                          std::to_string(row0 + bad.load() * kB) +
                          " is not a BF16 number, and this packing is lossless only for BF16");

        /* Exception vectors are numbered in row order over the whole table. */
        const u64 before = h.exceptions;
        for (u32 s : spilled) h.exceptions += s;
        if (h.exceptions > h.exc_cap) {
            const double need = (double)h.exceptions / (double)(row0 + rows);
            char msg[256];
            std::snprintf(msg, sizeof msg, "%llu exception rows in the first %lld rows, room for "
                          "%llu; pass exc=%.6f or more", (unsigned long long)h.exceptions,
                          (long long)(row0 + rows), (unsigned long long)h.exc_cap,
                          std::min(1.0, 1.25 * need));
            return refuse(w, RAD_E_NOMEM, msg);
        }
        u64 idx = before;
        for (int64_t k = 0; k < nb; ++k) {
            if (!spilled[(size_t)k]) continue;
            const engram::Geom& g = t.geom((u64)k);
            u8* blk = codes + k * kB * (int64_t)t.row_bytes;
            const u8* dir = blk + engram::dir_offset(g);
            for (u32 i = 0; i < g.rows_per_block; ++i) {
                if (dir[i]) continue;
                engram::store32(blk + i * engram::record_bytes(g) + W + 4, (u32)idx);
                u8* e = exc + idx++ * (W + 4);
                for (u32 j = 0; j < W; ++j) {
                    u32 u;
                    std::memcpy(&u, src + (k * kB + i) * W + j, 4);
                    e[j] = (u8)(u >> 23);
                }
                engram::store32(e + W, ktq_eblock::check_of(e, W));
            }
            ktq_eblock::seal_block(blk, t.bytes((u64)k));
        }
        h.rows_done = (u64)(row0 + rows);
        ktq_eblock::header_write(h, header);
        return RAD_OK;
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

/* `w` gives the rows the planes hold: the table's, or a converter band's while it is written. */
int decode(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes, int64_t row0,
           int64_t rows, float* out) {
    if (!ktq_eblock_encoding_is(e)) return RAD_E_UNSUPPORTED;
    int64_t cols = 0, cap = 0;
    const int erc = ktq_eblock_encoding_read(e, &cols, &cap);
    if (erc != RAD_OK) return erc;
    if (!w || !planes || !out || !planes[KTQ_EBLOCK_PLANE_CODES] ||
        !planes[KTQ_EBLOCK_PLANE_HEADER] || !planes[KTQ_EBLOCK_PLANE_EXC])
        return RAD_E_INVAL;
    ktq_eblock::Header h;
    const int hrc = ktq_eblock::header_read(static_cast<const u8*>(planes[KTQ_EBLOCK_PLANE_HEADER]), &h);
    if (hrc != RAD_OK) return hrc;
    if (h.width != (u64)cols || h.exc_cap != (u64)cap || w->cols != cols ||
        (u64)w->rows > h.rows_done || row0 < 0 || rows < 0 || row0 > w->rows || rows > w->rows - row0)
        return RAD_E_SHAPE;
    try {
        const ktq_eblock::Table t(h, planes[KTQ_EBLOCK_PLANE_CODES], planes[KTQ_EBLOCK_PLANE_EXC],
                                  (u64)w->rows);
        std::atomic<bool> bad{false};
        parallel_for(rows, threads_for(rows, cols), [&](int64_t lo, int64_t hi) {
            std::vector<u16> x((size_t)cols);
            int64_t checked = -1;
            for (int64_t i = lo; i < hi; ++i) {
                const int64_t r = row0 + i, k = r / kB;
                if ((k != checked && !t.block_ok((u64)k)) || !t.row((u64)r, x.data())) {
                    bad.store(true);
                    return;
                }
                checked = k;
                for (int64_t j = 0; j < cols; ++j) {
                    const u32 u = (u32)x[(size_t)j] << 16;
                    std::memcpy(out + i * cols + j, &u, 4);
                }
            }
        });
        return bad.load() ? RAD_E_FORMAT : RAD_OK;
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

}  // namespace

const RadQuantizerInfo kEblockQuant = {
    KTQ_EBLOCK_SCHEME,
    "packs a BF16 host lookup table losslessly into checked 16-row blocks at 11 bits a value, "
    "served by embed_lookup_eblock; streams, for tables larger than memory",
    kOptions, (int)(sizeof kOptions / sizeof kOptions[0]),
    encoding, row_block, quantize, decode,
};
