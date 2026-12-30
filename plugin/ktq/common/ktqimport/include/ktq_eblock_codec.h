/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn
 * SPDX-FileCopyrightText: Copyright 2026 RadianceTP4-Lab contributors
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktq_eblock_codec.h -- reads and writes the planes of ktq_eblock.h (C++, header-only, no threads,
 * no allocation). Record, directory and pool coding is engram_codec.h's; this file adds what the
 * container form needs: the geometry of a block from the table's shape, the header, and a check of
 * every block and exception vector.
 *
 * The check: the bytes, zero-padded to a multiple of 8, are dealt as little-endian u64 words to four
 * CRC32C lanes in turn (each from ~0, no final inversion); the check is the CRC32C (same rule) of
 * the four lane values as two u64 words. Four lanes because the CPU's crc32 instruction has a
 * latency of three; the value does not depend on the CPU. */
#ifndef KTQ_EBLOCK_CODEC_H
#define KTQ_EBLOCK_CODEC_H

#include "engram_codec.h"
#include "ktq_eblock.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace ktq_eblock {

using engram::Geom;
using engram::u16;
using engram::u32;
using engram::u64;
using engram::u8;

inline u64 load64(const u8* p) { u64 v; std::memcpy(&v, p, 8); return v; }
inline void store64(u8* p, u64 v) { std::memcpy(p, &v, 8); }

/* ------------------------------------------------------------------ the check */
struct CrcTables {
    u32 t[8][256];
    constexpr CrcTables() : t{} {
        for (u32 i = 0; i < 256; ++i) {
            u32 c = i;
            for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
            t[0][i] = c;
        }
        for (u32 i = 0; i < 256; ++i)
            for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 255u];
    }
};
inline constexpr CrcTables kCrc{};

inline u32 crc_word_soft(u32 c, u64 w) {
    w ^= c;
    return kCrc.t[7][w & 255] ^ kCrc.t[6][(w >> 8) & 255] ^ kCrc.t[5][(w >> 16) & 255] ^
           kCrc.t[4][(w >> 24) & 255] ^ kCrc.t[3][(w >> 32) & 255] ^ kCrc.t[2][(w >> 40) & 255] ^
           kCrc.t[1][(w >> 48) & 255] ^ kCrc.t[0][w >> 56];
}

inline u32 check_soft(const u8* p, size_t n) {
    u32 c[4] = { ~0u, ~0u, ~0u, ~0u };
    size_t i = 0, lane = 0;
    for (; i + 8 <= n; i += 8, lane = (lane + 1) & 3) c[lane] = crc_word_soft(c[lane], load64(p + i));
    if (i < n) {
        u8 tail[8] = {};
        std::memcpy(tail, p + i, n - i);
        c[lane] = crc_word_soft(c[lane], load64(tail));
    }
    return crc_word_soft(crc_word_soft(~0u, c[0] | (u64)c[1] << 32), c[2] | (u64)c[3] << 32);
}

#if defined(__x86_64__)
__attribute__((target("sse4.2"))) inline u32 check_sse42(const u8* p, size_t n) {
    u64 c[4] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu };
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        c[0] = __builtin_ia32_crc32di(c[0], load64(p + i));
        c[1] = __builtin_ia32_crc32di(c[1], load64(p + i + 8));
        c[2] = __builtin_ia32_crc32di(c[2], load64(p + i + 16));
        c[3] = __builtin_ia32_crc32di(c[3], load64(p + i + 24));
    }
    size_t lane = 0;
    for (; i + 8 <= n; i += 8, ++lane) c[lane] = __builtin_ia32_crc32di(c[lane], load64(p + i));
    if (i < n) {
        u8 tail[8] = {};
        std::memcpy(tail, p + i, n - i);
        c[lane] = __builtin_ia32_crc32di(c[lane], load64(tail));
    }
    return (u32)__builtin_ia32_crc32di(__builtin_ia32_crc32di(0xffffffffu, c[0] | c[1] << 32),
                                       c[2] | c[3] << 32);
}
#endif

inline u32 check_of(const u8* p, size_t n) {
#if defined(__x86_64__)
    static const bool hw = __builtin_cpu_supports("sse4.2");
    if (hw) return check_sse42(p, n);
#endif
    return check_soft(p, n);
}

/* AVX2 fast path for a normal (non-exception) record when width % 16 == 0: stage-0 digit
 * expansion via _mm256_shuffle_epi8 and final BF16 reconstruction vectorized 16 lanes per pass.
 * Escape stages keep the scalar pool walk. Bit-exact with engram::decode_row; returns false on
 * exception or malformed rows so the caller falls through to the scalar path. */
#if defined(__x86_64__)
__attribute__((target("avx2"))) inline bool decode_rec_avx2(const Geom& g, const u8* rec,
                                                            const u8* tail, u32 i, u16* dst) {
    const u32 W = g.width;
    if (i >= g.rows_per_block || (W & 15u) != 0u) return false;
    const u8* digits = rec + W;
    const u8 d = tail[i];
    if (!d) return false;
    if (engram::load32(digits) == engram::kExceptionWord) return false;
    const engram::i64 at = engram::i64(i) * g.step + d - 1 - g.slack;
    if (at < 0 || at > engram::i64(g.pool_digits)) return false;
    const int lim = int(std::min<engram::i64>(g.max_extra, engram::i64(g.pool_digits) - at));
    const u8* pool = tail + g.rows_per_block;
    u8 ex[engram::kMaxWidth];
    u16 pos[engram::kMaxWidth];
    int n = 0;
    {
        const __m256i lookup = _mm256_setr_epi8(
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff,
            (char)g.tab[0], (char)g.tab[1], (char)g.tab[2], (char)0xff);
        const __m256i rep = _mm256_setr_epi8(
            0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m256i mask3 = _mm256_set1_epi32(3);
        const __m256i sel1 = _mm256_setr_epi32(0, -1, 0, 0, 0, -1, 0, 0);
        const __m256i sel2 = _mm256_setr_epi32(0, 0, -1, 0, 0, 0, -1, 0);
        const __m256i sel3 = _mm256_setr_epi32(0, 0, 0, -1, 0, 0, 0, -1);
        for (u32 base = 0; base < W; base += 8) {
            const __m128i dg = _mm_loadl_epi64((const __m128i*)(digits + base / 4));
            const __m256i v = _mm256_set_m128i(dg, dg);
            const __m256i repl = _mm256_shuffle_epi8(v, rep);
            const __m256i b = _mm256_cvtepu8_epi32(_mm256_castsi256_si128(repl));
            const __m256i d0 = _mm256_and_si256(b, mask3);
            const __m256i d1 = _mm256_and_si256(_mm256_srli_epi32(b, 2), mask3);
            const __m256i d2 = _mm256_and_si256(_mm256_srli_epi32(b, 4), mask3);
            const __m256i d3 = _mm256_and_si256(_mm256_srli_epi32(b, 6), mask3);
            const __m256i idx32 = _mm256_blendv_epi8(_mm256_blendv_epi8(
                _mm256_blendv_epi8(d0, d1, sel1), d2, sel2), d3, sel3);
            const __m128i lo = _mm256_castsi256_si128(_mm256_packs_epi32(idx32, _mm256_setzero_si256()));
            const __m128i hi = _mm256_castsi256_si128(_mm256_packs_epi32(
                _mm256_castsi128_si256(_mm256_extracti128_si256(idx32, 1)), _mm256_setzero_si256()));
            const __m128i packed = _mm_packs_epi16(lo, hi);
            const __m128i idx = _mm_shuffle_epi8(
                packed, _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0));
            const __m128i expv = _mm_shuffle_epi8(_mm256_castsi256_si128(lookup), idx);
            _mm_storel_epi64((__m128i*)(ex + base), expv);
        }
    }
    for (u32 j = 0; j < W; ++j) {
        const u32 c = (digits[j >> 2] >> ((j & 3) * 2)) & 3u;
        pos[n] = u16(j);
        n += c == 3;
    }
    int cur = 0;
    for (int s = 1; s <= 2; ++s) {
        if (cur + n > lim) return false;
        int next = 0;
        for (int j = 0; j < n; ++j, ++cur) {
            const u32 c = engram::digit_at(pool, at + cur);
            ex[pos[j]] = g.tab[3 * s + (c & 3)];
            pos[next] = pos[j];
            next += c == 3;
        }
        n = next;
    }
    if (cur + 4 * n > lim) return false;
    for (int j = 0; j < n; ++j, cur += 4) {
        u32 v = 0;
        for (int k = 0; k < 4; ++k) v |= engram::digit_at(pool, at + cur + k) << (2 * k);
        ex[pos[j]] = u8(v);
    }
    const __m256i m128 = _mm256_set1_epi16(0x0080);
    const __m256i m127 = _mm256_set1_epi16(0x007f);
    for (u32 base = 0; base < W; base += 16) {
        const __m256i r = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(rec + base)));
        const __m256i e = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(ex + base)));
        const __m256i out = _mm256_or_si256(
            _mm256_and_si256(r, m127),
            _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(r, m128), 8),
                            _mm256_slli_epi16(e, 7)));
        _mm256_storeu_si256((__m256i*)(dst + base), out);
    }
    return true;
}
#endif

/* ------------------------------------------------------------------ geometry */
/* A block of `rows` rows of `width` values is rows * ktq_eblock_row_bytes(width) bytes. A row's
 * share beside its record is width/8 bytes: one of the directory, the rest of the pool, and the
 * block's last four bytes are the check. The nominal digit step sits a little under a row's share
 * of the pool. */
inline Geom geom_of(u32 width, u32 rows, const u8 tab[12]) {
    Geom g{};
    const u32 share = width / 2 - 4;
    g.width = width;
    g.rows_per_block = rows;
    g.step = share - 4;
    g.slack = 64;
    g.pool_digits = rows * share - 16;
    g.max_extra = 2 * width;
    std::memcpy(g.tab, tab, 12);
    return g;
}

/* The nine most frequent exponents, most frequent first (ties: the lower one), as stage table. */
inline void choose_tab(const u64 hist[256], u8 tab[12]) {
    bool used[256] = {};
    std::memset(tab, 0, 12);
    for (int k = 0; k < 9; ++k) {
        int best = -1;
        for (int e = 0; e < 256; ++e)
            if (!used[e] && (best < 0 || hist[e] > hist[best])) best = e;
        used[best] = true;
        tab[k] = (u8)best;
    }
}

/* ------------------------------------------------------------------ the header */
struct Header {
    u32 width = 0;
    u8  tab[12] = {};
    u64 rows = 0;        /* rows of the whole table */
    u64 rows_done = 0;   /* rows written so far; equal to `rows` in a finished container */
    u64 exceptions = 0;  /* exception vectors in use */
    u64 exc_cap = 0;
};

inline constexpr char kMagic[8] = { 'K', 'T', 'Q', 'E', 'B', 'L', 'K', '1' };

/* Bytes 0-7 magic, 8 version, 12 width, 16 rows a block, 20 step, 24 slack, 28 pool digits, 32 max
 * extra digits, 36 block bytes (all u32), 40 stage table (12 bytes), 52 zero, 56 rows, 64 rows done,
 * 72 exceptions, 80 exception capacity (u64), zeros, 252 the check of bytes 0-251. */
inline void header_write(const Header& h, u8 out[KTQ_EBLOCK_HEADER_BYTES]) {
    const Geom g = geom_of(h.width, KTQ_EBLOCK_ROWS, h.tab);
    std::memset(out, 0, KTQ_EBLOCK_HEADER_BYTES);
    std::memcpy(out, kMagic, 8);
    const u32 f[8] = { KTQ_EBLOCK_VERSION, g.width, g.rows_per_block, g.step, g.slack,
                       g.pool_digits, g.max_extra,
                       (u32)(KTQ_EBLOCK_ROWS * ktq_eblock_row_bytes(h.width)) };
    for (int i = 0; i < 8; ++i) engram::store32(out + 8 + 4 * i, f[i]);
    std::memcpy(out + 40, h.tab, 12);
    store64(out + 56, h.rows);
    store64(out + 64, h.rows_done);
    store64(out + 72, h.exceptions);
    store64(out + 80, h.exc_cap);
    engram::store32(out + 252, check_of(out, 252));
}

/* RAD_OK, or RAD_E_FORMAT for anything header_write did not write. */
inline int header_read(const u8 in[KTQ_EBLOCK_HEADER_BYTES], Header* out) {
    if (std::memcmp(in, kMagic, 8) != 0 || engram::load32(in + 252) != check_of(in, 252))
        return RAD_E_FORMAT;
    Header h;
    h.width = engram::load32(in + 12);
    std::memcpy(h.tab, in + 40, 12);
    h.rows = load64(in + 56);
    h.rows_done = load64(in + 64);
    h.exceptions = load64(in + 72);
    h.exc_cap = load64(in + 80);
    if (!ktq_eblock_width_ok(h.width) || h.rows < 1 || h.rows > (u64)INT64_MAX / 2048 ||
        h.rows_done > h.rows || h.exceptions > h.exc_cap ||
        engram::check(geom_of(h.width, KTQ_EBLOCK_ROWS, h.tab)) != 0)
        return RAD_E_FORMAT;
    u8 again[KTQ_EBLOCK_HEADER_BYTES];   /* every other field follows from these */
    header_write(h, again);
    if (std::memcmp(again, in, sizeof again) != 0) return RAD_E_FORMAT;
    *out = h;
    return RAD_OK;
}

/* ------------------------------------------------------------------ blocks */
struct Table {
    Header    h;
    const u8* codes = nullptr;
    const u8* exc = nullptr;
    u64       rows = 0;       /* rows `codes` holds: h.rows, or a converter band's */
    u64       row_bytes = 0;
    Geom      whole{}, last{};
    u64       n_full = 0;     /* whole blocks; one of geometry `last` may follow */

    Table() = default;
    Table(const Header& hd, const void* codes_, const void* exc_, u64 n_rows)
        : h(hd), codes((const u8*)codes_), exc((const u8*)exc_), rows(n_rows),
          row_bytes((u64)ktq_eblock_row_bytes(hd.width)),
          whole(geom_of(hd.width, KTQ_EBLOCK_ROWS, hd.tab)), n_full(n_rows / KTQ_EBLOCK_ROWS) {
        const u32 rest = (u32)(n_rows % KTQ_EBLOCK_ROWS);
        if (rest) last = geom_of(hd.width, rest, hd.tab);
    }
    const Geom& geom(u64 k) const { return k < n_full ? whole : last; }
    const u8*   block(u64 k) const { return codes + k * KTQ_EBLOCK_ROWS * row_bytes; }
    u64         bytes(u64 k) const { return geom(k).rows_per_block * row_bytes; }

    /* Whether block k is what was written. */
    bool block_ok(u64 k) const {
        const u8* b = block(k);
        const u64 n = bytes(k) - 4;
        return engram::load32(b + n) == check_of(b, n);
    }
    /* Row `r` of a block block_ok() passed. False when malformed or its exception vector is not
     * what was written. */
    bool row(u64 r, u16* dst) const {
        const u64 k = r / KTQ_EBLOCK_ROWS;
        const u32 i = (u32)(r % KTQ_EBLOCK_ROWS);
        const Geom& g = geom(k);
        const u8* b = block(k);
        if (!b[engram::dir_offset(g) + i]) return exception(g, b + i * engram::record_bytes(g), dst);
#if defined(__x86_64__)
        static const bool avx2 = __builtin_cpu_supports("avx2");
        if (avx2) {
            const u8* rec = b + u64(i) * engram::record_bytes(g);
            if (decode_rec_avx2(g, rec, b + engram::dir_offset(g), i, dst)) return true;
        }
#endif
        return engram::decode_row(g, b, i, nullptr, 0, dst);
    }

private:
    bool exception(const Geom& g, const u8* rec, u16* dst) const {
        const u32 W = g.width;
        if (engram::load32(rec + W) != engram::kExceptionWord) return false;
        const u64 idx = engram::load32(rec + W + 4);
        if (idx >= h.exceptions || !exc) return false;
        const u8* e = exc + idx * (W + 4);
        if (engram::load32(e + W) != check_of(e, W)) return false;
        for (u32 j = 0; j < W; ++j)
            dst[j] = (u16)(((rec[j] & 128u) << 8) | (rec[j] & 127u) | ((u32)e[j] << 7));
        return true;
    }
};

inline void seal_block(u8* blk, u64 bytes) {
    engram::store32(blk + bytes - 4, check_of(blk, bytes - 4));
}

}  // namespace ktq_eblock

#endif /* KTQ_EBLOCK_CODEC_H */
