// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Dyluhn
// engram-block-v1: lossless block-packed BF16 row codec (header only, no
// threads, no allocation). See ktq_eblock.h and ktq_eblock_codec.h.
//
// Derived from the ple-block-v1 codec of the Qwen4 lossless tables kit
// (Dyluhn/Qwen4-35B-A3B-Lossless-Tables on Hugging Face, codec/common.h): same records of sign+fraction
// bytes, two-bit first exponent digits with staged escapes, one directory
// byte per row, a shared per-block digit pool and literal exception vectors.
// Generalised to any row width that is a multiple of 16, any row count, a
// per-table exponent stage table and a tunable block geometry.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>

static_assert(std::endian::native == std::endian::little);

namespace engram {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

constexpr u32 kMaxWidth = 1024;          // values per row (at least 32: an exception
                                         // record needs two digit words)
constexpr u32 kExceptionWord = 0xffffffffu;

// Geometry and stage table. The layout matches the C struct used by the
// Python CLI (ctypes) and the file header fields of the same names.
struct Geom {
    u32 width;           // values per row, multiple of 16, 32..1024
    u32 rows_per_block;  // 1..65536
    u32 step;            // nominal pool digits per row
    u32 slack;           // directory bias in digits, at most 254
    u32 pool_digits;     // pool capacity in two-bit digits, multiple of 4
    u32 max_extra;       // most pool digits one normal row may use
    u8 tab[12];          // tab[3*s + d]: stage s, digit d (9 used, 3 zero)
};

inline u64 record_bytes(const Geom& g) { return u64(g.width) + g.width / 4; }
inline u64 dir_offset(const Geom& g) { return u64(g.rows_per_block) * record_bytes(g); }
inline u64 pool_offset(const Geom& g) { return dir_offset(g) + g.rows_per_block; }
inline u64 block_bytes(const Geom& g) { return pool_offset(g) + g.pool_digits / 4; }

// 0 when the geometry is usable, otherwise a negative code.
inline int check(const Geom& g) {
    if (g.width < 32 || g.width > kMaxWidth || g.width % 16) return -1;
    if (g.rows_per_block < 1 || g.rows_per_block > 65536) return -2;
    if (g.slack > 254) return -3;
    if (g.pool_digits < 4 || g.pool_digits % 4 || g.pool_digits > (1u << 26)) return -4;
    if (g.max_extra > 6 * g.width) return -5;
    if (u64(g.step) * g.rows_per_block > (1ull << 30)) return -6;
    bool seen[256] = {};
    for (int k = 0; k < 9; ++k) {
        if (seen[g.tab[k]]) return -7;
        seen[g.tab[k]] = true;
    }
    for (int k = 9; k < 12; ++k)
        if (g.tab[k]) return -7;
    return 0;
}

// rank[s][e] is the digit (0..2) of exponent e at stage s, or 3 (escape).
struct Ranks {
    u8 rank[3][256];
    explicit Ranks(const Geom& g) {
        std::memset(rank, 3, sizeof rank);
        for (int s = 0; s < 3; ++s)
            for (int d = 0; d < 3; ++d) rank[s][g.tab[3 * s + d]] = u8(d);
    }
};

inline u32 load32(const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; }
inline void store32(u8* p, u32 v) { std::memcpy(p, &v, 4); }

// Pool digit k (absolute, two bits) of a little-endian digit array.
inline u32 digit_at(const u8* pool, i64 k) { return (pool[k >> 2] >> ((k & 3) * 2)) & 3u; }

// Extra pool digits a row needs, or -1 if the first exponent word would be
// 0xffffffff (all of the first 16 values escape), which forces an exception.
inline int row_digits(const Ranks& r, const u16* x, u32 width) {
    int n1 = 0, n2 = 0, n3 = 0;
    bool first_all = true;
    for (u32 j = 0; j < width; ++j) {
        const u8 e = u8(x[j] >> 7);
        if (r.rank[0][e] != 3) {
            if (j < 16) first_all = false;
            continue;
        }
        ++n1;
        if (r.rank[1][e] != 3) continue;
        ++n2;
        n3 += r.rank[2][e] == 3;
    }
    if (first_all) return -1;
    return n1 + n2 + 4 * n3;
}

// Encode one row: record = width sign+fraction bytes then width/4 bytes of
// first digits. chain receives the extra digits (two bits each, LSB first)
// and must hold at least 6*width/4 + 4 zeroed bytes. Returns the number of
// extra digits, or -1 if the row must be an exception.
inline int encode_row(const Ranks& r, const u16* x, u32 width, u8* rec, u8* chain) {
    u8 esc1[kMaxWidth], esc2[kMaxWidth], esc3[kMaxWidth];
    int n1 = 0, n2 = 0, n3 = 0;
    u8* digits = rec + width;
    for (u32 j = 0; j < width; ++j) rec[j] = u8(((x[j] >> 8) & 128) | (x[j] & 127));
    for (u32 g = 0; g < width / 16; ++g) {
        u32 acc = 0;
        for (u32 j = 0; j < 16; ++j) {
            const u8 e = u8(x[16 * g + j] >> 7);
            const u32 v = r.rank[0][e];
            esc1[n1] = e;
            n1 += v == 3;
            acc |= v << (2 * j);
        }
        store32(digits + 4 * g, acc);
    }
    if (load32(digits) == kExceptionWord) return -1;
    int at = 0;
    auto put = [&](u32 v) { chain[at >> 2] |= u8(v << ((at & 3) * 2)); ++at; };
    for (int i = 0; i < n1; ++i) {
        const u32 v = r.rank[1][esc1[i]];
        put(v);
        esc2[n2] = esc1[i];
        n2 += v == 3;
    }
    for (int i = 0; i < n2; ++i) {
        const u32 v = r.rank[2][esc2[i]];
        put(v);
        esc3[n3] = esc2[i];
        n3 += v == 3;
    }
    for (int i = 0; i < n3; ++i)
        for (int k = 0; k < 4; ++k) put((esc3[i] >> (2 * k)) & 3u);
    return at;
}

// Directory placement rule shared by the packer and the simulator. Returns
// the directory byte (1..255) and advances the cursor, or 0 for an exception.
inline u8 place(const Geom& g, u32 i, int digits, i64& cursor) {
    const i64 lower = i64(i) * g.step - g.slack;
    cursor = std::max(cursor, lower);
    if (digits < 0 || u32(digits) > g.max_extra || cursor > lower + 254 ||
        cursor + digits > i64(g.pool_digits))
        return 0;
    const u8 d = u8(cursor - lower + 1);
    cursor += digits;
    return d;
}

// Pack n <= rows_per_block rows of one block. Records go to recs (row i at
// recs + i * record_bytes) and the block's tail (directory, then pool) to
// tail; both must be zero on entry. Exception rows get first word 0xffffffff
// and directory byte 0; their second word (the exception index) is filled by
// the caller. Returns the exception count.
inline int pack_rows(const Geom& g, const Ranks& r, const u16* src, u32 n, u8* recs, u8* tail) {
    const u32 W = g.width;
    const u64 R = record_bytes(g);
    u8* dir = tail;
    u8* pool = tail + g.rows_per_block;
    i64 cursor = 0;
    int spilled = 0;
    u8 chain[6 * kMaxWidth / 4 + 4];
    for (u32 i = 0; i < n; ++i) {
        u8* rec = recs + i * R;
        std::memset(chain, 0, 6 * W / 4 + 4);
        const int digits = encode_row(r, src + u64(i) * W, W, rec, chain);
        const u8 d = place(g, i, digits, cursor);
        dir[i] = d;
        if (!d) {
            std::memset(rec + W, 0, W / 4);
            store32(rec + W, kExceptionWord);
            ++spilled;
            continue;
        }
        const i64 at = cursor - digits;
        for (int k = 0; k < digits; ++k) {
            const i64 p = at + k;
            pool[p >> 2] |= u8(((chain[k >> 2] >> ((k & 3) * 2)) & 3u) << ((p & 3) * 2));
        }
    }
    return spilled;
}

// The same for the contiguous engram-block-v1 block (records, directory,
// pool), which this zeroes first.
inline int pack_block(const Geom& g, const Ranks& r, const u16* src, u32 n, u8* blk) {
    std::memset(blk, 0, block_bytes(g));
    return pack_rows(g, r, src, n, blk, blk + dir_offset(g));
}

// Exception count pack_block would produce for a block of rows with the
// given extra digit counts (row_digits values).
inline int simulate_block(const Geom& g, const int16_t* digits, u32 n) {
    i64 cursor = 0;
    int spilled = 0;
    for (u32 i = 0; i < n; ++i) spilled += place(g, i, digits[i], cursor) == 0;
    return spilled;
}

// Decode slot i of a block into width BF16 words: rec is the row's record,
// tail the block's directory and pool. exc points at the shared exception
// area (exc_count vectors of width bytes). Returns false for a malformed
// record.
inline bool decode_rec(const Geom& g, const u8* rec, const u8* tail, u32 i, const u8* exc,
                       u64 exc_count, u16* dst) {
    const u32 W = g.width;
    if (i >= g.rows_per_block) return false;
    const u8* digits = rec + W;
    const u8 d = tail[i];
    const u32 w0 = load32(digits);
    u8 ex[kMaxWidth];
    if (!d) {
        if (w0 != kExceptionWord) return false;
        const u32 idx = load32(digits + 4);
        if (idx >= exc_count) return false;
        std::memcpy(ex, exc + u64(idx) * W, W);
    } else {
        if (w0 == kExceptionWord) return false;
        const i64 at = i64(i) * g.step + d - 1 - g.slack;
        if (at < 0 || at > i64(g.pool_digits)) return false;
        const int lim = int(std::min<i64>(g.max_extra, i64(g.pool_digits) - at));
        const u8* pool = tail + g.rows_per_block;
        u16 pos[kMaxWidth];
        int n = 0;
        for (u32 j = 0; j < W; ++j) {
            const u32 c = (digits[j >> 2] >> ((j & 3) * 2)) & 3u;
            ex[j] = g.tab[c];  // escaped values (c == 3) are overwritten below
            pos[n] = u16(j);
            n += c == 3;
        }
        int cur = 0;
        for (int s = 1; s <= 2; ++s) {
            if (cur + n > lim) return false;
            int next = 0;
            for (int j = 0; j < n; ++j, ++cur) {
                const u32 c = digit_at(pool, at + cur);
                ex[pos[j]] = g.tab[3 * s + (c & 3)];
                pos[next] = pos[j];
                next += c == 3;
            }
            n = next;
        }
        if (cur + 4 * n > lim) return false;
        for (int j = 0; j < n; ++j, cur += 4) {
            u32 v = 0;
            for (int k = 0; k < 4; ++k) v |= digit_at(pool, at + cur + k) << (2 * k);
            ex[pos[j]] = u8(v);
        }
    }
    for (u32 j = 0; j < W; ++j)
        dst[j] = u16(((rec[j] & 128u) << 8) | (rec[j] & 127u) | (u32(ex[j]) << 7));
    return true;
}

// Slot i of a contiguous engram-block-v1 block.
inline bool decode_row(const Geom& g, const u8* blk, u32 i, const u8* exc, u64 exc_count, u16* dst) {
    return decode_rec(g, blk + u64(i) * record_bytes(g), blk + dir_offset(g), i, exc, exc_count, dst);
}

}  // namespace engram
