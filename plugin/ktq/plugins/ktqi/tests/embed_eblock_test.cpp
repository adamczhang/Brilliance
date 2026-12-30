/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Dyluhn */
/* embed_eblock_test.cpp -- host unit tests of the ktq_eblock table: packed by the quantiser as
 * rad-convert drives it (bands of rows in order), read back by embed_lookup_eblock, bit for bit. */
#include "embed_eblock.h"
#include "ktq_eblock_codec.h"
#include "ktq_eblock_quant.h"
#include "rad_plugin.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define EB_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
};

/* BF16 rows whose exponents fall off as the Engram tables' do, with every kind of value that a
 * lossless coding must keep and a few rows of arbitrary bits, which become exception vectors. */
std::vector<uint16_t> make_rows(int64_t rows, int64_t cols, uint64_t seed, int64_t wild_every = 97) {
    Rng rng;
    rng.s ^= seed * 0x1234567;
    std::vector<uint16_t> t((size_t)(rows * cols));
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c) {
            const uint64_t u = rng.next();
            const int drop = u ? __builtin_ctzll(u) : 12;   /* geometric */
            uint32_t e = (uint32_t)(121 - std::min(drop, 12));
            if (wild_every && r % wild_every == wild_every - 1) e = (uint32_t)(u >> 40) & 255u;
            t[(size_t)(r * cols + c)] = (uint16_t)(((u >> 20) & 0x807fu) | e << 7);
        }
    static const uint16_t odd[] = { 0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0xffff, 0x7f81, 0x0001,
                                    0x807f, 0x7f7f };
    for (size_t i = 0; i < sizeof odd / sizeof odd[0]; ++i)
        t[(size_t)((int64_t)(i * 7919) % (rows * cols))] = odd[i];
    return t;
}

struct Packed {
    int64_t rows = 0, cols = 0, cap = 0;
    RadEncoding enc{};
    std::vector<uint8_t> codes, header, exc;
};

int pack(const std::vector<uint16_t>& t, int64_t rows, int64_t cols, int64_t band, double exc,
         Packed* p) {
    RadParam o[1] = { RAD_F64("exc", exc) };
    RadQuantWeight w{};
    w.name = "blk.1.engram_table.weight";
    w.rank = 2;
    w.shape[0] = w.rows = rows;
    w.shape[1] = w.cols = cols;
    p->rows = rows;
    p->cols = cols;
    int rc = kEblockQuant.encoding(o, 1, &w, &p->enc);
    if (rc != RAD_OK) return rc;
    EB_CHECK(rad_enc_valid(&p->enc) == 1);
    EB_CHECK(ktq_eblock_encoding_read(&p->enc, nullptr, &p->cap) == RAD_OK);
    EB_CHECK(kEblockQuant.row_block(o, 1, &w) == KTQ_EBLOCK_ROWS);
    p->codes.assign((size_t)(rows * ktq_eblock_row_bytes(cols)), 0xEE);
    p->header.assign(KTQ_EBLOCK_HEADER_BYTES, 0);
    p->exc.assign((size_t)(p->cap * (cols + 4)), 0);
    std::vector<float> f;
    for (int64_t r = 0; r < rows; r += band) {
        const int64_t n = std::min(band, rows - r);
        f.resize((size_t)(n * cols));
        for (int64_t i = 0; i < n * cols; ++i) {
            const uint32_t u = (uint32_t)t[(size_t)(r * cols + i)] << 16;
            std::memcpy(&f[(size_t)i], &u, 4);
        }
        void* planes[3] = { p->codes.data() + r * ktq_eblock_row_bytes(cols), p->header.data(),
                            p->exc.data() };
        rc = kEblockQuant.quantize(o, 1, &w, f.data(), r, n, planes);
        if (rc != RAD_OK) return rc;
        /* The converter decodes every band as soon as it is packed, the band its whole table. */
        RadQuantWeight bw = w;
        bw.shape[0] = bw.rows = n;
        std::vector<float> back((size_t)(n * cols));
        EB_CHECK(kEblockQuant.decode(&p->enc, &bw, planes, 0, n, back.data()) == RAD_OK);
        EB_CHECK(std::memcmp(back.data(), f.data(), back.size() * 4) == 0);
    }
    return RAD_OK;
}

RadTensor tensor(void* data, uint32_t dt, int64_t d0, int64_t d1, int64_t pitch = 0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = d1 ? 2 : 1;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[0] = d1 ? (pitch ? pitch : d1) : 1;
    t.stride[1] = d1 ? 1 : 0;
    return t;
}

struct Call {
    RadParam  p[5];
    RadTensor t[EMBED_EBLOCK_N_OPD] = {};
    RadArgs   a{};
    Call(const Packed& k, void* tok, uint32_t tok_dt, int64_t M, void* x, uint32_t x_dt)
        : p{ RAD_INT("M", M), RAD_INT("n_embd", k.cols), RAD_INT("n_vocab", k.rows),
             RAD_STR("dtype", x_dt == RAD_F32 ? "f32" : "bf16"), RAD_INT("vocab_offset", 0) } {
        t[EMBED_EBLOCK_TOKENS] = tensor(tok, tok_dt, M, 0);
        t[EMBED_EBLOCK_CODES] = tensor((void*)k.codes.data(), RAD_U11, k.rows, k.cols);
        t[EMBED_EBLOCK_HEADER] = tensor((void*)k.header.data(), RAD_U8, 1, KTQ_EBLOCK_HEADER_BYTES);
        t[EMBED_EBLOCK_EXC] = tensor((void*)k.exc.data(), RAD_U8, k.cap, k.cols + 4);
        t[EMBED_EBLOCK_X] = tensor(x, x_dt, M, k.cols);
        a.p = p;
        a.n_p = 5;
        a.t = t;
        a.n_t = EMBED_EBLOCK_N_OPD;
        a.world_size = 1;
    }
    int run() { return embed_eblock_host_launch(&a, nullptr); }
};

int look(const Packed& k, std::vector<int32_t> ids, std::vector<uint16_t>* x,
         std::vector<int32_t>* ahead = nullptr) {
    x->assign(ids.size() * (size_t)k.cols, 0xBEEF);
    Call c(k, ids.data(), RAD_I32, (int64_t)ids.size(), x->data(), RAD_BF16);
    if (ahead)
        c.t[EMBED_EBLOCK_AHEAD] = tensor(ahead->data(), RAD_I32, (int64_t)ahead->size() / 16, 16);
    return c.run();
}

bool same(const std::vector<uint16_t>& t, int64_t cols, const std::vector<int32_t>& ids,
          const std::vector<uint16_t>& x) {
    for (size_t m = 0; m < ids.size(); ++m)
        for (int64_t c = 0; c < cols; ++c) {
            const uint16_t want = ids[m] < 0 ? 0 : t[(size_t)(ids[m] * cols + c)];
            if (x[m * (size_t)cols + (size_t)c] != want) return false;
        }
    return true;
}

std::vector<int32_t> some_ids(int64_t rows, size_t n) {
    Rng rng;
    std::vector<int32_t> ids(n);
    for (int32_t& i : ids) i = (int32_t)(rng.next() % (uint64_t)rows);
    return ids;
}

void test_lookup(int64_t rows, int64_t cols, int64_t band) {
    const std::vector<uint16_t> t = make_rows(rows, cols, (uint64_t)(rows + cols));
    Packed k;
    EB_CHECK(pack(t, rows, cols, band, 0.05, &k) == RAD_OK);
    std::vector<uint16_t> x;

    std::vector<int32_t> all((size_t)rows);
    for (int64_t r = 0; r < rows; ++r) all[(size_t)r] = (int32_t)r;
    EB_CHECK(look(k, all, &x) == RAD_OK && same(t, cols, all, x));

    /* First, last, both sides of a block boundary, duplicates, negative ids; one thread and many. */
    std::vector<int32_t> ids = { 0, (int32_t)rows - 1, 0, -1, (int32_t)rows - 1, -7 };
    for (int64_t b = KTQ_EBLOCK_ROWS; b < rows; b += KTQ_EBLOCK_ROWS) {
        ids.push_back((int32_t)b - 1);
        ids.push_back((int32_t)b);
        ids.push_back((int32_t)b);
        if (ids.size() > 150) break;
    }
    EB_CHECK(look(k, ids, &x) == RAD_OK && same(t, cols, ids, x));
    for (int i = 0; i < 3; ++i) ids.insert(ids.end(), ids.begin(), ids.end());
    EB_CHECK(look(k, ids, &x) == RAD_OK && same(t, cols, ids, x));

    /* f32 rows with a pitch, 64-bit ids. */
    std::vector<int64_t> wide = { rows - 1, 0, -1 };
    std::vector<float> xf((size_t)(3 * (cols + 5)), 7.0f);
    Call c(k, wide.data(), RAD_I64, 3, xf.data(), RAD_F32);
    c.t[EMBED_EBLOCK_X] = tensor(xf.data(), RAD_F32, 3, cols, cols + 5);
    EB_CHECK(c.run() == RAD_OK);
    for (int m = 0; m < 3; ++m)
        for (int64_t j = 0; j < cols + 5; ++j) {
            uint32_t got, seven;
            const float s = 7.0f;
            std::memcpy(&got, &xf[(size_t)(m * (cols + 5) + j)], 4);
            std::memcpy(&seven, &s, 4);
            const uint32_t want = j >= cols ? seven
                                : wide[m] < 0 ? 0u
                                              : (uint32_t)t[(size_t)(wide[m] * cols + j)] << 16;
            EB_CHECK(got == want);
        }

    /* x as [T, heads * n_embd], the Engram's rows. */
    std::vector<int32_t> heads = some_ids(rows, 32);
    x.assign(32 * (size_t)cols, 0);
    Call h(k, heads.data(), RAD_I32, 32, x.data(), RAD_BF16);
    h.t[EMBED_EBLOCK_TOKENS] = tensor(heads.data(), RAD_I32, 2, 16);
    h.t[EMBED_EBLOCK_X] = tensor(x.data(), RAD_BF16, 2, 16 * cols);
    EB_CHECK(h.run() == RAD_OK && same(t, cols, heads, x));

    /* An id past the table is refused; under tensor parallelism it is another rank's row. */
    std::vector<int32_t> past = { 0, (int32_t)rows };
    EB_CHECK(look(k, past, &x) == RAD_E_INVAL);
    x.assign(2 * (size_t)cols, 0xBEEF);
    Call r(k, past.data(), RAD_I32, 2, x.data(), RAD_BF16);
    r.a.world_size = 2;
    EB_CHECK(r.run() == RAD_OK && same(t, cols, { 0, -1 }, x));
}

void test_damage() {
    const int64_t rows = 200, cols = 96;
    const std::vector<uint16_t> t = make_rows(rows, cols, 5, 10);
    Packed k;
    EB_CHECK(pack(t, rows, cols, 96, 0.2, &k) == RAD_OK);
    ktq_eblock::Header h;
    EB_CHECK(ktq_eblock::header_read(k.header.data(), &h) == RAD_OK && h.exceptions >= 20);
    std::vector<uint16_t> x;

    /* Any one damaged byte of a block, whole or the last partial one, refuses every row of it and
     * no row of another. */
    const int64_t bb = KTQ_EBLOCK_ROWS * ktq_eblock_row_bytes(cols);
    for (int64_t blk : { (int64_t)3, rows / KTQ_EBLOCK_ROWS }) {
        const int64_t lo = blk * bb, hi = std::min((int64_t)k.codes.size(), lo + bb);
        for (int64_t i = lo; i < hi; ++i) {
            k.codes[(size_t)i] ^= (uint8_t)(1u << (i % 8));
            EB_CHECK(look(k, { (int32_t)(blk * KTQ_EBLOCK_ROWS + i % (rows % 16)) }, &x) == RAD_E_FORMAT);
            k.codes[(size_t)i] ^= (uint8_t)(1u << (i % 8));
        }
    }
    k.codes[(size_t)(3 * bb)] ^= 1;
    EB_CHECK(look(k, { 47, 64 }, &x) == RAD_OK && same(t, cols, { 47, 64 }, x));
    EB_CHECK(look(k, { 47, 48, 64 }, &x) == RAD_E_FORMAT);
    k.codes[(size_t)(3 * bb)] ^= 1;
    /* A whole block in another's place passes its own check and is not caught here: the container's
     * plane offsets, not the block, say which row it holds. */

    for (size_t i = 0; i < k.header.size(); ++i) {
        k.header[i] ^= 4;
        EB_CHECK(look(k, { 0 }, &x) == RAD_E_FORMAT);
        k.header[i] ^= 4;
    }
    /* Exception vector 0 belongs to row 9, the first of the rows of arbitrary bits. */
    for (int64_t i = 0; i < cols + 4; ++i) {
        k.exc[(size_t)i] ^= 16;
        EB_CHECK(look(k, { 9 }, &x) == RAD_E_FORMAT);
        EB_CHECK(look(k, { 8 }, &x) == RAD_OK && same(t, cols, { 8 }, x));
        k.exc[(size_t)i] ^= 16;
    }
    /* A conversion that stopped half way. */
    Packed half = k;
    h.rows_done = 96;
    ktq_eblock::header_write(h, half.header.data());
    EB_CHECK(look(half, { 0 }, &x) == RAD_E_FORMAT);
    /* Another table's header, and operands of the wrong shape. */
    Packed other;
    EB_CHECK(pack(t, 192, cols, 192, 0.2, &other) == RAD_OK);
    half.header = other.header;
    EB_CHECK(look(half, { 0 }, &x) == RAD_E_SHAPE);
    std::vector<int32_t> id = { 0 };
    x.assign((size_t)cols, 0);
    Call c(k, id.data(), RAD_I32, 1, x.data(), RAD_BF16);
    EB_CHECK(c.run() == RAD_OK);
    c.t[EMBED_EBLOCK_CODES].dtype = RAD_U8;
    EB_CHECK(c.run() == RAD_E_DTYPE);
    c.t[EMBED_EBLOCK_CODES].dtype = RAD_U11;
    c.t[EMBED_EBLOCK_CODES].shape[0] -= 1;
    EB_CHECK(c.run() == RAD_E_SHAPE);
    c.t[EMBED_EBLOCK_CODES].shape[0] += 1;
    c.t[EMBED_EBLOCK_EXC].data = nullptr;
    EB_CHECK(c.run() == RAD_E_INVAL);
}

void test_quantiser() {
    const int64_t rows = 128, cols = 96;
    const std::vector<uint16_t> t = make_rows(rows, cols, 9, 0);
    RadParam o[1] = { RAD_F64("exc", 0.0) };
    RadQuantWeight w{};
    w.name = "t";
    w.rank = 2;
    w.shape[0] = w.rows = rows;
    w.shape[1] = w.cols = cols;
    std::vector<float> f((size_t)(rows * cols), 1.5f);
    Packed k;
    EB_CHECK(pack(t, rows, cols, rows, 0.0, &k) == RAD_OK);
    void* planes[3] = { k.codes.data(), k.header.data(), k.exc.data() };
    /* A value BF16 cannot hold. */
    f[777] = 1.0f + 1.0f / 4096;
    EB_CHECK(kEblockQuant.quantize(o, 1, &w, f.data(), 0, rows, planes) == RAD_E_DTYPE);
    /* A band out of order, a band that splits a block. */
    f[777] = 1.5f;
    EB_CHECK(kEblockQuant.quantize(o, 1, &w, f.data(), 0, 64, planes) == RAD_OK);
    EB_CHECK(kEblockQuant.quantize(o, 1, &w, f.data(), 80, 48, planes) == RAD_E_STATE);
    EB_CHECK(kEblockQuant.quantize(o, 1, &w, f.data(), 0, 20, planes) == RAD_E_SHAPE);
    /* Too many exceptions: the capacity is at least 1024, so more rows of arbitrary bits. */
    const std::vector<uint16_t> wild = make_rows(4096, cols, 11, 1);
    EB_CHECK(pack(wild, 4096, cols, 1024, 0.0, &k) == RAD_E_NOMEM);
    EB_CHECK(pack(wild, 4096, cols, 1024, 1.0, &k) == RAD_OK);
    std::vector<uint16_t> x;
    const std::vector<int32_t> ids = some_ids(4096, 500);
    EB_CHECK(look(k, ids, &x) == RAD_OK && same(wild, cols, ids, x));
    /* Shapes and options. */
    RadEncoding e{};
    w.shape[1] = w.cols = 100;
    EB_CHECK(kEblockQuant.encoding(o, 1, &w, &e) == RAD_E_SHAPE);
    w.shape[1] = w.cols = 96;
    o[0] = RAD_F64("exc", 1.5);
    EB_CHECK(kEblockQuant.encoding(o, 1, &w, &e) == RAD_E_INVAL);
    o[0] = RAD_F64("group", 0.0);
    EB_CHECK(kEblockQuant.encoding(o, 1, &w, &e) == RAD_E_INVAL);
    /* A decoder of another scheme passes on. */
    RadEncoding plain{};
    EB_CHECK(kEblockQuant.decode(&plain, &w, planes, 0, 1, f.data()) == RAD_E_UNSUPPORTED);
}

/* The table in a mapped file, as the engine maps a container: disk and ram placement and the ids of
 * a later call, none of which may change a value. */
void test_placement() {
    const int64_t rows = 40000, cols = 96;
    const std::vector<uint16_t> t = make_rows(rows, cols, 21);
    Packed k;
    EB_CHECK(pack(t, rows, cols, 8192, 0.05, &k) == RAD_OK);
    char path[] = "embed_eblock_test.XXXXXX";
    const int fd = ::mkstemp(path);
    EB_CHECK(fd >= 0);
    const size_t skip = 64;   /* a plane need not start on a page */
    EB_CHECK(::pwrite(fd, k.codes.data(), k.codes.size(), (off_t)skip) == (ssize_t)k.codes.size());
    const size_t len = k.codes.size() + skip;
    void* map = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    EB_CHECK(map != MAP_FAILED);
    ::madvise(map, len, MADV_RANDOM);

    for (const char* mode : { "disk", "ram" }) {
#ifdef _WIN32
        if (std::strcmp(mode, "ram") == 0) {
            const RadParam p[] = { RAD_STR("option.engram-placement", mode) };
            void* h = nullptr;
            EB_CHECK(embed_eblock_init(p, 1, 0, 1, &h) == RAD_E_UNSUPPORTED && !h);
            continue;
        }
#endif
        const RadParam o[] = { RAD_STR("option.engram-placement", mode) };
        void* inst = nullptr;
        EB_CHECK(embed_eblock_init(o, 1, 0, 1, &inst) == RAD_OK && inst);
        for (int round = 0; round < 20; ++round) {
            std::vector<int32_t> ids = some_ids(rows, round % 2 ? 4096 : 64);
            std::vector<int32_t> ahead = some_ids(rows, 2048);
            for (int32_t& i : ids) i = (int32_t)((i + round * 977) % rows);
            std::vector<uint16_t> x(ids.size() * (size_t)cols);
            Call c(k, ids.data(), RAD_I32, (int64_t)ids.size(), x.data(), RAD_BF16);
            c.t[EMBED_EBLOCK_CODES].data = (char*)map + skip;
            c.t[EMBED_EBLOCK_AHEAD] = tensor(ahead.data(), RAD_I32, 128, 16);
            EB_CHECK(c.run() == RAD_OK && same(t, cols, ids, x));
        }
        embed_eblock_fini(inst);
    }
    const RadParam bad[] = { RAD_STR("option.engram-placement", "bogus") };
    void* inst = nullptr;
    EB_CHECK(embed_eblock_init(bad, 1, 0, 1, &inst) == RAD_E_INVAL && !inst);
    ::munmap(map, len);
    ::close(fd);
    EB_CHECK(std::remove(path) == 0);
}

void test_hooks() {
    RadEncoding e{}, plain{};
    EB_CHECK(ktq_eblock_encoding_make(96, 1024, &e) == RAD_OK);
    const RadParam p[] = { RAD_INT("M", 64), RAD_INT("n_embd", 96), RAD_INT("n_vocab", 1000),
                           RAD_STR("dtype", "bf16") };
    const int planes[] = { KTQ_EBLOCK_PLANE_CODES, KTQ_EBLOCK_PLANE_HEADER, KTQ_EBLOCK_PLANE_EXC };
    for (int i = 0; i < 3; ++i) {
        const int opd = EMBED_EBLOCK_CODES + i;
        EB_CHECK(embed_eblock_layout(p, 4, opd, &e, &planes[i], nullptr, 0, nullptr) == RAD_E_UNSUPPORTED);
        EB_CHECK(embed_eblock_layout(p, 4, opd, &e, &planes[(i + 1) % 3], nullptr, 0, nullptr) == RAD_E_SHAPE);
        EB_CHECK(embed_eblock_layout(p, 4, opd, &plain, &planes[i], nullptr, 0, nullptr) == RAD_E_DTYPE);
    }
    for (int i = 0; i < EMBED_EBLOCK_N_OPD; ++i) {
        RadOpdDesc d{};
        EB_CHECK(embed_eblock_shape(p, 4, i, &d) == RAD_OK && d.dtype != RAD_DT_INVALID);
    }
    /* The check is the same with and without the CPU's crc32. */
    std::vector<uint8_t> b(2200);
    Rng rng;
    for (uint8_t& v : b) v = (uint8_t)rng.next();
    for (size_t n = 0; n < b.size(); n += 1 + n / 7) {
#if defined(__x86_64__)
        if (__builtin_cpu_supports("sse4.2"))
            EB_CHECK(ktq_eblock::check_sse42(b.data(), n) == ktq_eblock::check_soft(b.data(), n));
#endif
        EB_CHECK(ktq_eblock::check_of(b.data(), n) == ktq_eblock::check_soft(b.data(), n));
    }
    const char* nine = "123456789";   /* one lane's worth of CRC32C against the published value */
    uint32_t c = ~0u;
    for (int i = 0; i < 9; ++i) c = (c >> 8) ^ ktq_eblock::kCrc.t[0][(c ^ (uint8_t)nine[i]) & 255u];
    EB_CHECK(~c == 0xE3069283u);
}

void test_avx2_vs_scalar() {
    using namespace ktq_eblock;
    for (u32 W : { 48u, 64u, 96u, 128u, 256u, 512u }) {
        const u32 nblk = 3, rows = nblk * KTQ_EBLOCK_ROWS;
        std::vector<u16> src((size_t)rows * W);
        uint32_t st = 0x1234567u + W;
        for (u16& v : src) {
            st = st * 1664525u + 1013904223u;
            const u32 r = st >> 8;
            const u8 e = (u8)((r % 13 == 0) ? (r >> 5) : 120 + (r % 8));
            v = u16(((r & 0x80) << 8) | (r & 0x7f) | ((u32)e << 7));
        }
        u64 hist[256] = {};
        for (u16 v : src) ++hist[v >> 7];
        u8 tab[12];
        choose_tab(hist, tab);
        Header h;
        h.width = W;
        std::memcpy(h.tab, tab, 12);
        h.rows = rows;
        h.rows_done = rows;
        h.exceptions = 0;
        h.exc_cap = 1024;
        u8 hdr[KTQ_EBLOCK_HEADER_BYTES];
        header_write(h, hdr);
        Header rh;
        EB_CHECK(header_read(hdr, &rh) == RAD_OK);
        const Geom g = geom_of(W, KTQ_EBLOCK_ROWS, tab);
        const engram::Ranks rk(g);
        std::vector<u8> codes((size_t)rows * ktq_eblock_row_bytes(W), 0);
        std::vector<u8> exc((size_t)h.exc_cap * (W + 4), 0);
        for (u32 b = 0; b < nblk; ++b) {
            u8* blk = codes.data() + (size_t)b * KTQ_EBLOCK_ROWS * ktq_eblock_row_bytes(W);
            (void)engram::pack_block(g, rk, src.data() + (size_t)b * KTQ_EBLOCK_ROWS * W,
                                     KTQ_EBLOCK_ROWS, blk);
            seal_block(blk, (u64)KTQ_EBLOCK_ROWS * ktq_eblock_row_bytes(W));
        }
        Table t(rh, codes.data(), exc.data(), rows);
        for (u32 r = 0; r < rows; ++r) {
            EB_CHECK(t.block_ok(r / KTQ_EBLOCK_ROWS));
            const u32 i = r % KTQ_EBLOCK_ROWS;
            const u8* blk = t.block(r / KTQ_EBLOCK_ROWS);
            const bool is_exc = !blk[engram::dir_offset(t.geom(r / KTQ_EBLOCK_ROWS)) + i];
            u16 got[KTQ_EBLOCK_MAX_WIDTH] = {}, want[KTQ_EBLOCK_MAX_WIDTH] = {};
            const bool ok_avx = t.row(r, got);
            const bool ok_scalar =
                engram::decode_row(t.geom(r / KTQ_EBLOCK_ROWS), blk, i, nullptr, 0, want);
            if (is_exc) {
                EB_CHECK(!ok_avx && !ok_scalar);
                continue;
            }
            EB_CHECK(ok_avx && ok_scalar);
            EB_CHECK(std::memcmp(got, want, W * 2) == 0);
            EB_CHECK(std::memcmp(got, src.data() + (size_t)r * W, W * 2) == 0);
        }
    }
}

}  // namespace

int main() {
    test_lookup(1007, 96, 1007);
    test_lookup(5000, 96, 1024);
    test_lookup(4096, 96, 512);
    test_lookup(3, 96, 16);
    test_lookup(333, 48, 64);
    test_lookup(100, 1024, 48);
    test_damage();
    test_quantiser();
    test_placement();
    test_hooks();
    test_avx2_vs_scalar();
    std::printf("embed_eblock_test: all checks passed\n");
    return 0;
}
