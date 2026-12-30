/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* heph_record_test.c -- the HEPH record on the host. Random labels at every rate and ring: labels -> planes -> MXFP4 against a decoder written here from the
 * definition alone (one closed run of the state over the ring, no words), labels found again from the MXFP4 values, half-word pairs, exponents, code lines, encodings, pieces of a weight cut by columns. */
#include "rad_encoding.h"
#include "heph_record.h"

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 20); }
static int bad;
#define CHECK(x, ...) do { if (!(x)) { ++bad; printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #x); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* Pieces of 4096 down to 128 columns, cut from the planes, decode to the same columns of the whole weight. */
static void test_slices(void) {
    enum { R = 16, C = 4096 };
    static uint8_t lab[R * C], codes[R * C / 2], sc[R * C / 32], e8[R * C / 32], ex[R * 64], sx[R * 64], c2[R * C / 2], s2[R * C / 32];
    static uint32_t w[R * C / 128 * 16], sw[R * C / 128 * 16];
    int r4, ring, i, r, S, c0, n = 0, wrong = 0;
    for (r4 = 8; r4 <= HEPH_RAW; ++r4) for (ring = 1; ring <= (r4 == HEPH_RAW ? 1 : 4); ring *= 2) {
        const HephCode* c = heph_code_of(r4);
        const int64_t rw = heph_row_words(C, r4);
        if (c) {
            for (i = 0; i < R * C; ++i) { const HephPhase* h = &c->ph[(i & 3) % c->phases]; lab[i] = (uint8_t)(rnd() & ((1u << (h->coded + h->free)) - 1)); }
            CHECK(!heph_pack_labels(c, R, C, lab, w), "pack");
        } else for (i = 0; i < R * rw; ++i) w[i] = rnd();
        for (i = 0; i < R * C / 32; ++i) e8[i] = (uint8_t)(100 + rnd() % 4);
        CHECK(!heph_pack_exps(R, C, e8, ex) && !heph_decode(c, ring, R, C, w, ex, codes, sc), "decode");
        for (S = C; S >= 128; S /= 2) for (c0 = 0; c0 < C; c0 += S, ++n) {
            const int64_t srw = heph_row_words(S, r4);
            for (r = 0; r < R; ++r) memcpy(sw + r * srw, w + r * rw + c0 / 128 * r4, (size_t)srw * 4);
            CHECK(!heph_exps_slice(R, C, c0, S, ex, sx) && !heph_decode(c, ring, R, S, sw, sx, c2, s2), "%d columns at %d", S, c0);
            for (r = 0; r < R; ++r) wrong += memcmp(c2 + r * S / 2, codes + r * C / 2 + c0 / 2, S / 2) || memcmp(s2 + r * S / 32, sc + r * C / 32 + c0 / 32, S / 32);
        }
    }
    CHECK(!wrong, "%d rows of %d pieces differ from the whole weight's", wrong, n);
    CHECK(heph_exps_slice(R, C, 64, 128, ex, sx) == -1 && heph_exps_slice(R, C, 3968, 256, ex, sx) == -1, "a piece that can't be cut is");
    CHECK(heph_exps_slice(R, C, 1920, 256, ex, sx) == 0, "a piece straddling 2048 now cuts (per-step offset)");
    printf("%d pieces of 4096 to 128 columns\n", n);
}

/* Segment geometry: 7168/4 = 1792 = 7*256 (not divisible by 512/1024/2048), 7168 -> 1024,
 * 3584 -> 1024, 896 -> 256. Round-trip pack/decode at each segment, and slice_seg of a 7168
 * e2s1024 row at TP4 offsets decodes to the same columns. */
static void test_seg(void) {
    CHECK(heph_best_seg(1792) == 256 && heph_best_seg(7168) == 1024 && heph_best_seg(3584) == 512 && heph_best_seg(896) == 128 && heph_best_seg(768) == 256 && heph_best_seg(2048) == 2048 && heph_best_seg(192) == 0 && heph_best_seg(100) == 0, "best_seg");
    CHECK(heph_shard_seg(7168, 4) == 256 && heph_shard_seg(7168, 2) == 512 && heph_shard_seg(7168, 1) == 1024 && heph_shard_seg(7168, 8) == 128 && heph_shard_seg(7168, 3) == 0, "shard_seg");
    CHECK(heph_exp_bytes_seg(1792, 2048) == 15 && heph_exp_bytes_seg(1792, 1024) == 16 && heph_exp_bytes_seg(1792, 512) == 18 && heph_exp_bytes_seg(1792, 256) == 21 && heph_exp_bytes_seg(7168, 1024) == 63 && heph_exp_bytes_seg(7168, 2048) == 60, "exp_bytes_seg");
    CHECK(heph_exp_bytes_seg(1792, 256) == heph_best_exp_bytes(1792), "best_exp_bytes");
    CHECK(heph_exp_src_cols_seg(heph_exp_bytes_seg(1792, 512), 512) == 1792 && heph_exp_src_cols_seg(heph_exp_bytes_seg(1792, 256), 256) == 1792 && heph_exp_src_cols(heph_exp_bytes(1792)) == 1792, "exp_src_cols_seg");
    { char b[32]; CHECK(heph_scheme_for_seg(512, b, sizeof b) && !strcmp(b, "heph.d1/mxfp4/e2s512") && heph_seg_of_scheme(b) == 512 && heph_seg_of_scheme("heph.d1/mxfp4/e2s2048") == 2048 && heph_seg_of_scheme("heph.d1/mxfp4/e2s96") == 0 && heph_seg_of_scheme("heph.d2/mxfp4/e2s256") == 0, "scheme"); }
    enum { R = 4, C = 1792 };
    static uint32_t w[R * C / 128 * 16];
    static uint8_t e8[R * C / 32], ex[R * 28], ex2[R * 21], c2[R * C / 2], s2[R * C / 32];
    int seg, r4, i, r;
    for (seg = 128; seg <= 2048; seg <<= 1) {
        for (i = 0; i < R * C / 32; ++i) e8[i] = (uint8_t)(100 + rnd() % 4);
        CHECK(heph_pack_exps_seg(R, C, seg, e8, ex) == 0, "pack seg %d", seg);
        for (r4 = 8; r4 <= 16; ++r4) {
            const HephCode* c = heph_code_of(r4);
            for (i = 0; i < R * C / 128 * r4; ++i) w[i] = rnd();
            CHECK(heph_decode_seg(c, 1, R, C, seg, w, ex, c2, s2) == 0 && !memcmp(e8, s2, sizeof e8), "decode seg %d r4 %d", seg, r4);
            if (c) { /* re-pack from the decoded labels at another segment: scales round-trip */
                CHECK(heph_pack_exps_seg(R, C, 256, s2, ex2) == 0 && heph_decode_seg(c, 1, R, C, 256, w, ex2, c2, s2) == 0 && !memcmp(e8, s2, sizeof e8), "repack 256 seg %d", seg); }
        }
    }
    /* 7168 e2s1024: TP4 slices at 0/1792/3584/5376 decode to the whole's columns. */
    enum { W = 7168 };
    static uint8_t we8[2 * W / 32], wex[2 * 63], wsc[2 * W / 32], wcodes[2 * W / 2], sx[2 * 16], sc2[2 * 1792 / 32], c3[2 * 1792 / 2];
    static uint32_t ww[2 * W / 128 * 12], sw[2 * 1792 / 128 * 12];
    for (i = 0; i < 2 * W / 32; ++i) we8[i] = (uint8_t)(100 + rnd() % 4);
    CHECK(heph_pack_exps_seg(2, W, 1024, we8, wex) == 0, "7168 pack");
    const HephCode* c = heph_code_of(12);
    for (i = 0; i < 2 * W / 128 * 12; ++i) ww[i] = rnd();
    CHECK(heph_decode_seg(c, 1, 2, W, 1024, ww, wex, wcodes, wsc) == 0, "7168 decode");
    int c0, wrong = 0;
    for (c0 = 0; c0 < W; c0 += 1792) {
        for (r = 0; r < 2; ++r) memcpy(sw + r * (1792 / 128 * 12), ww + r * (W / 128 * 12) + c0 / 128 * 12, (size_t)(1792 / 128 * 12) * 4);
        CHECK(heph_exps_slice_seg(2, W, 1024, c0, 1792, wex, sx) == 0, "slice %d", c0);
        CHECK(heph_decode_seg(c, 1, 2, 1792, 1024, sw, sx, c3, sc2) == 0, "slice decode %d", c0);
        for (r = 0; r < 2; ++r) wrong += memcmp(c3 + r * 1792 / 2, wcodes + r * W / 2 + c0 / 2, 1792 / 2) || memcmp(sc2 + r * 1792 / 32, wsc + r * W / 32 + c0 / 32, 1792 / 32);
    }
    CHECK(!wrong, "%d TP4 slices differ", wrong);
    /* encoding round-trip: e2s256 for 1792, e2s2048 unchanged for 768/2048 */
    { RadEncoding e; HephWeight h; const char* why;
      CHECK(heph_encoding_make_seg(12, 2, 128, 1792, 0, &e) == RAD_OK && !strcmp(e.scheme, "heph.d1/mxfp4/e2s256") && e.plane[2].extent[1] == 21 && heph_encoding_read(&e, &h, &why) == RAD_OK && h.seg == 256, "1792 encoding %s", why ? why : "");
      CHECK(heph_encoding_make(12, 2, 128, 1792, &e) == RAD_OK && !strcmp(e.scheme, HEPH_SCHEME_FULL) && e.plane[2].extent[1] == 15 && heph_encoding_read(&e, &h, &why) == RAD_OK && h.seg == 2048, "legacy 1792");
      CHECK(heph_encoding_make_seg(12, 2, 128, 1792, 512, &e) == RAD_OK && !strcmp(e.scheme, "heph.d1/mxfp4/e2s512") && e.plane[2].extent[1] == 18 && heph_encoding_read(&e, &h, &why) == RAD_OK && h.seg == 512, "explicit 512");
      CHECK(heph_encoding_make_seg(12, 2, 128, 1792, 96, &e) != RAD_OK, "bad seg"); }
    /* Bank/rows consistency: decl row bytes for (F_full, seg) and dev sub-seg slices from a
     * non-2048 source decode identically. 7168@1024 -> 63B, 3584@512 -> 35B, 1792@256 -> 21B. */
    CHECK(heph_exp_bytes_seg(7168, 1024) == 63 && heph_exp_bytes_seg(3584, 512) == 35 && heph_exp_bytes_seg(1792, 256) == 21 && heph_exp_bytes_seg(2048, 2048) == 17, "bank decl bytes");
    enum { W2 = 3584 };
    static uint8_t e8b[2 * W2 / 32], exb[2 * 35], wb[2 * W2 / 32], sb[2 * W2 / 2];
    static uint32_t wwb[2 * W2 / 128 * 12], swb[2 * 1792 / 128 * 12];
    static uint8_t sxb[2 * 21], scb[2 * 1792 / 32], cb[2 * 1792 / 2];
    for (i = 0; i < 2 * W2 / 32; ++i) e8b[i] = (uint8_t)(100 + rnd() % 4);
    for (i = 0; i < 2 * W2 / 128 * 12; ++i) wwb[i] = rnd();
    CHECK(heph_pack_exps_seg(2, W2, 512, e8b, exb) == 0 && heph_decode_seg(c, 1, 2, W2, 512, wwb, exb, sb, wb) == 0, "3584@512 pack/decode");
    int wrong2 = 0;
    for (int c0 = 0; c0 < W2; c0 += 1792) {
        for (r = 0; r < 2; ++r) memcpy(swb + r * (1792 / 128 * 12), wwb + r * (W2 / 128 * 12) + c0 / 128 * 12, (size_t)(1792 / 128 * 12) * 4);
        CHECK(heph_exps_subseg_slice_seg(2, W2, 512, c0, 1792, exb, sxb) == 0, "subseg from 512 at %d", c0);
        CHECK(heph_decode_seg(c, 1, 2, 1792, 256, swb, sxb, cb, scb) == 0, "subseg decode %d", c0);
        for (r = 0; r < 2; ++r) wrong2 += memcmp(cb + r * 1792 / 2, sb + r * W2 / 2 + c0 / 2, 1792 / 2) || memcmp(scb + r * 1792 / 32, wb + r * W2 / 32 + c0 / 32, 1792 / 32);
    }
    CHECK(!wrong2, "%d subseg-from-512 slices differ", wrong2);
    printf("segment geometry + e2s128..2048 round-trips + 7168 TP4 slices + bank/rows seg consistency\n");
}

int main(void) { test_seg();
    enum { R = 8, C = 768 };
    static uint8_t lab[R * C], codes[R * C / 2], again[R * C / 2], e8[R * C / 32], e2[R * C / 32], ex[R * 8], l2[R * C];
    static uint32_t w[R * C / 128 * 16], w2[R * C / 128 * 16];
    char line[HEPH_LINE], key[HEPH_LINE];
    void* work = malloc(heph_find_work());
    int r4, ring, i, r, b, p;
    for (r4 = 8; r4 < 16; ++r4) {
        const HephCode* c = heph_code_of(r4);
        HephCode q;
        uint8_t lay[8];
        int tail, half, bits = 0, nw = heph_layout(c, lay, &tail, &half);
        CHECK(c->r4 == r4 && nw == heph_block_words(r4) && half == (r4 & 1) && tail <= 4, "rate %g", r4 / 4.0);
        for (i = 0; i < 4; ++i) bits += c->ph[i % c->phases].coded + c->ph[i % c->phases].free;
        CHECK(bits == r4, "%d", bits);
        CHECK(!heph_code_parse(heph_code_text(c, line), &q) && heph_code_tag(&q) == heph_code_tag(c), "%s", line);
        strcpy(key, line); key[strlen(key) - 1] ^= 1;
        CHECK(heph_code_parse(key, &q) || heph_code_tag(&q) != heph_code_tag(c), "a changed line keeps its tag");
        for (ring = 1; ring <= 4; ring *= 2) {
            memset(w, 0xFF, sizeof w);
            for (i = 0; i < R * C; ++i) { const HephPhase* h = &c->ph[(i & 3) % c->phases]; lab[i] = (uint8_t)(rnd() & ((1u << (h->coded + h->free)) - 1)); }
            CHECK(!heph_pack_labels(c, R, C, lab, w), "pack");
            for (i = 0; i < R * C / 32; ++i) e8[i] = (uint8_t)(100 + rnd() % 4);
            CHECK(!heph_pack_exps(R, C, e8, ex) && !heph_decode(c, ring, R, C, w, ex, codes, e2) && !memcmp(e8, e2, sizeof e8), "exponents");
            for (r = 0; r < R; r += ring) for (b = 0; b < C / 64; ++b) {
                unsigned s = 0;
                int wrong = 0;
                for (p = -12; p < 64 * ring; ++p) {
                    const int t = (p + 64 * ring) % (64 * ring), l = lab[(r + t / 64) * C + b * 64 + t % 64], x = heph_col(t % 64);
                    const HephPhase* h = &c->ph[(t & 3) % c->phases];
                    s = (s << h->coded | (l & ((1u << h->coded) - 1))) & 4095;
                    if (p >= 0) wrong += heph_code_value(h, s, l >> h->coded) != (codes[(r + t / 64) * (C / 2) + b * 32 + x / 2] >> 4 * (x & 1) & 15);
                }
                CHECK(!wrong, "rate %g ring %d row %d block %d: %d of %d", r4 / 4.0, ring, r, b, wrong, 64 * ring);
            }
            if (r4 > 13) { /* the search is slow on random labels at the top rates: one ring row */ CHECK(!heph_find_labels(c, ring, ring, C, codes, l2, work), "labels"); r = ring; }
            else { CHECK(!heph_find_labels(c, ring, R, C, codes, l2, work), "labels"); r = R; }
            heph_pack_labels(c, r, C, l2, w2);
            heph_decode(c, ring, r, C, w2, ex, again, 0);
            for (i = p = 0; i < r * C; ++i) { const int a = codes[i / 2] >> 4 * (i & 1) & 15, d = again[i / 2] >> 4 * (i & 1) & 15; p += a != d && !(a % 8 == 0 && d % 8 == 0); }
            CHECK(!p, "rate %g ring %d: %d weights differ after finding the labels", r4 / 4.0, ring, p);
            codes[5] ^= 0x07; codes[70] ^= 0x70; codes[200] ^= 0x33;
            CHECK(heph_find_labels(c, ring, ring, C, codes, l2, work) > 0 || r4 > 14, "a changed weight is accepted at rate %g", r4 / 4.0);
        }
    }
    for (i = 0; i < R * C / 32; ++i) e8[i] = (uint8_t)(100 + rnd() % 6);
    CHECK(heph_pack_exps(R, C, e8, ex) == -1, "exponents 5 apart fit");
    CHECK(heph_exps_fit(R, C, e8) > 0 && !heph_pack_exps(R, C, e8, ex), "fit");
    for (r4 = 8; r4 <= 16; ++r4) for (ring = 1; ring <= 4; ring *= 2) {
        RadEncoding e, f;
        HephWeight h;
        const char* why;
        const int rc = heph_encoding_make(r4, ring, 4096, 768, &e);
        if (r4 == 16 && ring > 1) { CHECK(rc != RAD_OK, "raw with a ring"); continue; }
        CHECK(rc == RAD_OK && rad_enc_valid(&e), "encoding");
        CHECK(heph_encoding_read(&e, &h, &why) == RAD_OK && h.r4 == r4 && h.ring == ring && h.rows == 4096 && h.cols == 768, "%s", why);
        if (ring == 1 || r4 == 16) printf("K %-5g %s  %s  labels %lld x %lld u32, exps %lld x %lld u8\n", r4 / 4.0, e.scheme, e.transform, (long long)e.plane[1].extent[0], (long long)e.plane[1].extent[1], (long long)e.plane[2].extent[0], (long long)e.plane[2].extent[1]);
        f = e; f.scheme[6] = '2'; CHECK(heph_encoding_read(&f, &h, &why) == RAD_E_FORMAT, "heph.d2 is read");
        f = e; f.transform[4] = f.transform[4] == '0' ? '1' : '0'; CHECK(heph_encoding_read(&f, &h, &why) == RAD_E_FORMAT, "another code is read");
        f = e; f.plane[1].extent[1] += 1; CHECK(heph_encoding_read(&f, &h, &why) == RAD_E_FORMAT, "a wrong extent is read");
    }
    free(work);
    test_slices();
    printf(bad ? "FAIL %d\n" : "PASS\n", bad);
    return bad != 0;
}
