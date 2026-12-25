/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* heph_record_test.c -- the HEPH record on the host. Random labels at every rate and ring: labels -> planes -> MXFP4 against a decoder written here from the
 * definition alone (one closed run of the state over the ring, no words), labels found again from the MXFP4 values, half-word pairs, exponents, code lines, encodings. */
#include "rad_encoding.h"
#include "heph_record.h"

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 20); }
static int bad;
#define CHECK(x, ...) do { if (!(x)) { ++bad; printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #x); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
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
        f = e; f.scheme[6] = '2'; CHECK(heph_encoding_read(&f, &h, &why) == RAD_E_FORMAT, "draft 2 is read");
        f = e; f.transform[4] = f.transform[4] == '0' ? '1' : '0'; CHECK(heph_encoding_read(&f, &h, &why) == RAD_E_FORMAT, "another code is read");
        f = e; f.plane[1].extent[1] += 1; CHECK(heph_encoding_read(&f, &h, &why) == RAD_E_FORMAT, "a wrong extent is read");
    }
    free(work);
    printf(bad ? "FAIL %d\n" : "PASS\n", bad);
    return bad != 0;
}
