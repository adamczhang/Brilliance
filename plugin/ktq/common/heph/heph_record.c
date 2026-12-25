/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Hero422 */
/* heph_record.c -- heph_record.h as a shared library for container writers (ctypes): rates as r4 = 4 K, 16 = raw. Threads over rings with OpenMP where it is on.
 *   cc -O2 -fopenmp -shared -fPIC -I<radiance>/include heph_record.c -o libheph_record.so */
#include "heph_record.h"

int64_t heph_lib_row_words(int64_t cols, int r4) { return heph_row_words(cols, r4); }
int64_t heph_lib_exp_bytes(int64_t cols) { return heph_exp_bytes(cols); }
/* the code's line; buf >= 512 bytes. Its tag is the return value (raw: "" and 0) */
int heph_lib_line(int r4, char* buf) { const HephCode* c = heph_code_of(r4); buf[0] = 0; return c ? (int)heph_line_tag(heph_code_text(c, buf)) : 0; }
/* MXFP4 (codes [rows][cols / 2], E8M0 [rows][cols / 32]) -> the two planes. Returns the rings off the code's trellis (0 = done), -1 for a shape or rate, -2 for exponents that do not fit. */
int64_t heph_lib_pack(int r4, int ring, int64_t rows, int64_t cols, const uint8_t* codes, const uint8_t* e8m0, uint32_t* labels, uint8_t* exps) {
    const HephCode* c = heph_code_of(r4);
    int64_t bad = 0, r;
    if (!heph_rate_ok(r4) || !heph_ring_ok(r4, ring) || rows % ring || cols % 128) return -1;
    if (heph_pack_exps(rows, cols, e8m0, exps)) return -2;
    if (!c) { memcpy(labels, codes, (size_t)(rows * cols / 2)); return 0; }
#pragma omp parallel reduction(+ : bad)
    {
        void* work = malloc(heph_find_work());
        uint8_t* lab = (uint8_t*)calloc((size_t)(ring * cols), 1);
#pragma omp for schedule(dynamic, 8)
        for (r = 0; r < rows; r += ring) {
            bad += heph_find_labels(c, ring, ring, cols, codes + r * (cols / 2), lab, work);
            heph_pack_labels(c, ring, cols, lab, labels + r * heph_row_words(cols, r4));
        }
        free(work);
        free(lab);
    }
    return bad;
}
int heph_lib_pack_labels(int r4, int64_t rows, int64_t cols, const uint8_t* lab, uint32_t* labels) { const HephCode* c = heph_code_of(r4); return c ? heph_pack_labels(c, rows, cols, lab, labels) : -1; }
int heph_lib_pack_exps(int64_t rows, int64_t cols, const uint8_t* e8m0, uint8_t* exps) { return heph_pack_exps(rows, cols, e8m0, exps); }
/* the planes -> MXFP4 */
int heph_lib_decode(int r4, int ring, int64_t rows, int64_t cols, const uint32_t* labels, const uint8_t* exps, uint8_t* codes, uint8_t* e8m0) {
    int bad = 0;
    int64_t r;
    if (!heph_rate_ok(r4) || !heph_ring_ok(r4, ring) || rows % ring || cols % 128) return -1;
#pragma omp parallel for reduction(| : bad)
    for (r = 0; r < rows; r += ring)
        bad |= heph_decode(heph_code_of(r4), ring, ring, cols, labels + r * heph_row_words(cols, r4), exps + r * heph_exp_bytes(cols), codes ? codes + r * (cols / 2) : 0, e8m0 ? e8m0 + r * (cols / 32) : 0);
    return bad;
}
#ifdef RAD_ENCODING_H
/* the encoding's scheme and transform strings (24 bytes each) */
int heph_lib_encoding(int r4, int ring, int64_t rows, int64_t cols, char* scheme, char* transform) {
    RadEncoding e;
    const int rc = heph_encoding_make(r4, ring, rows, cols, &e);
    if (rc == RAD_OK) { memcpy(scheme, e.scheme, RAD_ENC_STR); memcpy(transform, e.transform, RAD_ENC_STR); }
    return rc;
}
#endif
