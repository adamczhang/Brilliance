/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktq_act.h -- per-weight activation mode of the dense KTQ linear: how a weight's GEMM input is fed to the
 * kernel. Header-only C.
 *
 * It is a property of the deployment, not of the stored bytes, so it lives in the container's metadata (one key a
 * weight), never in the weight's encoding: a mix changes it without touching a weight, and one stored weight serves
 * every mode its kernels offer.
 *
 *   key    "ktq.act.<weight name>"            e.g. ktq.act.blk.12.ffn_gate_up.weight
 *          "exl3.act.<weight name>"           legacy read-only compatibility alias (removed in r0.9.0, issue #71)
 *   value  "f16"     the activation as is (f16 / bf16), the f16 WMMA rows       (also: the key absent)
 *          "a8t"     int8, one scale a token row
 *          "a8g<N>"  int8, one scale a token row and N inputs, N a multiple of 128 (a8g128: the measured one)
 *          "fp8t"    fp8 e4m3, one scale a token row (RDNA 4 two-pass prefill from 129 rows; f16 below)
 *          "fp8g<N>" fp8 e4m3, one scale a token row and N inputs, N a multiple of 128 (fp8g128: the measured one)
 *          "i8t"     signed int8 [-127..127], one scale a token row (RDNA 4 two-pass prefill from 129 rows; f16 below)
 *          "i8g<N>"  signed int8 [-127..127], one scale a token row and N inputs, N a multiple of 128 (i8g128: per-128 iu8 WMMA)
 *
 * (The int4 modes are not served: any other spelling is refused like any unknown value.)
 *
 * The architecture plugin reads the key per weight (ktq_act_of) and hands the mode to the op as its parameter
 * "act" (include/ktqi_abi.h), every declaration, f16 included: a kernel row constrains "act" to the modes it
 * computes, so a weight is never served in a mode it was not chosen for -- with no row for its mode the load fails
 * by name. A value this header does not parse is refused (RAD_E_FORMAT), never read as f16. */
#ifndef KTQ_ACT_H
#define KTQ_ACT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQ_ACT_KEY_PREFIX "ktq.act."
/* Legacy EXL3 dual-read compatibility alias (removed in r0.9.0, issue #71). */
#define KTQ_ACT_LEGACY_KEY_PREFIX "exl3.act."
enum { KTQ_ACT_STR = 16 };   /* the longest canonical value, "fp8g" + digits, with room */

enum {
    KTQ_ACT_F16  = 0,
    KTQ_ACT_A8T  = 1,
    KTQ_ACT_A8G  = 2,
    KTQ_ACT_FP8T = 3,
    KTQ_ACT_FP8G = 4,
    KTQ_ACT_I8T  = 5,
    KTQ_ACT_I8G  = 6
};

typedef struct KtqAct {
    int kind;    /* KTQ_ACT_* */
    int group;   /* a8g / fp8g / i8g: inputs a scale (a multiple of 128); 0 otherwise */
} KtqAct;

static inline int ktq_act_parse_group(const char* digits, int kind, KtqAct* out) {
    if (!digits || digits[0] < '1' || digits[0] > '9') return -1;
    char* end = 0;
    const long g = strtol(digits, &end, 10), unit = 128;
    if (*end || g < unit || g % unit || g > (1L << 20)) return -1;
    if (out) {
        out->kind = kind;
        out->group = (int)g;
    }
    return 0;
}

/* Parse a value. 0 on success; -1 for anything that is not exactly a canonical spelling ("a8g0128" and "A8T" are
 * refused, so a key has one spelling and a string compare between containers means what it says). */
static inline int ktq_act_parse(const char* s, KtqAct* out) {
    KtqAct a = { KTQ_ACT_F16, 0 };
    if (!s) return -1;
    if (!strcmp(s, "f16")) { if (out) *out = a; return 0; }
    if (!strcmp(s, "a8t")) { a.kind = KTQ_ACT_A8T; if (out) *out = a; return 0; }
    if (!strncmp(s, "a8g", 3)) return ktq_act_parse_group(s + 3, KTQ_ACT_A8G, out);
    if (!strcmp(s, "fp8t")) { a.kind = KTQ_ACT_FP8T; if (out) *out = a; return 0; }
    if (!strncmp(s, "fp8g", 4)) return ktq_act_parse_group(s + 4, KTQ_ACT_FP8G, out);
    if (!strcmp(s, "i8t")) { a.kind = KTQ_ACT_I8T; if (out) *out = a; return 0; }
    if (!strncmp(s, "i8g", 3)) return ktq_act_parse_group(s + 3, KTQ_ACT_I8G, out);
    return -1;
}

/* The canonical spelling of a mode (buf of KTQ_ACT_STR). */
static inline const char* ktq_act_str(const KtqAct* a, char* buf) {
    if (a->kind == KTQ_ACT_A8T) snprintf(buf, KTQ_ACT_STR, "a8t");
    else if (a->kind == KTQ_ACT_A8G) snprintf(buf, KTQ_ACT_STR, "a8g%d", a->group);
    else if (a->kind == KTQ_ACT_FP8T) snprintf(buf, KTQ_ACT_STR, "fp8t");
    else if (a->kind == KTQ_ACT_FP8G) snprintf(buf, KTQ_ACT_STR, "fp8g%d", a->group);
    else if (a->kind == KTQ_ACT_I8T) snprintf(buf, KTQ_ACT_STR, "i8t");
    else if (a->kind == KTQ_ACT_I8G) snprintf(buf, KTQ_ACT_STR, "i8g%d", a->group);
    else snprintf(buf, KTQ_ACT_STR, "f16");
    return buf;
}

/* The canonical metadata key of a weight (buf of n bytes). 0, or -1 when it does not fit. */
static inline int ktq_act_key(const char* weight, char* buf, size_t n) {
    const int k = snprintf(buf, n, KTQ_ACT_KEY_PREFIX "%s", weight ? weight : "");
    return k > 0 && (size_t)k < n ? 0 : -1;
}

/* Legacy EXL3 metadata key of a weight for dual-read compatibility (removed in r0.9.0, issue #71). */
static inline int ktq_act_legacy_key(const char* weight, char* buf, size_t n) {
    const int k = snprintf(buf, n, KTQ_ACT_LEGACY_KEY_PREFIX "%s", weight ? weight : "");
    return k > 0 && (size_t)k < n ? 0 : -1;
}

/* Minimum row count at which signed per-group INT8 two-pass / WMMA (i8t, i8g<N>) activates.
 * Defaults to 129 (matching FP8 two-pass); KTQI_I8_MIN_ROWS in [17, 512] overrides both host
 * declaration (KtqAq / KtqNtPrep) and ktqi scratch / launch thresholds in lockstep. */
static inline int64_t ktq_i8_min_rows(void) {
    const char* s = getenv("KTQI_I8_MIN_ROWS");
    if (!s || !*s) return 129;
    char* end = 0;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 17 || v > 512) return 129;
    return (int64_t)v;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* KTQ_ACT_H */
