// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* heph_dev.h -- what the host units and the kernels of libr4d_heph (upstream ktqi_heph) share: a launch's geometry and the launchers. */
#pragma once
#include "heph_abi.h"
#include "heph_record.h"

#include <cstdint>

/* The rates of the kernels, r4 = 4 K. A launch of one rate runs that rate's kernels. A launch of several runs a kernel built for a set of rates that holds them all: one launch, and a wave picks the loop
 * by its expert's rate. To serve more, add entries: X(rates..); every entry is a kernel of its own (up: 2, down: 2, each chained and not). */
#ifndef HEPH_UP_SETS
#define HEPH_UP_SETS(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)
#define HEPH_DOWN_SETS(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)
#define HEPH_PREFILL_RATES(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)      /* prefill launches a run of one rate at a time */
#endif
enum { HEPH_UP_RING = 4, HEPH_DOWN_RING = 2, HEPH_UP_K = 768, HEPH_UP_K_FLASH = 1536 }; /* the rings the kernels decode; raw buckets have none */

enum { HEPH_RUNS = 4 };                                             /* runs of tables of one rate a launch */

struct HephMeta {
    const void *w[HEPH_TABLES], *e[HEPH_TABLES];        /* labels, exps: the first expert's plane, or a table of pointers where the step is 0 */
    int  wstep[HEPH_TABLES], estep[HEPH_TABLES];        /* bytes an expert */
    int  at[HEPH_TABLES];                               /* a table's first expert */
    int64_t ar, asr, yr, qsr;                              /* row strides in elements: activation, its scales, output (q / y), output scales */
    int  wrow[HEPH_RUNS], erow;                         /* bytes a weight row */
    int  r4[HEPH_RUNS], lo[HEPH_RUNS + 1];              /* run b: rate, experts [lo[b], lo[b + 1]) */
    int  cost[HEPH_RUNS], rcost;                        /* shares of the work: a column of an expert's weights, a row on it */
    int  runs, M, T, N, K, experts, topk;
    float limit, inv_limit;
    int  round;
};
static_assert(sizeof(HephMeta) <= 512, "the kernels' arguments end before the chain record");

int heph_launch_up(const uint16_t* x, const int32_t* sorted, const int32_t* offset, uint8_t* q, float* s, const HephMeta& m, bool chain, void* stream);
int heph_launch_up_1536(const uint16_t* x, const int32_t* sorted, const int32_t* offset, uint8_t* q, float* s, const HephMeta& m, bool chain, void* stream);
int heph_launch_down(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream);
int heph_launch_down_flex(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream);
int heph_launch_down_7168(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream);
int heph_launch_prefill(bool up, const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, void* y, float* s, const HephMeta& m, void* stream);
