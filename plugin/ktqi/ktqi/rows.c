/* rows.c -- ktqi, the gfx1201 kernel library for KTQ's dense linear (ktqi_dense): its identity, its rows, the
 * shape hook.
 *
 * Two rows of ktqi_dense, one launch (nt.c picks the path), one stored weight form (the same layout hooks), and
 * ktqi_actq (version 3: the producer-side A8 quantiser, AQ):
 *   ktqi_gemm_nt     act f16, codebook mad: the f16 WMMA kernel (nt_pass; T2 from 512 rows)
 *   ktqi_gemm_nt_a8  act a8t / a8g128 .. a8g1024, codebook mad: the A8 path (ktqi_a8.h) at launches
 *                     of 129 real rows or more, nt_pass below; mad at a8g128 and 1 .. 8 rows: the byte-sum GEMV
 *                     (ktqi_mad.hip.h, the rows quantised as the A8 path quantises them)
 * Refused at selection, by constraint: a codebook other than mad, an act no row lists, K or N not a multiple of
 * 128; by the shape hook and at launch: a rate
 * ktqi_rate_parse refuses (1/8 steps, 0.125 .. 8); by the scratch hook (declare) and at launch: an A8 group that does
 * not divide K; at declare, by the layout hook: an encoding whose rate, codebook or shape is not the op's; at launch
 * (nt.c): the same again plus N % 256 with suh.1, the alignments, and an A8 launch past the rows its scratch was
 * sized for.
 * And ktqi_rerank (include/ktqi_rerank.h): the drafter's candidates rescored against an ktqi head in the form
 * ktqi_dense stores it (its layout hooks: one copy of the head).
 * And the two token-embedding gathers (embed_ktqi.h: the token table as an ktqi trellis,
 * embed_tq.h: the rtn fwht128 table): a device row and a host row each, with the same ops, priorities and domains as
 * the dense op's rows. The host rows are the references (rad_kernel_reference); neither gather is concurrent. */
#include "ktqi.h"
#include "ktqi_rerank.h"
#include "embed_ktqi.h"
#include "embed_tq.h"
#include "ktqi_moe.h"
#include "ktqi_dev.h"
#include "ktqi_a8_dev.h"
#include "rad_abi_layout.h"

#include <dirent.h>
#include <stdio.h>
#include <string.h>

static void desc(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    memset(d, 0, sizeof *d);
    d->dtype = dt;
    d->rank = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill = fill;
    d->idx_const = -1;
}

/* The operands as a tool synthesises them: a [M, K], the record as the container's plane (u32 [N/16, (K/16) m/2]: any
 * words are a valid trellis), suh / suh.1 [K], svh [N], y [M, N] f16. */
static int nt_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    KtqiGeom g;
    if (ktqi_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= KTQI_N_OPD || !out) return RAD_E_SHAPE;
    RadOpdDesc v[KTQI_N_OPD];
    desc(&v[KTQI_OPD_A], RAD_F16, 2, (int64_t[]){ g.M, g.K }, RAD_FILL_NORMAL);
    desc(&v[KTQI_OPD_RECORD], RAD_U32, 2, (int64_t[]){ g.N / 16, ktqi_row_words(g.K, g.m) }, RAD_FILL_INDEX);
    v[KTQI_OPD_RECORD].idx_max = (int64_t)1 << 32;
    desc(&v[KTQI_OPD_SUH], RAD_F16, 1, (int64_t[]){ g.K }, RAD_FILL_NORMAL);
    desc(&v[KTQI_OPD_SVH], RAD_F16, 1, (int64_t[]){ g.N }, RAD_FILL_NORMAL);
    desc(&v[KTQI_OPD_SUH1], RAD_F16, 1, (int64_t[]){ g.K }, RAD_FILL_NORMAL);
    desc(&v[KTQI_OPD_Y], RAD_F16, 2, (int64_t[]){ g.M, g.N }, RAD_FILL_NORMAL);
    desc(&v[KTQI_OPD_AQ], RAD_U8, 2, (int64_t[]){ g.M, ktqi_aq_row_bytes(g.K, 1) }, RAD_FILL_INDEX);   /* read only with aq_planes */
    v[KTQI_OPD_AQ].idx_max = 256;
    *out = v[operand];
    return RAD_OK;
}

static const RadConstraint c_nt[] = {
    RAD_CGE("M", 1),
    RAD_CIN("codebook", "mad"),
    RAD_CIN("act", "f16"),      /* the f16 WMMA row; the int8 / int4 activation modes are other rows' */
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 128),
};
#define N_NT (int)(sizeof c_nt / sizeof c_nt[0])

/* The A8 modes the row lists (ktq_act.h spells any multiple of 128; these are the options the allocation search prices). */
static const RadConstraint c_a8[] = {
    RAD_CGE("M", 1),
    RAD_CIN("codebook", "mad"),
    RAD_CIN("act", "a8t a8g128 a8g256 a8g512 a8g1024"),
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 128),
};
#define N_A8 (int)(sizeof c_a8 / sizeof c_a8[0])

/* ktqi_actq: K in 128s, 1 .. KTQI_AQ_MAX_PLANES planes */
static const RadConstraint c_aq[] = {
    RAD_CGE("M", 1),
    RAD_CDIV("K", 128),
    RAD_CGE("planes", 1),
    RAD_CLE("planes", KTQI_AQ_MAX_PLANES),
};
#define N_AQ (int)(sizeof c_aq / sizeof c_aq[0])

/* ktqi_rerank: the device row's candidate ceiling, K and N in 128s */
static const RadConstraint c_rr[] = {
    RAD_CGE("M", 1),
    RAD_CGE("R", 1),
    RAD_CLE("R", KTQI_RERANK_MAX_R),
    RAD_CIN("codebook", "mad"),
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 128),
};
#define N_RR (int)(sizeof c_rr / sizeof c_rr[0])

/* embed_tq / embed_ktqi (embed_tq.h, embed_ktqi.h): the token-embedding gathers, one row a token;
 * embed_tq n_embd % 128 only, embed_ktqi n_embd % 128, n_vocab % 128 and codebook mad. */
static const RadConstraint c_embed_tq[] = {
    RAD_CDIV("n_embd", 128),
};
#define N_EMBED_TQ (int)(sizeof c_embed_tq / sizeof c_embed_tq[0])

static const RadConstraint c_embed_ktqi[] = {
    RAD_CDIV("n_embd", 128),
    RAD_CDIV("n_vocab", 128),
    RAD_CIN("codebook", "mad"),
};
#define N_EMBED_KTQI (int)(sizeof c_embed_ktqi / sizeof c_embed_ktqi[0])

/* moe_ktq_gate_up / moe_ktq_down (include/ktqi_moe_abi.h): the stock op names and schema, ktqi experts whole,
 * any rate in the dtype slot, the codebook the library decodes, a_rot = 0 (gate_up: the a_rot = 1 form is not
 * implemented), f16 rows; the output width in 128s (gate_up: N / 2). */
static const RadConstraint c_moe_gu[] = {
    RAD_CGE("M", 1),
    RAD_CIN("codebook", "mad"),
    RAD_CEQ("a_rot", 0),
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 256),
    RAD_CGE("n_expert", 1),
    RAD_CGE("top_k", 1),
};
#define N_MOE_GU (int)(sizeof c_moe_gu / sizeof c_moe_gu[0])
static const RadConstraint c_moe_dn[] = {
    RAD_CGE("M", 1),
    RAD_CIN("codebook", "mad"),
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 128),
    RAD_CGE("n_expert", 1),
    RAD_CGE("top_k", 1),
};
#define N_MOE_DN (int)(sizeof c_moe_dn / sizeof c_moe_dn[0])
static const RadConstraint c_moe_up[] = {
    RAD_CGE("M", 1),
    RAD_CIN("codebook", "mad"),
    RAD_CIN("act", "relu2"),
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 128),
    RAD_CGE("n_expert", 1),
    RAD_CGE("top_k", 1),
};
#define N_MOE_UP (int)(sizeof c_moe_up / sizeof c_moe_up[0])

/* rows 0 .. 3 are the dense, quant and rerank rows above; 4 .. 7 the embedding gathers (embed_tq and embed_ktqi, device
 * then host) */
#define KTQI_N_DENSE_ROWS 4

static const RadKernelInfo k_rows[] = {
    {
        .name = "ktqi_gemm_nt", .op = KTQI_OP_NT, .family = "gemm",
        .computes = "KTQ dense linear: the dense GEMM's arithmetic (a x suh / suh.1 rotated, trellis decode in "
                    "registers, f16 WMMA, output rotation, x svh, bf16 / f16 / f32 y; T2 two-pass prefill) with the "
                    "decode at any rate m / 16 (integer K Plan<BITS>, fractional and sub-1 the plan table) in "
                    "IQR's computed code mad (on the int8 grid)",
        .shape = "any M; K % 128, N % 128 (N % 256 with suh.1); rates 0.125 .. 8 in 1/8 steps",
        .dtypes = "ktqi (rate=, codebook= mad); a f16 or bf16; y bf16, f16 or f32",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_nt, .n_constraints = N_NT,
        .launch = ktqi_nt_launch, .scratch = ktqi_nt_scratch,
        .layout = ktqi_nt_layout, .relayout = ktqi_nt_relayout, .opd_shape = nt_shape,
        .unrelayout = ktqi_nt_unrelayout,
    },
    {
        .name = "ktqi_gemm_nt_a8", .op = KTQI_OP_NT, .family = "gemm",
        .computes = "KTQ dense linear, int8 activations (A8): from 129 real rows a two-pass prefill -- the rows x suh "
                    "/ suh.1 rotated and quantised to int8 with one f32 scale a (row, G inputs), the mad trellis "
                    "decoded once into radiance's i8a8 fragment plane (int8 grid index q), radiance's i8a8 prefill tile "
                    "(activation scale folded a 128-K block), the output rotation x the grid step (4 K_INV) / sqrt(128) "
                    "x svh at the store; below 129 rows "
                    "ktqi_gemm_nt's f16 kernel on the same weight; mad at a8g128 from 1 to 8 rows the byte-sum GEMV "
                    "(each row quantised as the A8 path does, sudot4(hash, x 0x01010101) a weight, the -126 bias from the "
                    "rows' sums)",
        .shape = "any M (A8 from 129 rows); K % 128 (and % G), N % 128 (N % 256 with suh.1); rates 0.125 .. 8 in 1/8 "
                 "steps",
        .dtypes = "ktqi (rate=, codebook= mad); act a8t | a8g128 | a8g256 | a8g512 | a8g1024; a f16 or bf16; "
                  "y bf16, f16 or f32",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_a8, .n_constraints = N_A8,
        .launch = ktqi_nt_launch, .scratch = ktqi_nt_scratch,
        .layout = ktqi_nt_layout, .relayout = ktqi_nt_relayout, .opd_shape = nt_shape,
        .unrelayout = ktqi_nt_unrelayout,
    },
    {
        .name = "ktqi_actq", .op = KTQI_OP_ACTQ, .family = "quant",
        .computes = "KTQ's A8 activation quantiser for up to six consumers of one x (ktqi_abi.h version 7): per row "
                    "and consumer i, x x s_i rotated (128 points), one f32 scale a 128 inputs, int8 -- the dense op's own "
                    "a8g128 planes, byte for byte, packed per row as [planes][K] int8 then [planes][K / 128] f32; with pre "
                    "rmsnorm / silu_mul / gelu_mul / mul / sigmoid_mul of the producer's bf16 output (libr4d's arithmetic), "
                    "optionally stored to h; with res rmsnorm's input is x + res, stored to xo (libr4d's add_rmsnorm)",
        .shape = "any M; K % 128; planes 1 .. 6",
        .dtypes = "x f16 or bf16 (bf16 with a pre stage); s0 .. s5 f16; out u8; g f32 or bf16; x2, h, res, xo bf16",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_aq, .n_constraints = N_AQ,
        .launch = ktqi_aq_launch, .opd_shape = ktqi_aq_shape,
        .layout = ktqi_aq_layout, .relayout = ktqi_aq_relayout, .unrelayout = ktqi_aq_unrelayout,
    },
    {
        .name = "ktqi_rerank", .op = KTQI_OP_RERANK, .family = "select",
        .computes = "logit_rerank against an ktqi head (include/ktqi_rerank.h): per row, x x suh rotated to f16 "
                    "(the dense op's rotation), each candidate's 128-row output-Hadamard block of the stored trellis decoded "
                    "(grid indices x the step for mad, as the decode form's DQ) and dotted in f32, its element of the "
                    "output rotation x 1/sqrt(128) x svh -- ktqi_dense's decode-form logit at that row to f32 rounding; "
                    "then the R re-sorted descending, ties to the lower id, pads last",
        .shape = "any M; R 1 .. 256; K % 128, N % 128; rates 0.125 .. 8 in 1/8 steps; R16 rows by the record's dtype",
        .dtypes = "ktqi (rate=, codebook= mad); x bf16 or f16; idx i32; val, pairs f32",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_rr, .n_constraints = N_RR,
        .launch = ktqi_rerank_launch, .opd_shape = ktqi_rerank_shape,
        .layout = ktqi_nt_layout, .relayout = ktqi_nt_relayout, .unrelayout = ktqi_nt_unrelayout,
    },
    {
        .name = "embed_tq_gather", .op = EMBED_TQ_OP, .family = "vocab",
        .computes = "x[m] = bf16(H128(table[code] * scale)) of row tokens[m], one workgroup a token, the core's decode order",
        .shape = "n_embd % 128 == 0, bits 1..8; an id outside [0, n_vocab) writes a zero row",
        .dtypes = "i32 tokens, uB codes, bf16 scale per 128, f32 table, bf16 x",
        .domain = RAD_DOMAIN_DEVICE, .priority = 50,
        .constraints = c_embed_tq, .n_constraints = N_EMBED_TQ,
        .launch = embed_tq_device_launch, .layout = embed_tq_layout, .opd_shape = embed_tq_shape,
    },
    {
        .name = "ref_embed_tq", .op = EMBED_TQ_OP, .family = "vocab",
        .computes = "the host row: the same decode, products and butterfly in the same order",
        .shape = "n_embd % 128 == 0, bits 1..8",
        .dtypes = "i32 tokens, uB codes, bf16 scale per 128, f32 table, bf16 x",
        .domain = RAD_DOMAIN_HOST, .priority = 0,
        .constraints = c_embed_tq, .n_constraints = N_EMBED_TQ,
        .launch = embed_tq_host_launch, .layout = embed_tq_layout, .opd_shape = embed_tq_shape,
    },
    {
        .name = "embed_ktqi_gather", .op = EMBED_KTQI_OP, .family = "vocab",
        .computes = "x[m] = the ktqi table's row tokens[m]: a workgroup a (token, 128 columns) decodes its block's 64 tiles "
                    "from the stored record, folds the 128 rows with the token's Hadamard signs, rotates, scales; the host "
                    "row's order",
        .shape = "n_embd, n_vocab % 128 == 0, m even 2..128, mad, natural or R16 rows; an id outside "
                 "[0, n_vocab) writes a zero row",
        .dtypes = "i32 tokens, u32 record, f16 suh, f16 svh, bf16 x",
        .domain = RAD_DOMAIN_DEVICE, .priority = 50,
        .constraints = c_embed_ktqi, .n_constraints = N_EMBED_KTQI,
        .launch = embed_ktqi_device_launch, .layout = embed_ktqi_layout, .opd_shape = embed_ktqi_shape,
    },
    {
        .name = "ref_embed_ktqi", .op = EMBED_KTQI_OP, .family = "vocab",
        .computes = "the host row: the oracle's tile decode, then the same fold, butterfly and products in the same order",
        .shape = "n_embd, n_vocab % 128 == 0, m even 2..128",
        .dtypes = "i32 tokens, u32 record, f16 suh, f16 svh, bf16 x",
        .domain = RAD_DOMAIN_HOST, .priority = 0,
        .constraints = c_embed_ktqi, .n_constraints = N_EMBED_KTQI,
        .launch = embed_ktqi_host_launch, .layout = embed_ktqi_layout, .opd_shape = embed_ktqi_shape,
    },
    {
        .name = "ktqi_moe_gate_up", .op = KTQI_OP_MOE_GU, .family = "moe",
        .computes = "routed experts' gate/up over ktqi records: a units pass (expert_offset -> (expert, <= 16 or 64 rows) "
                    "units; rows no expert owns zeroed), then a workgroup a (unit, 128 output columns): the token rows "
                    "gathered x suh / suh.1 rotated, both halves' trellis decoded in registers (the rate policy), f16 "
                    "WMMA, output rotation x svh, h = f16(silu(gate) * up), or gelu_tanh with glu, both sides clipped to limit with "
                    "limit > 0, with h_rot rotated by down's suh; the stock moe_ktq_gate_up's schema (the rate in "
                    "the dtype slot, a_rot = 0, bi and xring 0 only)",
        .shape = "any M; K % 128, N % 256; experts whole, one geometry, two parity tables or one; rates 0.125 .. 8",
        .dtypes = "ktqi (the rate in the dtype slot, codebook= mad); a f16 or bf16; h f16",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_moe_gu, .n_constraints = N_MOE_GU,
        .launch = ktqi_moe_gu_launch, .scratch = ktqi_moe_gu_scratch,
        .layout = ktqi_moe_gu_layout, .relayout = ktqi_moe_gu_relayout, .opd_shape = ktqi_moe_gu_shape,
        .unrelayout = ktqi_moe_gu_unrelayout,
    },
    {
        .name = "ktqi_moe_down", .op = KTQI_OP_MOE_DN, .family = "moe",
        .computes = "routed experts' down over ktqi records: the units pass, then a workgroup a (unit, 128 output "
                    "columns): the sorted h rows x suh rotated (read as given with h_rot), the trellis decoded in "
                    "registers, f16 WMMA, output rotation x svh, bf16 y",
        .shape = "any M; K % 128, N % 128; experts whole, one geometry, two parity tables or one; rates 0.125 .. 8",
        .dtypes = "ktqi (the rate in the dtype slot, codebook= mad); h f16; y bf16",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_moe_dn, .n_constraints = N_MOE_DN,
        .launch = ktqi_moe_dn_launch, .scratch = ktqi_moe_dn_scratch,
        .layout = ktqi_moe_dn_layout, .relayout = ktqi_moe_dn_relayout, .opd_shape = ktqi_moe_dn_shape,
        .unrelayout = ktqi_moe_dn_unrelayout,
    },
    {
        .name = "ktqi_moe_up", .op = KTQI_OP_MOE_UP, .family = "moe",
        .computes = "routed experts' ungated up over ktqi records: the units pass, then a workgroup a (unit, 128 output "
                    "columns): token rows gathered x suh rotated, trellis decoded in registers, f16 WMMA, output "
                    "rotation x svh, h = f16(relu(x)^2) (act = relu2), with h_rot rotated by down's suh",
        .shape = "any M; K % 128, N % 128; experts whole, one geometry, two parity tables or one; rates 0.125 .. 8",
        .dtypes = "ktqi (the rate in the dtype slot, codebook= mad); a f16 or bf16; h f16",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_moe_up, .n_constraints = N_MOE_UP,
        .launch = ktqi_moe_up_launch, .scratch = ktqi_moe_up_scratch,
        .layout = ktqi_moe_up_layout, .relayout = ktqi_moe_up_relayout, .opd_shape = ktqi_moe_up_shape,
        .unrelayout = ktqi_moe_up_unrelayout,
    },
    {
        .name = "ref_moe_ktqi_gate_up", .op = KTQI_OP_MOE_GU, .family = "moe",
        .computes = "the host reference (moe_ref.c): include/ktqi_moe_abi.h step for step, the oracle's decode",
        .shape = "as the device row", .dtypes = "the container's planes (record u32, scales f16)",
        .domain = RAD_DOMAIN_HOST, .priority = 0,
        .constraints = c_moe_gu, .n_constraints = N_MOE_GU,
        .launch = ktqi_moe_ref_gate_up, .opd_shape = ktqi_moe_gu_shape,
    },
    {
        .name = "ref_moe_ktqi_down", .op = KTQI_OP_MOE_DN, .family = "moe",
        .computes = "the host reference (moe_ref.c): include/ktqi_moe_abi.h step for step, the oracle's decode",
        .shape = "as the device row", .dtypes = "the container's planes (record u32, scales f16)",
        .domain = RAD_DOMAIN_HOST, .priority = 0,
        .constraints = c_moe_dn, .n_constraints = N_MOE_DN,
        .launch = ktqi_moe_ref_down, .opd_shape = ktqi_moe_dn_shape,
    },
    {
        .name = "ref_moe_ktqi_up", .op = KTQI_OP_MOE_UP, .family = "moe",
        .computes = "the host reference (moe_ref.c): include/ktqi_moe_abi.h step for step, the oracle's decode",
        .shape = "as the device row", .dtypes = "the container's planes (record u32, scales f16)",
        .domain = RAD_DOMAIN_HOST, .priority = 0,
        .constraints = c_moe_up, .n_constraints = N_MOE_UP,
        .launch = ktqi_moe_ref_up, .opd_shape = ktqi_moe_up_shape,
    },
};

#ifndef KTQI_BUILD_TARGET
#define KTQI_BUILD_TARGET "gfx1201"
#endif
#ifndef KTQI_BUILD_ID
#define KTQI_BUILD_ID "unknown"
#endif

static const RadPluginInfo k_info = {
    RAD_PLUGIN_KERNEL, "ktqi", "0.4.0",
    "KTQ's dense linear (ktqi_dense) and MoE ops on gfx1201: any rate in 1/8 steps, mad, f16 WMMA, A8 "
    "two-pass prefill on mad (build "
    KTQI_BUILD_ID ")",
    KTQI_BUILD_TARGET,
};

uint32_t             rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
const RadPluginInfo* rad_plugin_info(void) { return &k_info; }

/* Stay loaded when no KFD GPU node exists (host tools and build checks) or when at least one
 * gfx12 GPU node is present; refuse only when KFD lists GPUs and none is gfx12. */
int rad_plugin_open(void) {
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0, gfx12 = 0;
    const struct dirent* e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        char path[384];
        const int n = snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        if (n <= 0 || (size_t)n >= sizeof path) continue;
        FILE* f = fopen(path, "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (fscanf(f, "%63s %llu", key, &v) == 2) {
            if (strcmp(key, "gfx_target_version") != 0 || v == 0) continue; /* 0: a CPU node */
            card = 1;
            if (v >= 120000ull && v < 130000ull) gfx12 = 1;
        }
        fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
}

int                rad_kernel_schema_count(void) { return ktqi_schema_count() + 3 + ktqi_moe_schema_count(); }
const RadOpSchema* rad_kernel_schema_at(int i) {
    const int n = ktqi_schema_count();
    if (i < n) return ktqi_schema_at(i);
    if (i == n) return ktqi_rerank_schema();
    if (i == n + 1) return embed_tq_schema();
    if (i == n + 2) return embed_ktqi_schema();
    return ktqi_moe_schema_at(i - n - 3);
}
int                rad_kernel_count(void) { return (int)(sizeof k_rows / sizeof k_rows[0]); }
const RadKernelInfo* rad_kernel_at(int i) { return i >= 0 && i < rad_kernel_count() ? &k_rows[i] : 0; }

/* Release per-(device, stream, output) counter slots whose output address falls in [base, base + bytes). */
void rad_plugin_freed(const void* base, int64_t bytes) {
    ktqi_nt_freed(base, bytes);
    ktqi_a8_freed(base, bytes);
}

/* Concurrent (the engine may overlap launches with disjoint operands and scratch): the dense rows,
 * ktqi_actq, and the three device MoE rows. Dense KS, A8 gemmd, and ActQ residual arrival counters
 * are keyed per (device, stream, output) and recycled by rad_plugin_freed(); MoE kernels keep no
 * __device__ counters across launches. Embedding gathers and host references stay non-concurrent. */
int rad_kernel_concurrent(int i) {
    const int moe0 = KTQI_N_DENSE_ROWS + 4;   /* the embed rows' end: ktqi_moe_gate_up, _down, _up */
    return i >= 0 && (i < KTQI_N_DENSE_ROWS || (i >= moe0 && i <= moe0 + 2));
}

/* Chaining (RadKernelChainFn, rad_abi.h): every device row (dense, actq, rerank, embed, and
 * routed-expert rows) emits r4dchain forms at decode/verify heights (M <= 64) when `chain` = 1.
 * Returns 2 because every chained form invalidates the scalar data cache behind its agent-scope
 * acquire, so the engine can omit the packet processor's acquire. Host reference rows stay 0. */
int rad_kernel_chain(int i) {
    if (i < 0 || i >= rad_kernel_count()) return 0;
    return k_rows[i].domain == RAD_DOMAIN_DEVICE ? 2 : 0;
}

/* the host rows of the two embedding gathers (rows 5 and 7) and of the routed-expert ops (11, 12 and 13) are their
 * references; every other row serves */
int rad_kernel_reference(int i) {
    return i == KTQI_N_DENSE_ROWS + 1 || i == KTQI_N_DENSE_ROWS + 3 ||
           (i >= KTQI_N_DENSE_ROWS + 7 && i <= KTQI_N_DENSE_ROWS + 9);
}
