/* r4d_rows.cpp -- the row table of libr4d_mesh, radiance-mesh's NemoChonk kernels as a delta library.
 *
 * Brilliance: upstream adds these rows to libr4d's own table. The rows, their constraints, the shape hooks
 * and the two new op schemas below are copied from libr4d/r4d_rows.cpp, libr4d/r4d_shapes.cpp and
 * abi/rad_op_schemas.h of the commit UPSTREAM.md names. Profiles list this library ahead of nano_r4d and
 * libr4d, so its rows win for the ops it serves. No row needs card-to-card access (UPSTREAM.md). */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_gpu_shapes.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"
#include "r4d_args.h"

#include <cstring>
#include <vector>

/* r4d_emit.h's recorder, this DLL's own (CMakeLists.txt renames it). */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n = 0;

/* A standalone source parse may lack the target's CMake definitions. */
#ifndef R4D_BUILD_TARGET
#define R4D_BUILD_TARGET "gfx1201"
#endif

extern "C" {
int     r4d_rad_dsa_quant_pow2(const RadArgs*, RadStream);
int     r4d_rad_gdp_chunk(const RadArgs*, RadStream);
int64_t r4d_rad_gdp_chunk_scratch(const RadArgs*);
int     r4d_rad_gdp_gate_norm_had_quant_i8g(const RadArgs*, RadStream);
int     r4d_rad_gdp_update(const RadArgs*, RadStream);
int     r4d_rad_kv_store_fp8ds(const RadArgs*, RadStream);
int     r4d_rad_mqa_attn_sparse_h256(const RadArgs*, RadStream);
int64_t r4d_rad_mqa_attn_sparse_h256_scratch(const RadArgs*);
int     r4d_rad_relu2_clamped(const RadArgs*, RadStream);
int     r4d_rad_relu2_clamped_had_quant_i8g(const RadArgs*, RadStream);
int     r4d_rad_relu2_clamped_quant_fp8(const RadArgs*, RadStream);
int     r4d_rad_wres_read(const RadArgs*, RadStream);
int     r4d_rad_wres_read_had_quant_i8g(const RadArgs*, RadStream);
int     r4d_rad_wres_read_had_quant_i8g_dual(const RadArgs*, RadStream);
int     r4d_rad_wres_write(const RadArgs*, RadStream);
int     r4d_rad_wres_write_read_rmsnorm(const RadArgs*, RadStream);
int     r4d_rad_wres_write_read_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
}

namespace {
using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_none;

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "libr4d_mesh", "0.1.0",
    "radiance-mesh's NemoChonk RDNA4 kernels: gated DeltaProduct, sparse MQA, FP8 indexer and core rows, "
    "fused wide-residual junctions",
    R4D_BUILD_TARGET,
};

int64_t pi(const RadParam* p, int n_p, const char* key, int64_t fallback = 0) {
    return rad_param_getdim(p, n_p, key, fallback);
}
/* Every row here is constrained to dtype bf16. */
uint32_t dt_act(const RadParam*, int, const char*) { return (uint32_t)RAD_BF16; }

/* ------------------------------------------------------------------------------ shape hooks */
static int r4d_shape_unary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const RadOpdDesc l[] = { opd((uint32_t)RAD_BF16, M, n), opd((uint32_t)RAD_BF16, M, n) };
    RAD_SHAPE_PICK(l);
}
static int r4d_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || (g != 128 && g != 256) || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n), opd_none() };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = (n + g - 1) / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_wres_read_had_quant_i8g_dual(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M, s * n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
    };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, s),
                             opd((uint32_t)RAD_F32, s), opd(D, M, s * n) };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_wres_write_read_rmsnorm(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const uint32_t F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, s), opd(F, s), opd(D, M, s * n),
                             opd(F, s), opd(F, n), opd(D, M, n), opd(F, s), opd(F, n),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

static int r4d_shape_wres_write_read_rmsnorm_had_quant_i8g(const RadParam* p, int n_p,
                                                               int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    const int64_t g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || (g != 128 && g != 256) || n % g != 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const uint32_t F = (uint32_t)RAD_F32, Q = (uint32_t)RAD_I8;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, s), opd(F, s), opd(D, M, s * n),
                             opd(F, s), opd(F, n), opd(D, M, n), opd(Q, M, n), opd(F, M, n / g),
                             opd(F, s), opd(F, n), opd(D, M, n), opd(Q, M, n), opd(F, M, n / g) };
    RAD_SHAPE_PICK(l);
}

/* ------------------------------------------------------- schemas abi/rad_op_schemas.h lacks */
#define MESH_ARR(a) (a), NELEM(a)
const RadParamSpec kRadSp_wres_wrn[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 }, { "n", RAD_P_INT, RAD_REQUIRED, 0 }, { "streams", RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_forget", RAD_P_F64, RAD_OPTIONAL, 0 }, { "eps", RAD_P_F64, RAD_REQUIRED, 0 }, { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
const RadOperandSpec kRadSo_wres_wrn[] = {
    { "u", RAD_OPD_IN, 1 }, { "u2", RAD_OPD_IN, 1 }, { "w", RAD_OPD_WEIGHT, 1 },
    { "ret", RAD_OPD_WEIGHT, 1 }, { "s", RAD_OPD_INOUT, 0 }, { "r", RAD_OPD_WEIGHT, 0 },
    { "g", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 }, { "r2", RAD_OPD_WEIGHT, 1 },
    { "g2", RAD_OPD_WEIGHT, 1 }, { "y2", RAD_OPD_OUT, 1 },
};
const RadParamSpec kRadSp_wres_wrn_hq8[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 }, { "n", RAD_P_INT, RAD_REQUIRED, 0 }, { "streams", RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_forget", RAD_P_F64, RAD_OPTIONAL, 0 }, { "eps", RAD_P_F64, RAD_REQUIRED, 0 }, { "group", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
const RadOperandSpec kRadSo_wres_wrn_hq8[] = {
    { "u", RAD_OPD_IN, 1 }, { "u2", RAD_OPD_IN, 1 }, { "w", RAD_OPD_WEIGHT, 1 },
    { "ret", RAD_OPD_WEIGHT, 1 }, { "s", RAD_OPD_INOUT, 0 }, { "r", RAD_OPD_WEIGHT, 0 },
    { "g", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 }, { "r2", RAD_OPD_WEIGHT, 1 }, { "g2", RAD_OPD_WEIGHT, 1 },
    { "y2", RAD_OPD_OUT, 1 }, { "q2", RAD_OPD_OUT, 1 }, { "scale2", RAD_OPD_OUT, 1 },
};
const RadOpSchema kMeshSchemas[] = {
    { "wres_write_read_rmsnorm", MESH_ARR(kRadSp_wres_wrn), MESH_ARR(kRadSo_wres_wrn), "A junction of NemoChonk's wide residual in one pass: wres_write when `u` is present (with `w`, `ret` and `max_forget`; `u2` as there), then for each port -- `r`, `g` -> `y`, and a second `r2`, `g2` -> `y2` when present -- wres_read rounded to the stream dtype and an RMS norm with the f32 gain `g`, y = round((x s) g), s = 1 / sqrt(ss / n + eps). Byte-identical to wres_write, wres_read and rmsnorm except for the order of ss: 1024 lanes, lane j summing the squares of the eight-column chunks j, j + 1024, ... in column order, then an xor butterfly over the lanes (offsets 512 down to 1)." },
    { "wres_write_read_rmsnorm_had_quant_i8g", MESH_ARR(kRadSp_wres_wrn_hq8), MESH_ARR(kRadSo_wres_wrn_hq8), "wres_write_read_rmsnorm with 128-wide Hadamard rotation and per-(row, `group`) int8 quantisation (group 128 or 256) on each read port's bf16-rounded RMS norm output, writing both the unrotated bf16 plane (`y`, `y2`) and the rotated int8 pair (`q`/`scale`, `q2`/`scale2`). Byte-identical to wres_write_read_rmsnorm + had_quant_act_i8g." },
};

/* ------------------------------------------------------------------------------ constraints */
constexpr int kPriority = 50;   /* breaks ties inside this DLL only */
#define R4D_PRIO_ONLY kPriority
static const RadConstraint cGdpUpdate[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpChunk[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 2), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cRelu2Clamped[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWrn[] = {
    C_GE("M", 1), C_GE("n", 1), C_LE("n", 8192), C_GE("streams", 1), C_LE("streams", 8),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWrnHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_LE("n", 8192), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresWrnHadQuantIq8r[] = {
    C_GE("M", 1), C_DIV("n", 2 * R4D_I8_GROUP), C_LE("n", 8192), C_GE("streams", 1),
    C_LE("streams", 8), C_EQ("group", 2 * R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cRelu2ClampedHadQuantIq8r[] = {
    C_GE("M", 1), C_DIV("n", 2 * R4D_I8_GROUP), C_EQ("group", 2 * R4D_I8_GROUP),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cWresHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cWresHadQuantIq8r[] = {
    C_GE("M", 1), C_DIV("n", 2 * R4D_I8_GROUP), C_GE("streams", 1), C_LE("streams", 8),
    C_EQ("group", 2 * R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cGdpGateNormHadQuantI8g[] = {
    C_GE("M", 1), C_DIV("n", R4D_I8_GROUP), C_EQ("head_dim", 64),
    C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};
static const RadConstraint cMqaSparseBf16[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                C_LE("heads", 64), C_EQ("head_dim", 256),
                                                C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                C_IN("kv_dtype", "bf16") };
static const RadConstraint cMqaSparseFp8ds[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                 C_LE("heads", 64), C_EQ("head_dim", 256),
                                                 C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                 C_IN("kv_dtype", "fp8_ds") };
static const RadConstraint cDsaQuantPow2[] = { C_GE("M", 1), C_GE("n", 1), C_LE("n", 4096),
                                               C_IN("dtype", "bf16") };
static const RadConstraint cKvStoreFp8ds[] = { C_GE("M", 1), C_GE("head_dim", 128),
                                               C_LE("head_dim", 4096), C_DIV("head_dim", 128),
                                               C_GE("block_size", 1) };
static const RadConstraint cQuantActFp8G32[] = {
    C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
static const RadConstraint cHadQuantActFp8[] = {
    C_DIV("n", R4D_I8_GROUP), C_EQ("group", R4D_I8_GROUP), C_IN("dtype", "bf16"),
};

/* ------------------------------------------------------------------------------------- rows */
const RadKernelInfo kKernels[] = {
ROW_DEV_NOTUNE("gdp_update_k128_bf16", "gdp_update", "gdn",
    "gated DeltaProduct a token at a time: decay once, householder delta steps, one read; one wave a 32-row state slice in registers",
    "head_k 128, head_v a multiple of 32 up to 128, householder 1..4, prefill and verify (one state a candidate)",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state, f32 arithmetic",
    R4D_PRIO_ONLY, cGdpUpdate, r4d_rad_gdp_update),
ROW_DEV_NOTUNE("gdp_chunk_k128_c64_bf16", "gdp_chunk", "gdn",
    "gated DeltaProduct prefill in the chunked WY form: a parallel preamble (Gram on WMMA, (I + A)^-1 and the block's output and state weights in f32, into scratch), then the sequential scan (state products on WMMA, the weights applied in f32); without scratch, one fused kernel",
    "head_k 128, head_v a multiple of 32 up to 128, householder 2..4, blocks of 64 steps (any `chunk` is served), varlen",
    "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state; the state's WMMA products as bf16 hi + lo pairs, the split form's weights too (three products a k step); scratch about 1 KB a (token, head) at householder 3, 52 MB at 24 heads and 2048 tokens",
    R4D_PRIO_ONLY, cGdpChunk, r4d_rad_gdp_chunk, r4d_rad_gdp_chunk_scratch),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16", "mqa_attn_sparse", "attn",
    "sparse MQA over per-row token slots, distinct K and V, no positions: 16 heads a workgroup on WMMA over 16-key LDS tiles; split over the slot list at <= 16 rows",
    "head_dim=256, one K/V head [K | V] (kv_store at n_head_kv 1), heads 1..64, block_size>=1",
    "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    R4D_PRIO_ONLY, cMqaSparseBf16, r4d_rad_mqa_attn_sparse_h256, r4d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("mqa_attn_sparse_h256_fp8ds", "mqa_attn_sparse", "attn",
    "the same over kv_store_fp8ds's 528-byte rows, dequantised exactly into the bf16 tile as staged",
    "head_dim=256, kv_dtype=fp8_ds [K e4m3 | V e4m3 | 4 f32 scales], heads 1..64, block_size>=1",
    "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
    R4D_PRIO_ONLY, cMqaSparseFp8ds, r4d_rad_mqa_attn_sparse_h256, r4d_rad_mqa_attn_sparse_h256_scratch, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("dsa_quant_pow2_e4m3", "dsa_quant", "attn",
    "rows to E4M3 at one power-of-two f32 scale a row, no transform: a wave a row",
    "n 1..4096; x [R, n] or [rows, k n] read as k rows",
    "bf16 x, fp8_e4m3 codes, f32 scale; libref's bytes",
    R4D_PRIO_ONLY, cDsaQuantPow2, r4d_rad_dsa_quant_pow2, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("kv_store_fp8ds", "kv_store_fp8ds", "attn",
    "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a workgroup a token, a wave a group",
    "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 head_dim / 128]; a negative or out-of-range slot stores nothing",
    "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
    R4D_PRIO_ONLY, cKvStoreFp8ds, r4d_rad_kv_store_fp8ds, nullptr, nullptr, nullptr, nullptr),
ROW_DEV_NOTUNE("relu2_clamped_bf16", "relu2_clamped", "elem",
    "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, with `round` the clamp rounded to bf16 before the square (NemoChonk's routed experts), else one rounding (its shared expert and dense FFN)",
    "any M and n, each operand at its own row pitch; eight columns a thread at 16-byte pitches and bases, else one; a flat grid-stride launch, so a routed step's 10 x tokens rows need no second form",
    "bf16 in and out, f32 arithmetic (device tanhf: within one bf16 ulp of libref's)",
    R4D_PRIO_ONLY, cRelu2Clamped, r4d_rad_relu2_clamped, nullptr, nullptr, nullptr, r4d_shape_unary),
ROW_DEV_NOTUNE("relu2_clamped_quant_fp8_g32", "relu2_clamped_quant_fp8", "quant",
    "fused clamped_relu2 + per-32 E4M3 activation quantiser (optional ue8m0 power-of-two scales and optional bf16 output) for MXFP4 routed experts",
    "n a multiple of 32 and group 32; four 8-lane sub-groups per wave, flat grid-stride over (row, group_32)",
    "bf16 in, E4M3 codes + f32 scale per (row, 32 columns), optional bf16 out; matches relu2_clamped + quant_act_fp8(group=32)",
    R4D_PRIO_ONLY, cQuantActFp8G32, r4d_rad_relu2_clamped_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_quant_fp8),
ROW_DEV_NOTUNE("relu2_clamped_had_quant_i8g", "relu2_clamped_had_quant_i8g", "quant",
    "fused clamped_relu2 + width-128 FWHT + per-128 int8 activation quantiser (optional unrotated bf16 output) for IQ8R shared and dense FFNs",
    "n a multiple of 128 and group 128; one wave32 per 128-column group, zero LDS, flat grid-stride over (row, group_128)",
    "bf16 in, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out; matches relu2_clamped + had_quant_act_i8g",
    R4D_PRIO_ONLY, cHadQuantActFp8, r4d_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_had_quant_i8g),
ROW_DEV_NOTUNE("relu2_clamped_had_quant_iq8r", "relu2_clamped_had_quant_i8g", "quant",
    "relu2_clamped fused with had_quant_act_i8g at IQ8R's group 256: clamped relu^2 rounded to bf16, each 128-wide half rotated in registers, one symmetric int8 scale per (row, 256)",
    "any M, n a multiple of 256, group 256; optional out_bf16 and live row cap",
    "bf16 in, int8 codes and f32 scales per (row, 256) out, optional unrotated bf16 out",
    R4D_PRIO_ONLY, cRelu2ClampedHadQuantIq8r, r4d_rad_relu2_clamped_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_relu2_clamped_had_quant_i8g),
ROW_DEV_NOTUNE("wres_read_bf16", "wres_read", "norm",
    "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k over the packed streams, f32 sum in stream order, one rounding",
    "any M and n, streams 1..8; the logits f32 or bf16, read by every thread; eight columns a thread at 16-byte pitches",
    "bf16 streams and output, f32 or bf16 logits, f32 arithmetic",
    R4D_PRIO_ONLY, cWres, r4d_rad_wres_read, nullptr, nullptr, nullptr, r4d_shape_wres_read),
ROW_DEV_NOTUNE("wres_read_had_quant_i8g", "wres_read_had_quant_i8g", "quant",
    "fused wide-residual read + RMSNorm + width-128 FWHT + per-128 int8 quantiser (optional unrotated bf16 output)",
    "n a multiple of 128, streams 1..8, group 128; register-cached single read of streams for n <= 4096 with 32B LDS",
    "bf16 streams, f32/bf16 logits and gain, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R4D_PRIO_ONLY, cWresHadQuantI8g, r4d_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g),
ROW_DEV_NOTUNE("wres_read_had_quant_i8g_dual", "wres_read_had_quant_i8g_dual", "quant",
    "two fused wide-residual read + RMSNorm + width-128 FWHT + per-128 int8 quantiser ports sharing one read of the wide-residual streams",
    "n a multiple of 128, streams 1..8, group 128; single read of streams for both ports with 64B LDS",
    "bf16 streams, f32/bf16 logits and gains, two sets of int8 codes + f32 scales + optional unrotated bf16 out; byte-identical to two wres_read_had_quant_i8g ops",
    R4D_PRIO_ONLY, cWresHadQuantI8g, r4d_rad_wres_read_had_quant_i8g_dual, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g_dual),
ROW_DEV_NOTUNE("wres_read_had_quant_iq8r", "wres_read_had_quant_i8g", "quant",
    "wres_read_had_quant_i8g at IQ8R's 256-column scale group (each 128-column half rotated independently, one int8 scale per pair)",
    "n a multiple of 256, streams 1..8, group 256; register-cached single read of streams for n <= 6144 with 32B LDS",
    "bf16 streams, f32/bf16 logits and gain, int8 codes + f32 scale per (row, 256 columns), optional unrotated bf16 out",
    R4D_PRIO_ONLY, cWresHadQuantIq8r, r4d_rad_wres_read_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g),
ROW_DEV_NOTUNE("wres_read_had_quant_iq8r_dual", "wres_read_had_quant_i8g_dual", "quant",
    "wres_read_had_quant_i8g_dual at IQ8R's 256-column scale group (each 128-column half rotated independently, one int8 scale per pair)",
    "n a multiple of 256, streams 1..8, group 256; single read of streams for both ports with 64B LDS",
    "bf16 streams, f32/bf16 logits and gains, two sets of int8 codes + f32 scales + optional unrotated bf16 out; byte-identical to two wres_read_had_quant_iq8r ops",
    R4D_PRIO_ONLY, cWresHadQuantIq8r, r4d_rad_wres_read_had_quant_i8g_dual, nullptr, nullptr, nullptr, r4d_shape_wres_read_had_quant_i8g_dual),
ROW_DEV_NOTUNE("gdp_gate_norm_had_quant_i8g", "gdp_gate_norm_had_quant_i8g", "quant",
    "fused GDP output tail: silu(z)*o in f32, per-64-dim head RMSNorm, per-channel gain, single bf16 round, FWHT128, and per-128 int8 quantiser",
    "n a multiple of 128, head_dim 64, group 128; one wave32 per 2 heads (128 cols), zero LDS",
    "bf16 z and o, f32/bf16 gain, int8 codes + f32 scale per (row, 128 columns), optional unrotated bf16 out",
    R4D_PRIO_ONLY, cGdpGateNormHadQuantI8g, r4d_rad_gdp_gate_norm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gdp_gate_norm_had_quant_i8g),
ROW_DEV_NOTUNE("wres_write_read_rmsnorm_bf16", "wres_write_read_rmsnorm", "norm",
    "a NemoChonk wide-residual junction in one pass: the write port (optional), then one or two read ports and their RMS norms, the streams read once",
    "any M, n <= 8192, streams 1..8, the optional write, u2 and second port; one workgroup a row, a thread an eight-column chunk (16-byte loads at 16-byte pitches and bases, else one column at a time), the sum of squares as libref's 1024-lane butterfly",
    "bf16 streams, branch outputs and outputs, f32 or bf16 logits, f32 gains, f32 arithmetic; the coefficients from libref's exp; bit-identical to libref",
    R4D_PRIO_ONLY, cWresWrn, r4d_rad_wres_write_read_rmsnorm, nullptr, nullptr, nullptr, r4d_shape_wres_write_read_rmsnorm),
ROW_DEV_NOTUNE("wres_write_read_rmsnorm_had_quant_i8g", "wres_write_read_rmsnorm_had_quant_i8g", "quant",
    "wres_write_read_rmsnorm fused with 128-wide Hadamard rotation and per-(row, 128) int8 quantisation on each read port",
    "any M, n a multiple of 128 (at most 8192), streams 1..8, group 128, optional write, u2 and second port",
    "bf16 streams and unrotated port outputs, int8 codes and f32 scales per (row, 128) out",
    R4D_PRIO_ONLY, cWresWrnHadQuantI8g, r4d_rad_wres_write_read_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_wres_write_read_rmsnorm_had_quant_i8g),
ROW_DEV_NOTUNE("wres_write_read_rmsnorm_had_quant_iq8r", "wres_write_read_rmsnorm_had_quant_i8g", "quant",
    "wres_write_read_rmsnorm fused with 128-wide Hadamard rotation and IQ8R per-(row, 256) int8 quantisation on each read port",
    "any M, n a multiple of 256 (at most 8192), streams 1..8, group 256, optional write, u2 and second port",
    "bf16 streams and unrotated port outputs, int8 codes and f32 scales per (row, 256) out",
    R4D_PRIO_ONLY, cWresWrnHadQuantIq8r, r4d_rad_wres_write_read_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_wres_write_read_rmsnorm_had_quant_i8g),
ROW_DEV_NOTUNE("wres_write_bf16", "wres_write", "norm",
    "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k), U = u or round(u + u2), the coefficients from the write and retention logits rounded to bf16",
    "any M and n, streams 1..8, optional u2; eight columns a thread at 16-byte pitches",
    "bf16 branch outputs and streams, f32 or bf16 logits, f32 arithmetic",
    R4D_PRIO_ONLY, cWres, r4d_rad_wres_write, nullptr, nullptr, nullptr, r4d_shape_wres_write),
};

/* The shared schema where the ABI has the op, else this library's own. An op neither names is a build
 * mistake; it is left out here and the loader refuses its row. */
const std::vector<const RadOpSchema*>& schemas() {
    static const std::vector<const RadOpSchema*> all = [] {
        std::vector<const RadOpSchema*> v;
        for (const RadKernelInfo& k : kKernels) {
            const RadOpSchema* sc = rad_op_schema_find(k.op);
            for (const RadOpSchema& m : kMeshSchemas)
                if (!sc && !strcmp(m.op, k.op)) sc = &m;
            bool seen = false;
            for (const RadOpSchema* s : v) seen |= s == sc;
            if (sc && !seen) v.push_back(sc);
        }
        return v;
    }();
    return all;
}
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }
extern "C" int rad_kernel_schema_count(void) { return (int)schemas().size(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < (int)schemas().size() ? schemas()[(size_t)i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < NELEM(kKernels) ? &kKernels[i] : nullptr;
}
/* All state and scratch belong to the call, as in libr4d's rows for the same units. */
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < NELEM(kKernels); }
