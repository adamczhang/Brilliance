// Three opt-in prefill rows. Keep the ordinary DS41 fallback and fusion contracts.
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_gpu_shapes.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#define RAD_FUSE_PFX r4d
#define RAD_FUSE_UPFX R4D
#define RAD_FUSE_IS_R4D 1
#define RAD_FUSE_AR_ONLY 0
#include "rad_gpu_fuse.h"

const void** pearce_r4d_dispatch_log = nullptr;
int pearce_r4d_dispatch_cap = 0;
int pearce_r4d_dispatch_n = 0;

using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_idx;

extern "C" int r4d_shape_mhc_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    const uint32_t D = RAD_BF16;
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),                              /* h */
        opd((uint32_t)RAD_F32, hc * (hc + 2), hc * n),  /* fn */
        opd((uint32_t)RAD_F32, 3),                      /* scale */
        opd((uint32_t)RAD_F32, hc * (hc + 2)),          /* base */
        opd((uint32_t)RAD_F32, M, hc),                  /* pre */
        opd((uint32_t)RAD_F32, M, hc),                  /* post */
        opd((uint32_t)RAD_F32, M, hc * hc),             /* comb */
    };
    RAD_SHAPE_PICK(l);
}

extern "C" int r4d_shape_rope_rows_roundtrip(const RadParam* p, int n_p, int operand,
                                             RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), nh = pi(p, n_p, "n_head"), hd = pi(p, n_p, "head_dim");
    const int64_t rot = pi(p, n_p, "rot"), off = pi(p, n_p, "off", -1), block = pi(p, n_p, "block");
    if (M <= 0 || nh < 1 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd || block < 1 ||
        (nh * hd) % block)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = RAD_BF16;
    const RadOpdDesc l[] = {
        opd(D, M, nh * hd),                /* x, in place */
        opd((uint32_t)RAD_F32, M, rot),    /* cos_sin */
        opd_idx(M, 0, M),                  /* positions */
    };
    RAD_SHAPE_PICK(l);
}
namespace {
const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "pearce_r4d", "0.1.0",
    "Pearcenator DeepSeek 4.1 RDNA4 tiled prefill", PEARCE_R4D_BUILD_TARGET,
};

constexpr RadConstraint mix[] = {
    C_GE("M", 64), C_EQ("hc", 4), C_GE("n", 256), C_DIV("n", 256),
    C_GE("iterations", 1), C_LE("iterations", 256), C_IN("dtype", "bf16"),
};
#define ROPE_PARAMS \
    C_GE("M", 128), C_GE("n_head", 1), C_GE("head_dim", 8), C_DIV("head_dim", 8), \
    C_GE("rot", 8), C_DIV("rot", 8), C_GE("off", 0), C_DIV("off", 8), C_GE("inverse", 0), \
    C_LE("inverse", 1), C_IN("mode", "gptj"), C_EQ("block", 32), C_IN("dtype", "bf16")
constexpr RadConstraint fp8[] = {ROPE_PARAMS, C_IN("format", "fp8_e4m3"), C_IN("scale", "ue8m0 f32")};
constexpr RadConstraint fp4[] = {ROPE_PARAMS, C_IN("format", "fp4_e2m1"), C_IN("scale", "ue8m0 e4m3")};
#undef ROPE_PARAMS

const RadKernelInfo kKernels[] = {
    ROW_DEV_NOTUNE("pearce_mhc_mix_bf16", "mhc_mix", "norm",
        "Stage BF16 activations once per 1024-column chunk", "M >= 64, hc 4",
        "BF16 input, FP32 gates", 100, mix, r4d_rad_mhc_mix, r4d_rad_mhc_mix_scratch,
        nullptr, nullptr, r4d_shape_mhc_mix),
    ROW_DEV_NOTUNE("pearce_rope_rows_roundtrip_fp8_bf16", "rope_rows_roundtrip", "attn",
        "Vector rotary and E4M3 round trip", "M >= 128, GPT-J, block 32",
        "BF16 in place", 100, fp8, r4d_rad_rope_rows_roundtrip, nullptr, nullptr, nullptr,
        r4d_shape_rope_rows_roundtrip, nullptr, r4d_fuse_rope_rows_roundtrip),
    ROW_DEV_NOTUNE("pearce_rope_rows_roundtrip_fp4_bf16", "rope_rows_roundtrip", "attn",
        "Vector rotary and E2M1 round trip", "M >= 128, GPT-J, block 32",
        "BF16 in place", 100, fp4, r4d_rad_rope_rows_roundtrip, nullptr, nullptr, nullptr,
        r4d_shape_rope_rows_roundtrip, nullptr, r4d_fuse_rope_rows_roundtrip),
};

const RadKernelSchemaSubset& schemas() {
    static const auto subset = rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return subset;
}
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }
extern "C" int rad_kernel_schema_count(void) { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr;
}
extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < NELEM(kKernels) ? &kKernels[i] : nullptr;
}
/* All state and scratch belong to the call, as in the original libr4d rows. */
extern "C" int rad_kernel_concurrent(int i) { return i >= 0 && i < NELEM(kKernels); }
