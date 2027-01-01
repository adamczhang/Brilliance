#pragma once
// SoloKV (DELOS) sidecar weights for Qwen4-35B-A3B: the four official tiers.
// Shapes and metadata are those of the official solokv_*.safetensors files
// (solokv_v2 format: BF16 projection matrices + F32 far_k_log_scale + a JSON metadata header).
#include <cstdint>
#include <string>
#include <vector>

namespace solokv {
constexpr int L = 10, H = 16, G = 2, HD = 256, DR = 64, DN = 192;
constexpr int INR = G * DR, INN = G * DN, INV = G * HD;
/* BF16 tier geometry, kept for the existing PoC/loader tests. */
constexpr int RR = 192, DA = 1856;

/* Tier ids, the order of solokv_manifest.json's `tiers`. */
enum { TIER_BF16 = 0, TIER_FP8 = 1, TIER_INT4 = 2, TIER_EXTREME = 3, N_TIERS = 4 };
/* One slot slice's runtime quantisation (the official QUANT_MODE_TO_ID). */
enum { Q_BF16 = 0, Q_FP8 = 1, Q_INT4 = 2 };

/* Geometry and paged-row layout of one tier, following the official SoloKVPagedLayout:
 *   cr_bytes  = r_dim*2 (bf16) | r_dim (fp8) | r_dim/2 (int4)
 *   ca_bytes  = d_abs*2 (bf16) | d_abs (fp8) | d_abs/2 (int4)
 *   crs_bytes = 0 | 2 | (r_dim/64)*2      (rope scales)
 *   cas_bytes = 0 | 2 | (d_abs/64)*2      (abs scales)
 *   off_cr=0, off_ca=align16(off_cr+cr_bytes), off_crs=align16(off_ca+ca_bytes),
 *   off_cas=align16(off_crs+crs_bytes), row_bytes=align16(off_cas+cas_bytes).
 * The BF16 tier's row is 4096 bytes ([192 bf16 | 1856 bf16]) and is identical to the layout the
 * earlier BF16-only port wrote. */
struct TierShape {
    int tier = TIER_BF16;
    int layers = L;       /* L_fa from the safetensors metadata (full-attention layers) */
    int r_dim = RR;       /* block_rope_dims: 192 for bf16/fp8/int4, 64 for extreme */
    int d_abs = DA;       /* 1856 or 960 */
    int q_rope = Q_BF16;  /* Q_* */
    int q_abs = Q_BF16;
    int off_cr = 0, off_ca = 384, off_crs = 4096, off_cas = 4096;
    int row_bytes = 4096;
};

inline TierShape tier_shape(int tier) {
    TierShape s{};
    s.tier = tier;
    switch (tier) {
        case TIER_FP8: s.r_dim = 192; s.d_abs = 1856; s.q_rope = Q_BF16; s.q_abs = Q_FP8; break;
        case TIER_INT4: s.r_dim = 192; s.d_abs = 1856; s.q_rope = Q_FP8; s.q_abs = Q_INT4; break;
        case TIER_EXTREME: s.r_dim = 64; s.d_abs = 960; s.q_rope = Q_FP8; s.q_abs = Q_INT4; break;
        default: s.r_dim = 192; s.d_abs = 1856; s.q_rope = Q_BF16; s.q_abs = Q_BF16; break;
    }
    auto align16 = [](int v) { return (v + 15) & ~15; };
    const int cr = s.q_rope == Q_BF16 ? s.r_dim * 2 : (s.q_rope == Q_FP8 ? s.r_dim : s.r_dim / 2);
    const int ca = s.q_abs == Q_BF16 ? s.d_abs * 2 : (s.q_abs == Q_FP8 ? s.d_abs : s.d_abs / 2);
    const int crs = s.q_rope == Q_BF16 ? 0 : (s.q_rope == Q_FP8 ? 2 : (s.r_dim / 64) * 2);
    const int cas = s.q_abs == Q_BF16 ? 0 : (s.q_abs == Q_FP8 ? 2 : (s.d_abs / 64) * 2);
    s.off_cr = 0;
    s.off_ca = align16(cr);
    s.off_crs = align16(s.off_ca + ca);
    s.off_cas = align16(s.off_crs + crs);
    s.row_bytes = align16(s.off_cas + cas);
    return s;
}
inline int tier_from_name(const char* name) {
    if (!name) return -1;
    std::string n(name);
    if (n == "bf16") return TIER_BF16;
    if (n == "fp8") return TIER_FP8;
    if (n == "int4") return TIER_INT4;
    if (n == "extreme") return TIER_EXTREME;
    return -1;
}
inline const char* tier_name(int tier) {
    switch (tier) {
        case TIER_FP8: return "fp8";
        case TIER_INT4: return "int4";
        case TIER_EXTREME: return "extreme";
        default: return "bf16";
    }
}

constexpr int64_t N_FAR = (int64_t)L * G;
constexpr int64_t N_KR = (int64_t)L * RR * INR;
constexpr int64_t N_KNOT = (int64_t)L * INR * RR;
constexpr int64_t N_KN = (int64_t)L * DA * INN;
constexpr int64_t N_DKN = (int64_t)L * INN * DA;
constexpr int64_t N_EV = (int64_t)L * DA * INV;
constexpr int64_t N_DV = (int64_t)L * INV * DA;

struct Weights {
    int layers = L;
    std::vector<float> far_k_log_scale;  // raw f32 [L*G], caller exponentiates/clamps
    std::vector<float> e_k_rope;         // [L, RR, INR]
    std::vector<float> d_k_rope;         // [L, INR, RR]
    std::vector<float> e_k_nope;         // [L, DA, INN]
    std::vector<float> d_k_nope;         // [L, INN, DA]
    std::vector<float> e_v;              // [L, DA, INV]
    std::vector<float> d_v;              // [L, INV, DA]
};

// Loads the official solokv_bf16.safetensors layout. BF16 values are widened exactly to f32.
bool load_bf16_safetensors(const std::string& path, Weights& out, std::string& err);

// The official file kept as it stores it: BF16 projection matrices (the fp8/int4/extreme files
// hold the same BF16 matrices, with tier-specific dimensions or folding; the tier only changes the
// runtime quantisation of the slot row) and the F32 far scales.
struct RawWeights {
    int tier = TIER_BF16, layers = L, r_dim = RR, d_abs = DA, q_rope = Q_BF16, q_abs = Q_BF16;
    std::vector<float> far_k_log_scale;  // [L, G] F32
    std::vector<uint16_t> e_k_rope;      // [L, r_dim, INR] BF16
    std::vector<uint16_t> d_k_rope;      // [L, INR, r_dim] BF16
    std::vector<uint16_t> e_k_nope;      // [L, d_abs, INN] BF16
    std::vector<uint16_t> d_k_nope;      // [L, INN, d_abs] BF16
    std::vector<uint16_t> e_v;           // [L, d_abs, INV] BF16
    std::vector<uint16_t> d_v;           // [L, INV, d_abs] BF16
};
// Loads a tier file. tier_hint >= 0 selects the tier (validated against the file's metadata:
// quant mode and block_rope_dims/d_abs must agree); -1 takes the tier from the metadata.
bool load_tier_raw(const std::string& path, int tier_hint, RawWeights& out, std::string& err);
bool load_bf16_raw(const std::string& path, RawWeights& out, std::string& err);
}  // namespace solokv
