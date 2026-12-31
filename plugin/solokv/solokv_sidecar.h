#pragma once
// SoloKV tiers: host image layout and device upload for the official sidecars.
//
// The six BF16 matrices are packed layer-major in the file's own shape order, so layer l's
// operand is a contiguous [rows, cols] slice and needs no repack on the way to a solokvk op.
// The tier's geometry (r_dim, d_abs) and quantisation modes are those of the official
// solokv_<tier>.safetensors metadata; the runtime quantisation is applied to the paged slot row
// by the writer (solokv_write_paged) and decoded by the attention kernel.
#include <cstdint>
#include <string>
#include <vector>

#include "solokv_weights.h"

namespace solokv {

struct TierOffsets {
    int64_t ek_rope, dk_rope, ek_nope, dk_nope, ev, dv;  // bytes into the BF16 image
    int64_t bf16_bytes, far_bytes;
};

inline TierOffsets tier_offsets(const TierShape& sh) {
    TierOffsets o{};
    const int64_t R = sh.r_dim, A = sh.d_abs;
    const int64_t n_kr = (int64_t)L * R * INR, n_knot = (int64_t)L * INR * R;
    const int64_t n_kn = (int64_t)L * A * INN, n_dkn = (int64_t)L * INN * A;
    const int64_t n_ev = (int64_t)L * A * INV, n_dv = (int64_t)L * INV * A;
    o.ek_rope = 0;
    o.dk_rope = o.ek_rope + n_kr * 2;
    o.ek_nope = o.dk_rope + n_knot * 2;
    o.dk_nope = o.ek_nope + n_kn * 2;
    o.ev = o.dk_nope + n_dkn * 2;
    o.dv = o.ev + n_ev * 2;
    o.bf16_bytes = o.dv + n_dv * 2;
    o.far_bytes = N_FAR * 4;
    return o;
}
inline TierOffsets tier_offsets() { return tier_offsets(tier_shape(TIER_BF16)); }

// One BF16 device allocation for the six matrices and one F32 allocation for the far scales.
// Pointers are RAD_MEM_DEVICE allocations owned by the tier; release_tier frees them.
struct DeviceTier {
    void* bf16 = nullptr;
    void* far = nullptr;
    int64_t bf16_bytes = 0;
    int64_t far_bytes = 0;
    TierShape sh{};   /* geometry + paged-row layout of the uploaded tier */
};

// Packs the host weights into the device image layout (contiguous image + far plane).
bool pack_tier_image(const RawWeights& w, std::vector<uint8_t>& bf16, std::vector<float>& far,
                     std::string& err);
inline bool pack_bf16_image(const RawWeights& w, std::vector<uint8_t>& bf16,
                            std::vector<float>& far, std::string& err) {
    return pack_tier_image(w, bf16, far, err);
}

// Loads the official sidecar (tier_hint >= 0 selects the tier; -1 takes it from the metadata) and
// uploads both planes with rad_dev_alloc/rad_memcpy_async. Returns 0 (RAD_OK) on success.
int upload_tier(const std::string& path, int tier_hint, DeviceTier& out, std::string& err);
int upload_bf16_tier(const std::string& path, DeviceTier& out, std::string& err);
void release_tier(DeviceTier& d);

// Per-layer device pointers, null when the tier is empty or l is out of [0, L).
const uint16_t* tier_e_k_rope(const DeviceTier& d, int l);
const uint16_t* tier_d_k_rope(const DeviceTier& d, int l);
const uint16_t* tier_e_k_nope(const DeviceTier& d, int l);
const uint16_t* tier_d_k_nope(const DeviceTier& d, int l);
const uint16_t* tier_e_v(const DeviceTier& d, int l);
const uint16_t* tier_d_v(const DeviceTier& d, int l);
const float* tier_far(const DeviceTier& d, int l);

}  // namespace solokv
