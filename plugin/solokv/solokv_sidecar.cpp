#include "solokv_sidecar.h"

#include <cstring>

namespace solokv {

bool pack_tier_image(const RawWeights& w, std::vector<uint8_t>& bf16, std::vector<float>& far,
                     std::string& err) {
    TierShape sh = tier_shape(w.tier);
    sh.layers = w.layers;
    if (w.r_dim != sh.r_dim || w.d_abs != sh.d_abs) {
        err = "tier geometry mismatch in the loaded tensors";
        return false;
    }
    const TierOffsets o = tier_offsets(sh);
    const size_t n = (size_t)o.bf16_bytes / 2;
    size_t have = 0;
    have += w.e_k_rope.size();
    have += w.d_k_rope.size();
    have += w.e_k_nope.size();
    have += w.d_k_nope.size();
    have += w.e_v.size();
    have += w.d_v.size();
    const size_t n_far = (size_t)w.layers * G;
    if (have != n || w.far_k_log_scale.size() != n_far) {
        err = "sidecar size mismatch: " + std::to_string(have) + " BF16 values, expected " +
              std::to_string(n) + "; far " + std::to_string(w.far_k_log_scale.size()) + " expected " +
              std::to_string(n_far);
        return false;
    }
    bf16.assign((size_t)o.bf16_bytes, 0);
    auto put = [&](size_t off, const std::vector<uint16_t>& v) {
        if (!v.empty()) std::memcpy(bf16.data() + off, v.data(), v.size() * 2);
    };
    put((size_t)o.ek_rope, w.e_k_rope);
    put((size_t)o.dk_rope, w.d_k_rope);
    put((size_t)o.ek_nope, w.e_k_nope);
    put((size_t)o.dk_nope, w.d_k_nope);
    put((size_t)o.ev, w.e_v);
    put((size_t)o.dv, w.d_v);
    far = w.far_k_log_scale;
    return true;
}

namespace {
const uint16_t* at(const DeviceTier& d, int l, int64_t base, int64_t rows, int64_t cols) {
    if (!d.bf16 || l < 0 || l >= d.sh.layers) return nullptr;
    return (const uint16_t*)((const char*)d.bf16 + base) + (int64_t)l * rows * cols;
}
}  // namespace

const uint16_t* tier_e_k_rope(const DeviceTier& d, int l) {
    return at(d, l, tier_offsets(d.sh).ek_rope, d.sh.r_dim, INR);
}
const uint16_t* tier_d_k_rope(const DeviceTier& d, int l) {
    return at(d, l, tier_offsets(d.sh).dk_rope, INR, d.sh.r_dim);
}
const uint16_t* tier_e_k_nope(const DeviceTier& d, int l) {
    return at(d, l, tier_offsets(d.sh).ek_nope, d.sh.d_abs, INN);
}
const uint16_t* tier_d_k_nope(const DeviceTier& d, int l) {
    return at(d, l, tier_offsets(d.sh).dk_nope, INN, d.sh.d_abs);
}
const uint16_t* tier_e_v(const DeviceTier& d, int l) {
    return at(d, l, tier_offsets(d.sh).ev, d.sh.d_abs, INV);
}
const uint16_t* tier_d_v(const DeviceTier& d, int l) {
    return at(d, l, tier_offsets(d.sh).dv, INV, d.sh.d_abs);
}
const float* tier_far(const DeviceTier& d, int l) {
    if (!d.far || l < 0 || l >= d.sh.layers) return nullptr;
    return (const float*)d.far + (int64_t)l * G;
}

}  // namespace solokv
