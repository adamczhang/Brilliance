// Sidecar checks: raw BF16 load equals the widened load, the device image packs each layer
// contiguously, and the upload round-trips the bytes (when a GPU is present).
#include "solokv_sidecar.h"

#include "rad_device.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* The engine executable exports the device layer to plugins; a standalone test links the ABI
 * static library alone, so it stands these seven calls up on the HIP runtime itself (the same
 * contract the engine's implementation has: device pointers for RAD_MEM_DEVICE). */
extern "C" {
int rad_dev_count(void) {
    int n = 0;
    return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}
void* rad_dev_alloc(int64_t bytes, int kind) {
    (void)kind;
    void* p = nullptr;
    return bytes > 0 && hipMalloc(&p, (size_t)bytes) == hipSuccess ? p : nullptr;
}
void rad_dev_free(void* p, int kind) {
    (void)kind;
    if (p) (void)hipFree(p);
}
int rad_stream_create(RadStream* out, int high_priority) {
    (void)high_priority;
    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) return -1;
    *out = (RadStream)s;
    return 0;
}
void rad_stream_destroy(RadStream s) { (void)hipStreamDestroy((hipStream_t)s); }
int rad_stream_sync(RadStream s) {
    return hipStreamSynchronize((hipStream_t)s) == hipSuccess ? 0 : -1;
}
int rad_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    return hipMemcpyAsync(dst, src, (size_t)bytes, hipMemcpyDefault, (hipStream_t)s) == hipSuccess
               ? 0
               : -1;
}
}

static bool same_bits(const std::vector<uint16_t>& raw, const std::vector<float>& wide) {
    if (raw.size() != wide.size()) return false;
    for (size_t i = 0; i < raw.size(); ++i) {
        uint32_t u = (uint32_t)raw[i] << 16;
        float v;
        std::memcpy(&v, &u, 4);
        if (std::memcmp(&v, &wide[i], 4) != 0) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* tier = argc > 1 ? argv[1] : std::getenv("SOLOKV_TIER");
    if (!tier || !*tier) {
        std::printf("no sidecar file: pass solokv_bf16.safetensors or set SOLOKV_TIER (skipped)\n");
        return 77;
    }
    std::string err;
    solokv::RawWeights raw;
    if (!solokv::load_bf16_raw(tier, raw, err)) {
        std::printf("raw load failed: %s\n", err.c_str());
        return 1;
    }
    solokv::Weights wide;
    if (!solokv::load_bf16_safetensors(tier, wide, err)) {
        std::printf("wide load failed: %s\n", err.c_str());
        return 1;
    }
    bool ok = same_bits(raw.e_k_rope, wide.e_k_rope) && same_bits(raw.d_k_rope, wide.d_k_rope) &&
              same_bits(raw.e_k_nope, wide.e_k_nope) &&
              same_bits(raw.d_k_nope, wide.d_k_nope) && same_bits(raw.e_v, wide.e_v) &&
              same_bits(raw.d_v, wide.d_v) &&
              raw.far_k_log_scale.size() == wide.far_k_log_scale.size() &&
              std::memcmp(raw.far_k_log_scale.data(), wide.far_k_log_scale.data(),
                          raw.far_k_log_scale.size() * 4) == 0;
    std::printf("raw==wide %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    std::vector<uint8_t> image;
    std::vector<float> far;
    if (!solokv::pack_bf16_image(raw, image, far, err)) {
        std::printf("pack failed: %s\n", err.c_str());
        return 1;
    }
    solokv::TierShape tsh = solokv::tier_shape(solokv::TIER_BF16);
    tsh.layers = raw.layers;
    const solokv::TierOffsets o = solokv::tier_offsets(tsh);
    bool packed = image.size() == (size_t)o.bf16_bytes &&
                  far.size() == (size_t)raw.layers * solokv::G;
    auto slice_ok = [&](size_t at, const std::vector<uint16_t>& v) {
        return packed && std::memcmp(image.data() + at, v.data(), v.size() * 2) == 0;
    };
    packed = packed && slice_ok((size_t)o.ek_rope, raw.e_k_rope) &&
             slice_ok((size_t)o.dk_rope, raw.d_k_rope) &&
             slice_ok((size_t)o.ek_nope, raw.e_k_nope) &&
             slice_ok((size_t)o.dk_nope, raw.d_k_nope) && slice_ok((size_t)o.ev, raw.e_v) &&
             slice_ok((size_t)o.dv, raw.d_v) &&
             std::memcmp(far.data(), raw.far_k_log_scale.data(), far.size() * 4) == 0;
    std::printf("pack %s (bf16 %lld B, far %lld B)\n", packed ? "PASS" : "FAIL",
                (long long)o.bf16_bytes, (long long)o.far_bytes);
    if (!packed) return 1;

    const int ndev = rad_dev_count();
    std::printf("dev count=%d\n", ndev);
    if (ndev < 1) {
        std::printf("upload SKIP (no device)\n");
        return 0;
    }
    /* The toolchain HIP runtime on this machine has been seen to fault inside its allocator when
     * the process has not made a device current; the engine always does this before declaring. */
    (void)hipSetDevice(0);
    solokv::DeviceTier dev;
    std::printf("uploading...\n");
    const int rc = solokv::upload_bf16_tier(tier, dev, err);
    std::printf("upload rc=%d\n", rc);
    if (rc != RAD_OK) {
        std::printf("upload failed: %s (%d)\n", err.c_str(), rc);
        return 1;
    }
    std::vector<uint8_t> back(image.size(), 0);
    std::vector<float> far_back(far.size(), 0.f);
    RadStream s = nullptr;
    int crc = rad_stream_create(&s, 0);
    if (crc >= 0) crc = rad_memcpy_async(back.data(), dev.bf16, (int64_t)back.size(), s);
    if (crc >= 0) crc = rad_memcpy_async(far_back.data(), dev.far, (int64_t)(far.size() * 4), s);
    if (crc >= 0) crc = rad_stream_sync(s);
    if (s) rad_stream_destroy(s);
    bool up = crc >= 0 && back == image &&
              std::memcmp(far_back.data(), far.data(), far.size() * 4) == 0;
    // The per-layer accessors must land on each layer's slice.
    for (int l = 0; up && l < dev.sh.layers; ++l) {
        const uint16_t* p = solokv::tier_e_k_rope(dev, l);
        up = p == (const uint16_t*)((const char*)dev.bf16 + o.ek_rope) +
                      (int64_t)l * solokv::RR * solokv::INR;
        const uint16_t* d = solokv::tier_d_v(dev, l);
        up = up && d == (const uint16_t*)((const char*)dev.bf16 + o.dv) +
                                 (int64_t)l * solokv::INV * solokv::DA;
        const float* f = solokv::tier_far(dev, l);
        up = up && f == (const float*)dev.far + (int64_t)l * solokv::G;
    }
    std::printf("upload roundtrip %s\n", up ? "PASS" : "FAIL");
    solokv::release_tier(dev);
    return up ? 0 : 1;
}
