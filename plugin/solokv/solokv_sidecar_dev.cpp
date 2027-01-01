#include "solokv_sidecar.h"

#include "rad_device.h"

namespace solokv {

int upload_tier(const std::string& path, int tier_hint, DeviceTier& out, std::string& err) {
    out = DeviceTier{};
    RawWeights w;
    if (!load_tier_raw(path, tier_hint, w, err)) return RAD_E_INVAL;
    out.sh = tier_shape(w.tier);
    out.sh.layers = w.layers;
    std::vector<uint8_t> image;
    std::vector<float> far;
    if (!pack_tier_image(w, image, far, err)) return RAD_E_INVAL;
    out.bf16_bytes = (int64_t)image.size();
    out.far_bytes = (int64_t)(far.size() * 4);
    out.bf16 = rad_dev_alloc(out.bf16_bytes, RAD_MEM_DEVICE);
    out.far = rad_dev_alloc(out.far_bytes, RAD_MEM_DEVICE);
    if (!out.bf16 || !out.far) {
        err = "rad_dev_alloc failed";
        release_tier(out);
        return RAD_E_DEVICE;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        err = "rad_stream_create failed";
        release_tier(out);
        return RAD_E_DEVICE;
    }
    int rc = rad_memcpy_async(out.bf16, image.data(), out.bf16_bytes, s);
    if (rc >= 0) rc = rad_memcpy_async(out.far, far.data(), out.far_bytes, s);
    if (rc >= 0) rc = rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        err = "sidecar upload failed";
        release_tier(out);
        return RAD_E_DEVICE;
    }
    return RAD_OK;
}

int upload_bf16_tier(const std::string& path, DeviceTier& out, std::string& err) {
    return upload_tier(path, TIER_BF16, out, err);
}

void release_tier(DeviceTier& d) {
    if (d.bf16) rad_dev_free(d.bf16, RAD_MEM_DEVICE);
    if (d.far) rad_dev_free(d.far, RAD_MEM_DEVICE);
    d = DeviceTier{};
}

}  // namespace solokv
