// SoloKV sidecar loader check: the official BF16 tier loads, and the layer count comes from
// the safetensors metadata (L_fa) rather than the historical compile-time constant.
#include "solokv_weights.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

/* Writes a synthetic solokv_v2 file with 1-layer tensors and the given L_fa metadata. The
 * weights are zeros (finite), which is enough for the shape/metadata checks. */
bool write_synth(const std::filesystem::path& p, const char* lfa) {
    struct T { const char* name; const char* dtype; long long rows, cols; };
    const T ts[] = {
        { "far_k_log_scale", "F32", 1, 2 },
        { "E_k_rope", "BF16", 192, 128 },
        { "D_k_rope", "BF16", 128, 192 },
        { "E_k_nope", "BF16", 1856, 384 },
        { "D_k_nope", "BF16", 384, 1856 },
        { "E_v", "BF16", 1856, 512 },
        { "D_v", "BF16", 512, 1856 },
    };
    long long off = 0;
    std::string h = std::string("{\"__metadata__\":{\"format\":\"solokv_v2\",\"tier\":\"bf16\","
                                "\"quant_mode\":\"bf16\",\"quant_rope\":\"bf16\",\"quant_abs\":\"bf16\","
                                "\"block_rope_dims\":\"192\",\"d_abs\":\"1856\",\"d_slot\":\"2048\","
                                "\"L_fa\":\"") + lfa + "\"}";
    for (const T& t : ts) {
        const long long bytes = t.rows * t.cols * (!std::strcmp(t.dtype, "F32") ? 4 : 2);
        const std::string shape = !std::strcmp(t.name, "far_k_log_scale")
            ? "[1,2]" : "[1," + std::to_string(t.rows) + "," + std::to_string(t.cols) + "]";
        h += std::string(",\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":" + shape +
             ",\"data_offsets\":[" +
             std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    }
    h += "}";
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    const uint64_t hlen = (uint64_t)h.size();
    unsigned char lenb[8];
    for (int i = 0; i < 8; ++i) lenb[i] = (unsigned char)((hlen >> (8 * i)) & 0xff);
    f.write((const char*)lenb, 8);
    f.write(h.data(), (std::streamsize)h.size());
    std::vector<char> zeros(size_t(1) << 20, 0);
    long long left = off;
    while (left > 0) {
        const long long n = left > (long long)zeros.size() ? (long long)zeros.size() : left;
        f.write(zeros.data(), (std::streamsize)n);
        left -= n;
    }
    return (bool)f;
}

}  // namespace

int main(int argc, char** argv) {
    const char* tier = argc > 1 ? argv[1] : std::getenv("SOLOKV_TIER");
    bool ok = true;

    /* Dynamic L: 1-layer metadata with 1-layer tensors loads as 1 layer. */
    {
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
        const std::filesystem::path p1 = dir / "solokv_synth_l1.safetensors";
        const std::filesystem::path p2 = dir / "solokv_synth_l2_bad.safetensors";
        if (write_synth(p1, "1") && write_synth(p2, "2")) {
            solokv::RawWeights raw;
            solokv::Weights wide;
            std::string err;
            const bool r1 = solokv::load_bf16_raw(p1.string(), raw, err);
            const bool w1 = solokv::load_bf16_safetensors(p1.string(), wide, err);
            const bool dyn_ok = r1 && w1 && raw.layers == 1 && wide.layers == 1 &&
                                raw.far_k_log_scale.size() == 2 &&
                                raw.e_k_rope.size() == (size_t)192 * 128;
            /* L_fa says 2 but the tensors only carry 1 layer: must be rejected. */
            solokv::RawWeights bad;
            std::string err2;
            const bool r2 = solokv::load_bf16_raw(p2.string(), bad, err2);
            const bool rej_ok = !r2;
            std::printf("SoloKV dynamic L_fa: L=1 load=%d layers=%d, L=2/1-layer rejected=%d | %s\n",
                        (int)r1, raw.layers, (int)rej_ok, (dyn_ok && rej_ok) ? "PASS" : "FAIL");
            ok = ok && dyn_ok && rej_ok;
            std::filesystem::remove(p1, ec);
            std::filesystem::remove(p2, ec);
        } else {
            std::printf("SoloKV dynamic L_fa: could not write synthetic sidecar | SKIP\n");
        }
    }

    if (!tier || !*tier) {
        std::printf("no sidecar file: pass solokv_bf16.safetensors or set SOLOKV_TIER (skipped)\n");
        return ok ? 77 : 1;
    }
    solokv::Weights w;
    std::string err;
    if (!solokv::load_bf16_safetensors(tier, w, err)) {
        std::fprintf(stderr, "SoloKV loader FAILED: %s\n", err.c_str());
        return 1;
    }
    std::printf("SoloKV loader PASS: layers=%d far=%zu E_k_rope=%zu D_k_rope=%zu E_k_nope=%zu "
                "D_k_nope=%zu E_v=%zu D_v=%zu\n",
                w.layers, w.far_k_log_scale.size(), w.e_k_rope.size(), w.d_k_rope.size(),
                w.e_k_nope.size(), w.d_k_nope.size(), w.e_v.size(), w.d_v.size());
    return ok ? 0 : 1;
}
