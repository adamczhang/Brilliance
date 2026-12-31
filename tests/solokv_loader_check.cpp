#include "solokv_weights.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const char* tier = argc > 1 ? argv[1] : std::getenv("SOLOKV_TIER");
    if (!tier || !*tier) {
        std::printf("no sidecar file: pass solokv_bf16.safetensors or set SOLOKV_TIER (skipped)\n");
        return 77;
    }
    solokv::Weights w;
    std::string err;
    if (!solokv::load_bf16_safetensors(tier, w, err)) {
        std::fprintf(stderr, "SoloKV loader FAILED: %s\n", err.c_str());
        return 1;
    }
    std::printf("SoloKV loader PASS: far=%zu E_k_rope=%zu D_k_rope=%zu E_k_nope=%zu D_k_nope=%zu E_v=%zu D_v=%zu\n",
                w.far_k_log_scale.size(), w.e_k_rope.size(), w.d_k_rope.size(), w.e_k_nope.size(),
                w.d_k_nope.size(), w.e_v.size(), w.d_v.size());
    return 0;
}
