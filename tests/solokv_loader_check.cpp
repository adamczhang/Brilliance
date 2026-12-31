#include "solokv_weights.h"

#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s solokv_bf16.safetensors\n", argv[0]); return 2; }
    solokv::Weights w;
    std::string err;
    if (!solokv::load_bf16_safetensors(argv[1], w, err)) {
        std::fprintf(stderr, "SoloKV loader FAILED: %s\n", err.c_str());
        return 1;
    }
    std::printf("SoloKV loader PASS: far=%zu E_k_rope=%zu D_k_rope=%zu E_k_nope=%zu D_k_nope=%zu E_v=%zu D_v=%zu\n",
                w.far_k_log_scale.size(), w.e_k_rope.size(), w.d_k_rope.size(), w.e_k_nope.size(),
                w.d_k_nope.size(), w.e_v.size(), w.d_v.size());
    return 0;
}
