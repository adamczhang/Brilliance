// Adapted from zzpanic/gguf-on-radiance v0.1.1 tests/sb2/layout_hook_test.cpp (Apache-2.0).
/* The layout hook with Q4G_IQ2S_SB2 off and on: what it stores for an iq2_s expert weight, and that its unrelayout gives
 * the planes back. Built from the plugin's own q4g_layout.cpp and libquant. Run twice with arguments 0 and 1. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "lq_ggml_planes.h"
#include "q4g_sb2.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
extern "C" int q4g_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int q4g_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" int q4g_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

static int fails = 0;
static void check(bool ok, const char* what) { std::printf("  %-58s %s\n", what, ok ? "ok" : "FAILED"); fails += !ok; }

static void run(int64_t K, bool moe, const char* label, lq::ggml::ggml_type type = lq::ggml::GGML_TYPE_IQ2_S) {
    const int64_t rows = 96;
    const lq::ggml::PlaneKind* k = lq::ggml::plane_kind(type);
    if (!k || !k->unpack) { check(false, "unpack available"); return; }
    const RadEncoding e = lq::ggml::encoding_of(type);
    const int64_t nb = K / k->block, rb = nb * int64_t(k->block_bytes);
    std::vector<uint8_t> aos((size_t)(rows * rb));
    std::mt19937_64 r(K * 7 + moe);
    for (auto& b : aos) b = (uint8_t)r();
    std::vector<std::vector<uint8_t>> pl((size_t)e.n_planes);
    RadTensor planes[RAD_ENC_MAX_PLANES]{};
    std::vector<void*> all((size_t)e.n_planes);
    for (int i = 0; i < e.n_planes; ++i) {
        int64_t pr, pc; rad_enc_plane_dims(&e.plane[i], rows, K, &pr, &pc);
        pl[(size_t)i].assign((size_t)rad_enc_plane_bytes(&e.plane[i], rows, K), 0);
        planes[i].data = pl[(size_t)i].data(); planes[i].rank = 2; planes[i].shape[0] = pr; planes[i].shape[1] = pc;
        planes[i].dtype = e.plane[i].dtype; all[(size_t)i] = pl[(size_t)i].data();
    }
    auto prow = [&](int i, int64_t rr) -> uint8_t* {
        const RadEncPlane& p = e.plane[i];
        if (p.kind == RAD_PLANE_TABLE || (p.block[0] == 0 && p.block[1] == 0)) return nullptr;
        return pl[(size_t)i].data() + rr * rad_enc_row_bytes(p.dtype, planes[i].shape[1]);
    };
    std::vector<uint8_t*> row((size_t)e.n_planes);
    for (int64_t rr = 0; rr < rows; ++rr) {
        for (int i = 0; i < e.n_planes; ++i) row[(size_t)i] = prow(i, rr);
        k->unpack(aos.data() + rr * rb, nb, row.data());
    }
    lq::ggml::write_shared(type, e, all.data());
    std::vector<RadParam> p = { RAD_STR("type", k->name), RAD_INT("K", K), RAD_INT("N", rows) };
    if (moe) p.push_back(RAD_INT("n_expert", 512));
    int sel[RAD_ENC_MAX_PLANES]; for (int i = 0; i < e.n_planes; ++i) sel[i] = i;
    RadLayout L{};
    const int st = q4g_ggml_layout(p.data(), (int)p.size(), 1, &e, sel, planes, e.n_planes, &L);
    const std::string tag = std::string("ggml_") + k->name;
    const bool want = type == lq::ggml::GGML_TYPE_IQ2_S && moe && K % 512 == 0 && q4g_sb2::on();
    std::printf("%s (K %lld, %s): tag %s, %lld bytes\n", label, (long long)K, moe ? "expert" : "dense", st == 0 && L.tag ? L.tag : "?", (long long)L.bytes);
    check(st == 0 && L.bytes == rows * rb && L.shape[1] == rb, "same shape and bytes as the native form");
    check(st == 0 && L.tag && !std::strcmp(L.tag, want ? "ggml_iq2_s_sb2" : tag.c_str()), want ? "tag says sb2" : "tag matches the block type");
    if (st != RAD_OK || L.bytes != rows * rb) return;
    std::vector<uint8_t> dst((size_t)L.bytes);
    check(q4g_ggml_relayout(p.data(), (int)p.size(), 1, &e, sel, planes, e.n_planes, dst.data(), (int64_t)dst.size()) == 0, "relayout ran");
    std::vector<uint8_t> expect = aos;
    if (want) q4g_sb2::pack_rows(expect.data(), (long long)expect.size());
    check(dst == expect, want ? "stored bytes = the native blocks rearranged as sb2" : "stored bytes = the native blocks");
    std::vector<std::vector<uint8_t>> back = pl;
    for (auto& b : back) std::fill(b.begin(), b.end(), 0xCD);
    RadTensor bp[RAD_ENC_MAX_PLANES]; std::memcpy(bp, planes, sizeof bp);
    for (int i = 0; i < e.n_planes; ++i) bp[i].data = back[(size_t)i].data();
    check(q4g_ggml_unrelayout(p.data(), (int)p.size(), 1, &e, sel, dst.data(), (int64_t)dst.size(), bp, e.n_planes) == 0 && back == pl,
          "unrelayout gives every plane back, byte for byte");
}

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) {
        std::fprintf(stderr, "usage: q4g_layout_hook_test 0|1\n");
        return 2;
    }
#ifdef _WIN32
    if (_putenv_s("Q4G_IQ2S_SB2", argv[1])) return 2;
#else
    if (setenv("Q4G_IQ2S_SB2", argv[1], 1)) return 2;
#endif
    check(q4g_sb2::on() == (argv[1][0] == '1'), "requested layout mode active");
    std::printf("Q4G_IQ2S_SB2 %s\n", q4g_sb2::on() ? "on" : "off");
    run(2560, true, "routed gate_up");
    run(1280, true, "an expert with K % 512 != 0");
    run(2560, false, "dense");
    using namespace lq::ggml;
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q3_K, GGML_TYPE_IQ2_XS,
                      GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS})
        run(512, type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ1_M, "v0.1.4", type);
    std::printf("%s\n", fails ? "FAILED" : "all checks passed");
    return fails != 0;
}
