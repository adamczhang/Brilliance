/* Direct RX 7900 XT comparison of the R3D attn_kv_sink_h256 row against
 * libref's independent ref_attn_kv_sink.  The BF16 Q.K and F16 P.V WMMA
 * fragment mappings are exercised with random, distinct values in both
 * half-waves and nonzero sinks/accumulators; the cases include ragged
 * batches, the causal boundary and a window. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "device_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::tens;

constexpr int D = 256;

struct Case {
    const char* name;
    int heads, window;
    std::vector<int> qlen, prefix;
    float swamp;
};

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

void run_case(Case c, const KernelPlugin& r3d, const KernelPlugin& ref) {
    const RadKernelInfo* rr = r3d.row("attn_kv_sink_h256");
    const RadKernelInfo* rf = ref.row("ref_attn_kv_sink");
    if (!rr || !rf) {
        check(false, std::string(c.name) + ": rows present");
        return;
    }
    int M = 0, N = 0;
    std::vector<int32_t> cuq{0}, cuk{0};
    for (size_t s = 0; s < c.qlen.size(); ++s) {
        M += c.qlen[s];
        N += c.qlen[s] + c.prefix[s];
        cuq.push_back(M);
        cuk.push_back(N);
    }
    std::vector<uint16_t> q((size_t)M * c.heads * D), k((size_t)N * c.heads * D),
        v((size_t)N * c.heads * D);
    std::mt19937 rng(0x51c0du + (unsigned)c.heads * 977u + (unsigned)c.window);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (auto& x : q) x = rad_f32_to_bf16(dist(rng));
    for (auto& x : k) x = rad_f32_to_bf16(dist(rng));
    for (auto& x : v) x = rad_f32_to_bf16(dist(rng) * 2.0f);
    std::vector<float> sinks((size_t)c.heads);
    for (int h = 0; h < c.heads; ++h) sinks[(size_t)h] = (h == 0 && c.swamp != 0.0f)
        ? c.swamp : (float)(0.25 + 0.137 * h);

    Device<uint16_t> dq(q), dk(k), dv(v);
    Device<int32_t> dcuq(cuq), dcuk(cuk);
    Device<float> dsinks(sinks);
    Device<uint16_t> dout(std::vector<uint16_t>((size_t)M * c.heads * D, 0));

    std::vector<RadTensor> td{
        tens(dq.p, RAD_BF16, {M, c.heads, D}), tens(dk.p, RAD_BF16, {N, c.heads, D}),
        tens(dv.p, RAD_BF16, {N, c.heads, D}), tens(dcuq.p, RAD_I32, {(int64_t)cuq.size()}),
        tens(dcuk.p, RAD_I32, {(int64_t)cuk.size()}), tens(dsinks.p, RAD_F32, {c.heads}),
        tens(dout.p, RAD_BF16, {M, c.heads, D})};
    std::vector<RadParam> pd{
        pint("M", M), pint("N", N), pint("heads", c.heads), pint("head_dim", D),
        pint("window", c.window), pf64("scale", 1.0 / 16.0), pstr("dtype", "bf16")};
    RadArgs a{};
    a.t = td.data(); a.n_t = (int)td.size(); a.p = pd.data(); a.n_p = (int)pd.size();
    a.world_size = 1;
    const int rc = rr->launch(&a, nullptr);
    const std::vector<uint16_t> got = dout.get();

    std::vector<uint16_t> want((size_t)M * c.heads * D, 0);
    std::vector<RadTensor> th{
        tens((void*)q.data(), RAD_BF16, {M, c.heads, D}), tens((void*)k.data(), RAD_BF16, {N, c.heads, D}),
        tens((void*)v.data(), RAD_BF16, {N, c.heads, D}), tens((void*)cuq.data(), RAD_I32, {(int64_t)cuq.size()}),
        tens((void*)cuk.data(), RAD_I32, {(int64_t)cuk.size()}), tens((void*)sinks.data(), RAD_F32, {c.heads}),
        tens((void*)want.data(), RAD_BF16, {M, c.heads, D})};
    RadArgs ah{};
    ah.t = th.data(); ah.n_t = (int)th.size(); ah.p = pd.data(); ah.n_p = (int)pd.size();
    ah.world_size = 1;
    const int wrc = rf->launch(&ah, nullptr);

    double max_abs = 0, worst_rel = 0;
    int bad = 0;
    for (int r = 0; r < M; ++r) {
        for (int h = 0; h < c.heads; ++h) {
            double num = 0, den = 0;
            for (int e = 0; e < D; ++e) {
                const size_t i = ((size_t)r * c.heads + h) * D + (size_t)e;
                const double g = rad_bf16_to_f32(got[i]);
                const double w = rad_bf16_to_f32(want[i]);
                const double d = std::fabs(g - w);
                bad += !(std::isfinite(g) && d <= 2e-3 + 8e-3 * std::fabs(w));
                max_abs = std::max(max_abs, d);
                num += d * d;
                den += w * w;
            }
            if (den > 0) worst_rel = std::max(worst_rel, std::sqrt(num / den));
        }
    }
    char buf[240];
    std::snprintf(buf, sizeof buf,
                  "%s: M=%d N=%d heads=%d head_dim=%d window=%d, "
                  "max|err|=%.3g worst_rel=%.3g, tolerance=2e-3+8e-3|ref| and rel<=5e-3",
                  c.name, M, N, c.heads, D, c.window, max_abs, worst_rel);
    check(rc == RAD_OK && wrc == RAD_OK && bad == 0 && worst_rel <= 5e-3, buf);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libr3d.dll libref.dll\n", argv[0]);
        return 2;
    }
    if (const int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r3d, ref;
    if (!rad_devtest::open_r4d_and_ref(r3d, ref, argv[1], argv[2])) return 1;
    std::printf("selected row: attn_kv_sink_h256; reference: ref_attn_kv_sink\n");
    const Case cases[] = {
        {"ragged 1+0,16+0,64+511,100+37, window 512", 2, 512, {1, 16, 64, 100}, {0, 0, 511, 37}, 0.0f},
        {"64 heads, window 512, swamping sink", 64, 512, {20}, {5}, 40.0f},
        {"window edge 513 rows, window 512", 1, 512, {513}, {0}, 0.0f},
        {"prefix 2047, window 0", 3, 0, {2}, {2047}, 0.0f},
        {"window 3, causal first row", 4, 3, {7}, {0}, 0.0f},
    };
    for (const Case& c : cases) run_case(c, r3d, ref);
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
