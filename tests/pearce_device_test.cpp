// Direct launches intentionally exercise the short-row fallback below the selector's M >= 64.
#include "device_test_util.h"
#include "rad_plugin.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>

namespace {
using namespace rad_devtest;

const RadKernelInfo* row(const KernelPlugin& lib, const char* op, const char* variant = "") {
    auto* k = lib.find_if([&](const RadKernelInfo* r) {
        return r->domain == RAD_DOMAIN_DEVICE && r->op && !std::strcmp(r->op, op) && r->name &&
               std::strstr(r->name, "bf16") && std::strstr(r->name, variant) && r->launch;
    });
    if (!k) {
        std::fprintf(stderr, "missing device row %s %s bf16\n", op, variant);
        std::exit(1);
    }
    return k;
}

template<class T>
std::vector<T> values(size_t count, unsigned seed, float scale = 1.f) {
    std::vector<T> v(count);
    for (auto& x : v) {
        seed = seed * 1664525u + 1013904223u;
        float f = (int(seed >> 8) - 8388608) * (scale / 8388608.f);
        if constexpr (sizeof(T) == 2) x = rad_f32_to_bf16(f);
        else x = f;
    }
    return v;
}

// Each output owns full pitched rows, including trailing padding after the last row.
template<class T>
struct Output {
    int m, n, pitch;
    std::vector<T> initial;
    Device<T> stock, candidate;
    Output(int rows, int cols, int pad, std::vector<T> data = {})
        : m(rows), n(cols), pitch(n + pad),
          initial(data.empty() ? std::vector<T>(m * pitch, T(-777)) : std::move(data)),
          stock(initial), candidate(initial) {}
    RadTensor tensor(bool test) {
        return tens(test ? candidate.p : stock.p, sizeof(T) == 2 ? RAD_BF16 : RAD_F32,
                    {m, n}, {pitch, 1});
    }
    void check(const std::string& label) const {
        auto a = stock.get(), b = candidate.get();
        for (int i = 0; i < m * pitch; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(T)) ||
                (i % pitch >= n && std::memcmp(&a[i], &initial[i], sizeof(T)))) {
                std::fprintf(stderr, "%s M=%d pitch=%d mismatch at row %d column %d\n",
                             label.c_str(), m, pitch, i / pitch, i % pitch);
                std::exit(1);
            }
        }
    }
};

// Explicit timing mode only. Keep allocations, initialization and readback outside events.
bool timing = false;
void time_kernel(const RadKernelInfo* k, const RadArgs& a) {
    hipEvent_t begin, end;
    hipcheck(hipEventCreate(&begin));
    hipcheck(hipEventCreate(&end));
    constexpr int repeats = 32;
    std::array<float, 7> us{};
    for (auto& sample : us) {
        hipcheck(hipEventRecord(begin));
        for (int i = 0; i < repeats; ++i) {
            if (k->launch(&a, nullptr) != RAD_OK) {
                std::fprintf(stderr, "%s timing launch failed\n", k->name);
                std::exit(1);
            }
        }
        hipcheck(hipEventRecord(end));
        hipcheck(hipEventSynchronize(end));
        float ms;
        hipcheck(hipEventElapsedTime(&ms, begin, end));
        sample = ms * 1000 / repeats;
    }
    std::sort(us.begin(), us.end());
    std::printf("%s M=%lld median_us=%.3f\n", k->name, rad_args_geti_or(&a, "M", 0), us[3]);
    hipcheck(hipEventDestroy(begin));
    hipcheck(hipEventDestroy(end));
}

void run(const RadKernelInfo* k, std::initializer_list<RadTensor> ts,
         std::initializer_list<RadParam> ps, bool scratch = false) {
    RadArgs a{};
    a.t = ts.begin(); a.n_t = int(ts.size());
    a.p = ps.begin(); a.n_p = int(ps.size());
    if (scratch) {
        if (!k->scratch || (a.scratch_bytes = k->scratch(&a)) <= 0) {
            std::fprintf(stderr, "%s missing scratch for M=%lld\n", k->name, rad_args_geti_or(&a, "M", 0));
            std::exit(1);
        }
        hipcheck(hipMalloc(&a.scratch, a.scratch_bytes), "scratch");
    }
    int rc = k->launch(&a, nullptr);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "%s launch returned %d\n", k->name, rc);
        std::exit(1);
    }
    hipcheck(hipDeviceSynchronize(), k->name);
    if (timing) time_kernel(k, a);
    if (a.scratch) hipcheck(hipFree(a.scratch));
}

void mix(const KernelPlugin& stock, const KernelPlugin& candidate, int m, int pad,
         int hc = 4, int n = 5120) {
    const int width = hc * n, pitch = width + pad, fp = width + 2 * pad, count = hc * (hc + 2);
    Device<uint16_t> h(values<uint16_t>(m * pitch, 1));
    Device<float> fn(values<float>(count * fp, 2, .01f)), scale({.6f, .8f, 1.f}),
                  base(values<float>(count, 3));
    Output<float> pre(m, hc, pad), post(m, hc, 2 * pad), comb(m, hc * hc, 3 * pad);
    for (bool test : {false, true})
        run(row(test ? candidate : stock, "mhc_mix"),
            {tens(h.p, RAD_BF16, {m, width}, {pitch, 1}),
             tens(fn.p, RAD_F32, {count, width}, {fp, 1}), tens(scale.p, RAD_F32, {3}),
             tens(base.p, RAD_F32, {count}), pre.tensor(test), post.tensor(test), comb.tensor(test)},
            {pint("M", m), pint("n", n), pint("hc", hc), pint("iterations", 20),
             pf64("eps", 1e-5), pf64("hc_eps", 1e-6), pstr("dtype", "bf16")}, true);
    pre.check("pre"); post.check("post"); comb.check("comb");
}

void rope(const KernelPlugin& stock, const KernelPlugin& candidate, int m, int pad,
          const char* mode, bool fp8, int block = 32) {
    constexpr int n = 4 * 512, rot = 64;
    Output<uint16_t> x(m, n, pad, values<uint16_t>(m * (n + pad), 4));
    std::vector<float> table(m * (rot + pad));
    std::vector<int32_t> positions(m);
    for (int r = 0; r < m; ++r) {
        positions[r] = m - 1 - r;
        for (int j = 0; j < rot / 2; ++j) {
            float angle = float(r + 1) / (j + 1);
            table[r * (rot + pad) + j] = std::cos(angle);
            table[r * (rot + pad) + j + rot / 2] = std::sin(angle);
        }
    }
    Device<float> cs(table);
    Device<int32_t> pos(positions);
    for (bool test : {false, true})
        run(row(test ? candidate : stock, "rope_rows_roundtrip", fp8 ? "fp8" : "fp4"),
            {x.tensor(test), tens(cs.p, RAD_F32, {m, rot}, {rot + pad, 1}), tens(pos.p, RAD_I32, {m})},
            {pint("M", m), pint("n_head", 4), pint("head_dim", 512), pint("rot", rot),
             pint("off", 448), pstr("mode", mode), pint("inverse", fp8), pint("block", block),
             pstr("format", fp8 ? "fp8_e4m3" : "fp4_e2m1"),
             pstr("scale", block == 16 ? "e4m3" : "ue8m0"), pstr("dtype", "bf16")});
    x.check(std::string(mode) + (fp8 ? " fp8" : " fp4") + " block=" + std::to_string(block));
}

} // namespace

int main(int argc, char** argv) {
    timing = argc == 4 && !std::strcmp(argv[3], "--timing");
    if (argc != 3 && !timing) {
        std::fprintf(stderr, "usage: pearce_device_test libr4d.dll pearce_r4d.dll [--timing]\n");
        return 2;
    }
    if (int rc = rad_devtest::require_hip_device(argv[1])) return rc;
    KernelPlugin r4d, pearce;
    if (!r4d.open(argv[1], false) || !pearce.open(argv[2], false)) {
        const char* err = dlerror();
        std::fprintf(stderr, "plugin load failed: %s\n", err ? err : "missing kernel catalogue");
        return 1;
    }
    if (pearce.handle == r4d.handle) {
        std::fprintf(stderr, "expected two distinct plugins\n");
        return 1;
    }
    if (timing) {
        for (int m : {64, 128, 512}) {
            mix(r4d, pearce, m, 0);
            for (bool fp8 : {false, true}) rope(r4d, pearce, m, 0, "gptj", fp8);
        }
        return 0;
    }
    for (int m : {1, 63, 64, 65, 127, 128, 129, 512}) {
        mix(r4d, pearce, m, 0);
        for (auto mode : {"gptj", "neox"})
            for (bool fp8 : {false, true}) rope(r4d, pearce, m, 0, mode, fp8);
        std::printf("M=%d contiguous outputs match\n", m);
    }
    mix(r4d, pearce, 129, 8);
    mix(r4d, pearce, 129, 3, 3, 257);
    for (bool fp8 : {false, true}) rope(r4d, pearce, 129, 8, "gptj", fp8);
    rope(r4d, pearce, 129, 3, "gptj", true);
    rope(r4d, pearce, 129, 3, "gptj", false, 16);
    std::puts("Padded outputs and fallback shapes match");
    return 0;
}
