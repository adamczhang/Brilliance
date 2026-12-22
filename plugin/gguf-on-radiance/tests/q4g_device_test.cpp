// Adapted from zzpanic/gguf-on-radiance v0.1.1 tests/rerank_gpu_check.cpp
// and rows_check.cpp (Apache-2.0). Direct catalogue launches, correctness only.
#include "device_test_util.h"
#include "rad_plugin.h"
#include "rerank_cases.h"
#include <exception>

namespace {
using namespace rad_devtest;

void run(const RadKernelInfo* k, std::initializer_list<RadTensor> ts, std::initializer_list<RadParam> ps) {
    if (!k->launch) {
        std::fprintf(stderr, "%s has no launch function\n", k->name);
        std::exit(1);
    }
    const int rc = launch(k->launch, ts, ps);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "%s launch returned %d\n", k->name, rc);
        std::exit(1);
    }
    if (k->domain == RAD_DOMAIN_DEVICE) hipcheck(hipDeviceSynchronize(), k->name);
}

const RadKernelInfo* reference(const KernelPlugin& ref, const char* name, const char* op) {
    auto* k = ref.row_or_throw(name, op);
    if (k->domain != RAD_DOMAIN_HOST) {
        std::fprintf(stderr, "%s is not a host reference\n", name);
        std::exit(1);
    }
    return k;
}

void check_rerank(const KernelPlugin& lib, const rerank::Case& c) {
    auto* k = lib.row_or_throw(c.kernel, "logit_rerank", true);
    Device<uint16_t> x(c.x);
    Device<uint8_t> w(c.w);
    for (int width : {c.row_bytes, c.k}) {
        for (int pad : {0, 3}) {
            const int pitch = c.r + pad, size = c.m * pitch + 16;
            std::vector<int32_t> ids(size, 0x5a5a5a5a);
            std::vector<float> scores(size, -1234567.f);
            for (int t = 0; t < c.m; ++t)
                std::copy_n(c.input.data() + t * c.r, c.r, ids.data() + t * pitch);
            Device<int32_t> di(ids);
            Device<float> dv(scores);
            auto index = tens(di.p, RAD_I32, {c.m, c.r}, {pitch, 1});
            // Both input and output point at the same ids, as in the MTP block.
            // The catalogue row supplies the GGUF type.
            run(k, {tens(x.p, RAD_BF16, {c.m, c.k}), tens(w.p, RAD_U8, {c.v, width}),
                    index, index, tens(dv.p, RAD_F32, {c.m, c.r}, {pitch, 1}), RadTensor{}},
                   {pint("M", c.m), pint("R", c.r), pint("n_vocab", c.v), pint("n_embd", c.k),
                    pint("vocab_off", c.offset), pstr("dtype", "bf16")});
            const auto out = di.get();
            const auto val = dv.get();
            for (int t = 0; t < c.m; ++t) {
                std::copy_n(c.ids.data() + t * c.r, c.r, ids.data() + t * pitch);
                std::copy_n(c.values.data() + t * c.r, c.r, scores.data() + t * pitch);
            }
            for (int i = 0; i < size; ++i) {
                if (out[i] != ids[i] || std::memcmp(&val[i], &scores[i], sizeof(float))) {
                    std::fprintf(stderr, "width=%d pitch=%d got=(%d,%.9g) expected=(%d,%.9g)\n",
                                 width, pitch, out[i], val[i], ids[i], scores[i]);
                    c.fail("device output or guard mismatch", i);
                }
            }
        }
    }
}

void check_regroup(const KernelPlugin& lib, const KernelPlugin& ref) {
    auto* cpu = reference(ref, "q4g_ref_regroup", "q4g_ssm_regroup");
    auto* gpu = lib.row_or_throw("q4g_ssm_regroup", "q4g_ssm_regroup", true);
    constexpr int m = 3, heads = 12, groups = 4, hv = 128, n = heads * hv;
    std::vector<uint16_t> x(m * (n + 8)), expected(m * (n + 16), 0xffff);
    std::iota(x.begin(), x.end(), uint16_t(1));
    Device<uint16_t> dx(x), dy(expected);
    for (bool device : {false, true}) {
        run(device ? gpu : cpu,
            {tens(device ? dx.p : x.data(), RAD_BF16, {m, n}, {n + 8, 1}),
             tens(device ? dy.p : expected.data(), RAD_BF16, {m, n}, {n + 16, 1})},
            {pint("M", m), pint("head_v", hv), pint("n_head_v", heads), pint("n_group", groups),
             pstr("dtype", "bf16")});
    }
    if (dy.get() != expected) {
        std::fprintf(stderr, "ssm_regroup differs from q4g_ref\n");
        std::exit(1);
    }
}

constexpr int experts = 32, top_k = 4, max_m = 16, n = 64, k = 512;
constexpr int xp = k + 8, yp = n + 16;
constexpr uint16_t guard = 0x7fc1;

struct Route {
    std::vector<int32_t> slots, offsets;
    Route(const int* picks, int m) : offsets(experts + 1, 0) {
        for (int e = 0; e < experts; ++e) {
            for (int i = 0; i < m * top_k; ++i)
                if (picks[i] == e) slots.push_back(i);
            offsets[e + 1] = int32_t(slots.size());
        }
    }
};

struct Format {
    const char *type, *row;
    int block, bytes;
};

// Known unit weights, independent of the device decoder. Cross the M=16
// boundary and cover the partial final tile with an exact integer dot.
void check_unit_weights(const KernelPlugin& lib, const char* type, int bytes, bool logits) {
    constexpr int cols = 256, width = 32;
    const bool small = bytes == 18 || bytes == 22;
    const int pitch = bytes * (small ? 8 : 1);
    std::vector<uint8_t> blocks(width * pitch);
    for (int i = 0; i < width * pitch; i += bytes) {
        auto* b = blocks.data() + i;
        if (small) {
            b[1] = 0x3c;
            if (bytes == 22) std::fill_n(b + 2, 4, 0xff);
            std::fill_n(b + bytes - 16, 16, bytes == 22 ? 0x11 : 0x99);
        } else if (logits) { // IQ4_XS, scale 33 - 32, code 8
            b[1] = 0x3c;
            b[2] = b[3] = 0xaa;
            std::fill_n(b + 4, 4, 0x11);
            std::fill_n(b + 8, 128, 0x88);
        } else { // Q3_K, scale 33 - 32, code 5 - 4
            std::fill_n(b, 32, 0xff);
            std::fill_n(b + 32, 64, 0x55);
            std::fill_n(b + 96, 8, 0x11);
            std::fill_n(b + 104, 4, 0xaa);
            b[109] = 0x3c;
        }
    }
    Device<uint8_t> weights(blocks);
    for (int rows : {1, 17}) {
        const char* name = logits ? (rows == 1 ? "q4g_logits_gemv" : "q4g_logits_tiled") :
            small ? (rows == 1 ? "q4g_gemm32_gemv" : "q4g_gemm32_tiled") :
                    (rows == 1 ? "q4g_gemm_gemv" : "q4g_gemm_tiled");
        const auto* kernel = lib.row_or_throw(name, logits ? "logits_gemm_ggml" : "gemm_nt_ggml", true);
        std::vector<uint16_t> input(rows * cols);
        for (int i = 0; i < rows; ++i)
            std::fill_n(input.data() + i * cols, cols, rad_f32_to_bf16(float(i + 1)));
        Device<uint16_t> x(input);
        const auto evaluate = [&](auto zero, auto dtype) {
            using Value = decltype(zero);
            Device<Value> y(std::vector<Value>(rows * width + 16, zero));
            run(kernel, {tens(x.p, RAD_BF16, {rows, cols}), tens(weights.p, RAD_U8, {width, pitch}),
                         tens(y.p, dtype, {rows, width})},
                {pstr("type", type), pint("M", rows), pint(logits ? "n_vocab" : "N", width),
                 pint(logits ? "n_embd" : "K", cols), pstr("dtype", "bf16")});
            const auto got = y.get();
            for (int i = 0; i < int(got.size()); ++i) {
                const float dot = float(cols * (i / width + 1));
                const Value want = i >= rows * width ? zero :
                    (logits ? Value(dot) : Value(rad_f32_to_bf16(dot)));
                if (got[i] != want) {
                    std::fprintf(stderr, "%s %s at %d: got %g expected %g\n", type, name, i,
                                 double(got[i]), double(want));
                    std::exit(1);
                }
            }
        };
        if (logits) evaluate(0.f, RAD_F32);
        else evaluate(uint16_t(0), RAD_BF16);
    }
    std::printf("%s unit weights match for decode and prefill\n", type);
}

void check_experts(const KernelPlugin& lib, const KernelPlugin& ref, Format f) {
    auto* gpu = lib.row_or_throw(f.row, "moe_gemm_ggml", true);
    auto* cpu = reference(ref, "q4g_ref_moe", "moe_gemm_ggml");
    const bool q2 = !std::strcmp(f.type, "q2_0");
    const int rb = k / f.block * f.bytes;
    std::mt19937 rng(11);
    std::vector<uint8_t> w(experts * n * rb);
    std::vector<float> logical;
    if (q2) logical.resize(experts * n * k);
    for (int b = 0; b < int(w.size()) / f.bytes; ++b) {
        auto* p = w.data() + b * f.bytes;
        // Powers of two and small integer activations make Q2_0 sums exact
        // in either order, including the host reference's serial dot product.
        const int shift = int(rng() % 4);
        const uint16_t d = uint16_t(0x2800 + shift * 1024);
        std::memcpy(p, &d, 2);
        for (int i = 2; i < f.bytes; ++i) p[i] = uint8_t(rng());
        if (!std::strcmp(f.type, "iq1_m")) {
            // The four high nibbles together encode a finite fp16 scale.
            for (int j = 0; j < 4; ++j)
                p[49 + 2*j] = uint8_t((p[49 + 2*j] & 15) | (((d >> (4*j)) & 15) << 4));
        }
        if (!std::strcmp(f.type, "q3_K")) std::memcpy(p + 108, &d, 2);
        if (q2) {
            for (int j = 0; j < 64; ++j) {
                const int code = (p[2 + j / 4] >> (2 * (j % 4))) & 3;
                logical[b * 64 + j] = (code - 1) * (1 << shift) / 32.f;
            }
        }
    }
    Device<uint8_t> dw(w);
    std::vector<uint8_t*> table(experts);
    for (int e = 0; e < experts; ++e) table[e] = dw.p + e * n * rb;
    Device<uint8_t*> dt(table);
    std::vector<uint16_t> x(max_m * xp);
    for (auto& value : x) value = rad_f32_to_bf16(float(int(rng() % 17) - 8));
    Device<uint16_t> dx(x);

    auto evaluate = [&](const int* picks, int first, int m) {
        Route route(picks, m);
        const int rows = m * top_k;
        Device<int32_t> slots(route.slots), offsets(route.offsets);
        std::vector<uint16_t> expected(rows * yp + 32, guard);
        Device<uint16_t> output(expected);
        const std::initializer_list<RadParam> params = {
            pstr("type", f.type), pint("M", m), pint("N", n), pint("K", k),
            pint("n_expert", experts), pint("top_k", top_k), pstr("a_order", "token"), pstr("dtype", "bf16")};
        run(gpu, {tens(dx.p + first * xp, RAD_BF16, {m, k}, {xp, 1}),
                  tens(dt.p, RAD_U8, {experts, n, rb}, {0, rb, 1}),
                  tens(slots.p, RAD_I32, {rows}), tens(offsets.p, RAD_I32, {experts + 1}),
                  tens(output.p, RAD_BF16, {rows, n}, {yp, 1})}, params);
        const auto got = output.get();
        if (q2) {
            run(cpu, {tens(x.data() + first * xp, RAD_BF16, {m, k}, {xp, 1}),
                      tens(logical.data(), RAD_F32, {experts, n, k}),
                      tens(route.slots.data(), RAD_I32, {rows}), tens(route.offsets.data(), RAD_I32, {experts + 1}),
                      tens(expected.data(), RAD_BF16, {rows, n}, {yp, 1})}, params);
        }
        std::vector<uint16_t> flat(rows * n);
        for (int i = 0; i < int(got.size()); ++i) {
            const bool data = i < rows * yp && i % yp < n;
            if ((data && (got[i] & 0x7f80) == 0x7f80) || ((!data || q2) && got[i] != expected[i])) {
                std::fprintf(stderr, "%s M=%d first=%d output[%d]=%04x (%s)\n", f.type, m, first, i,
                             unsigned(got[i]), !data ? "guard" : q2 ? "reference mismatch" : "nonfinite");
                std::exit(1);
            }
            if (data) flat[route.slots[i / yp] * n + i % yp] = got[i];
        }
        return flat;
    };

    // Reuse each single-token output for all prefixes of the same routing.
    // One routing deliberately sends every token to the same first expert.
    for (int rep = 0; rep < 4; ++rep) {
        std::vector<int> picks, pool(experts);
        std::iota(pool.begin(), pool.end(), 0);
        std::vector<uint16_t> singles;
        for (int t = 0; t < max_m; ++t) {
            std::shuffle(pool.begin() + (rep == 0 ? 1 : 0), pool.end(), rng);
            picks.insert(picks.end(), pool.begin(), pool.begin() + top_k);
            auto one = evaluate(picks.data() + t * top_k, t, 1);
            singles.insert(singles.end(), one.begin(), one.end());
        }
        for (int m : {1, 2, 4, 8, 16}) {
            const auto batch = evaluate(picks.data(), 0, m);
            const auto diff = std::mismatch(batch.begin(), batch.end(), singles.begin());
            if (diff.first != batch.end()) {
                const int i = int(diff.first - batch.begin());
                std::fprintf(stderr, "%s routing=%d M=%d token=%d expert=%d col=%d batch=%04x single=%04x\n",
                             f.type, rep, m, i / (top_k * n), picks[i / n], i % n,
                             unsigned(*diff.first), unsigned(*diff.second));
                std::exit(1);
            }
        }
    }
    std::printf("%s expert rows match for M=1,2,4,8,16%s\n", f.type, q2 ? " and match q4g_ref" : "");
}
} // namespace

static int check_device(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: q4g_device_test q4g_kernels.dll q4g_ref.dll\n");
        return 2;
    }
    if (int rc = rad_devtest::require_hip_device(argv[1])) return rc;
    hipDeviceProp_t prop{};
    rad_devtest::hipcheck(hipGetDeviceProperties(&prop, 0), "device properties");
    if (std::strncmp(prop.gcnArchName, "gfx1201", 7) ||
        (prop.gcnArchName[7] && prop.gcnArchName[7] != ':')) {
        std::printf("card %s is not gfx1201: skipped\n", prop.gcnArchName);
        return 77;
    }
    for (auto name : {"Q4G_I8", "Q4G_IQ2S_SB2"}) {
        const char* v = std::getenv(name);
        if (v && *v && std::strcmp(v, "0")) {
            std::fprintf(stderr, "exact, standard-layout comparison requires %s unset or 0\n", name);
            return 2;
        }
    }
    try {
        KernelPlugin lib, ref;
        lib.open_or_throw(argv[1], false);
        ref.open_or_throw(argv[2], false);
        if (lib.handle == ref.handle) {
            std::fprintf(stderr, "expected distinct device and reference DLLs\n");
            return 1;
        }
        rerank::all_cases([&](const rerank::Case& c) { check_rerank(lib, c); });
        std::puts("Rerank ids, scores and guards match");
        check_unit_weights(lib, "q4_0", 18, false);
        check_unit_weights(lib, "q5_0", 22, false);
        check_unit_weights(lib, "q3_K", 110, false);
        check_unit_weights(lib, "iq4_xs", 136, true);
        check_regroup(lib, ref);
        std::puts("SSM regroup matches q4g_ref");
        check_experts(lib, ref, {"q2_0", "q4g_moe64_gemv", 64, 18});
        check_experts(lib, ref, {"iq2_s", "q4g_moe_gemv", 256, 82});
        check_experts(lib, ref, {"iq2_xs", "q4g_moe_gemv", 256, 74});
        check_experts(lib, ref, {"iq1_m", "q4g_moe_gemv", 256, 56});
        check_experts(lib, ref, {"q3_K", "q4g_moe_gemv", 256, 110});
        check_experts(lib, ref, {"iq3_s", "q4g_moe_gemv", 256, 110});
        check_experts(lib, ref, {"iq4_nl", "q4g_moe_nl_tiled", 32, 18});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4g_device_test: %s\n", e.what());
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    // hipcheck and comparison failures use std::exit, so emit their verdict too.
    static int status = 1;
    std::atexit([] {
        std::printf("RESULT q4g_device %s\n", status == 0 ? "pass" : status == 77 ? "skip" : "fail");
    });
    status = check_device(argc, argv);
    return status;
}
