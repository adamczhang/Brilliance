/* ERNIE-5.5's shared activation quantiser (libr4d/r4d_quant_act_fp8.hip) through
 * the SIMT emulator. RadianceErnie55 PR #16 reads a lane's four bf16 columns with one 8-byte load
 * when the row starts on an 8-byte boundary and all four columns are inside K, and keeps the
 * element loads otherwise. Both must give the same bits, so each case quantises the same values
 * three times: from rows that all start aligned (the 8-byte loads, element loads only in a ragged
 * last group), from rows that all start 2 bytes off (element loads only: the form before PR #16),
 * and from a pitch that alternates the two. Codes and scales must match byte for byte, for every
 * form the body serves: E4M3 plain, with power-of-two scales and rotated, int8 per 128 and rotated,
 * and int8 per 256 (IQ8R). The plain forms' scales are also held to amax / 448 and amax / 127 from
 * the bf16 values, so a quantiser that wrote nothing cannot pass. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "emu_test_util.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" int r4d_rad_dfly_i4fp8(const RadArgs*, RadStream);

namespace {

using emu_test::launch;
using emu_test::mat;
using emu_test::Params;

int failures = 0, cases = 0;

struct Form {
    const char* name;
    int (*fn)(const RadArgs*, RadStream);
    int group;      /* 128, or 256 for the int8 IQ8R grid */
    bool ue8m0;
    bool rot;
    float top;      /* 448 (E4M3) or 127 (int8); 0 skips the scale formula check */
};

struct Out {
    std::vector<uint8_t> q;
    std::vector<float> s;
    int rc = 0;
};

/* One launch on rows of `src` (M x K values) copied to a pitch of `ld` elements starting `shift`
 * elements after an 8-byte boundary. */
Out run(const Form& f, const std::vector<uint16_t>& src, int M, int K, int ld, int shift) {
    std::vector<uint16_t> raw((size_t)M * ld + 8, 0x7fc0);
    uint16_t* x = raw.data();
    while ((uintptr_t)x & 7u) ++x;
    x += shift;
    for (int r = 0; r < M; ++r) std::memcpy(x + (size_t)r * ld, &src[(size_t)r * K], (size_t)K * 2);
    const int nkb = (K + f.group - 1) / f.group;
    Out o;
    o.q.assign((size_t)M * K, 0xa5);
    o.s.assign((size_t)M * nkb, -7.25f);
    Params p;
    if (f.fn == r4d_rad_quant_act_fp8_token) p.i("n", K);
    if (f.group != 128 || f.fn == r4d_rad_quant_act_fp8_token) p.i("group", f.group);
    if (f.ue8m0) p.i("ue8m0", 1);
    o.rc = launch(f.fn,
                  { mat(x, RAD_BF16, M, K, ld), mat(o.q.data(), f.top == 127.0f ? RAD_I8 : RAD_F8E4M3, M, K, K),
                    mat(o.s.data(), RAD_F32, M, nkb, nkb) },
                  p.p);
    return o;
}

void check(const Form& f, int M, int K, uint64_t seed) {
    ++cases;
    emu_test::Rng rng(seed);
    std::vector<uint16_t> src((size_t)M * K);
    for (auto& v : src) v = rad_f32_to_bf16(3.0f * rng.normal());
    /* A zero group (scale 1) and a large value, so both ends of the scale are exercised. */
    if (K >= 2 * f.group)
        for (int c = 0; c < f.group; ++c) src[(size_t)c] = 0;
    src[(size_t)(M - 1) * K + K / 2] = rad_f32_to_bf16(-1000.0f);

    const Out a = run(f, src, M, K, K, 0);         /* every row aligned */
    const Out b = run(f, src, M, K, K, 1);         /* every row 2 bytes off */
    const Out c = run(f, src, M, K, K + 2, 0);     /* rows alternate: K % 4 == 0, so 4 bytes off */
    if (a.rc != RAD_OK || b.rc != RAD_OK || c.rc != RAD_OK) {
        std::printf("FAIL %-18s M=%d K=%d launch (rc %d %d %d)\n", f.name, M, K, a.rc, b.rc, c.rc);
        ++failures;
        return;
    }
    int bad = 0;
    for (const Out* o : { &b, &c }) {
        bad += o->q != a.q;
        bad += std::memcmp(o->s.data(), a.s.data(), a.s.size() * 4) != 0;
    }
    int formula = 0;
    if (f.top > 0.0f && !f.rot && !f.ue8m0) {
        const int nkb = (K + f.group - 1) / f.group;
        for (int r = 0; r < M; ++r)
            for (int g = 0; g < nkb; ++g) {
                float m = 0.0f;
                for (int col = g * f.group; col < K && col < (g + 1) * f.group; ++col)
                    m = std::fmax(m, std::fabs(rad_bf16_to_f32(src[(size_t)r * K + col])));
                const float want = m > 0.0f ? m * (1.0f / f.top) : 1.0f;
                formula += a.s[(size_t)r * nkb + g] != want;
            }
    }
    if (bad || formula) {
        std::printf("FAIL %-18s M=%d K=%d: %d output(s) differ between the aligned and offset rows, "
                    "%d scale(s) off the formula\n", f.name, M, K, bad, formula);
        ++failures;
    }
}

/* Hy4.1 W4A8: each sorted expert row stands alone, even with a maximum in the last
 * 128 columns. Check every code against a scalar conversion, including a zero row. */
void check_token(int K) {
    ++cases;
    constexpr int M = 3;
    const Form token{ "quant_act_fp8_token", r4d_rad_quant_act_fp8_token, 128, false, false, 448.0f };
    std::vector<uint16_t> src(M * K, 0);
    for (int i = 0; i < 2 * K; ++i) src[i] = rad_f32_to_bf16((float)(i % 101 - 50) / 8.0f);
    src[K - 1] = rad_f32_to_bf16(-896.0f);
    src[K + 128] = rad_f32_to_bf16(224.0f);
    const Out out = run(token, src, M, K, K + 2, 1);
    const float scales[M] = { 2.0f, 0.5f, 1.0f };
    const Out aligned = run(token, src, M, K, K, 0);
    const Out mixed = run(token, src, M, K, K + 2, 0);
    int bad = out.rc != RAD_OK || aligned.rc != RAD_OK || mixed.rc != RAD_OK ||
              aligned.q != out.q || mixed.q != out.q || aligned.s != out.s || mixed.s != out.s;
    for (int i = 0; i < M * K; ++i) {
        const float scale = scales[i / K];
        bad += out.q[i] != rad_f32_to_fp8e4m3(rad_bf16_to_f32(src[i]) / scale);
        if (i % 128 == 0) bad += out.s[i / 128] != scale;
    }
    if (bad) {
        std::printf("FAIL quant_act_fp8_token: rc %d, %d mismatches\n", out.rc, bad);
        ++failures;
    }
}

/* DFly2.1 uses this quantiser before a signed INT4 correction. Compare all
 * sixteen nibbles, both positions in each byte and distinct group scales
 * against an unpacked dot product. Integer inputs keep the sum exact. */
void check_dfly_correction() {
    constexpr int M = 2, N = 16, K = 256, G = K / 128;
    std::vector<uint8_t> x(M * K), w(N * K / 2);
    std::vector<float> xs{1, 2, 4, 1};
    std::vector<uint16_t> ws(N * G), y(M * N, 0x7fc0);
    auto activation = [](int i) { return (i * 7 % 13) - 6; };
    auto weight = [](int i) { return ((i * 5 + i / 13) % 16) - 8; };
    for (int i = 0; i < M * K; ++i) x[i] = rad_f32_to_fp8e4m3((float)activation(i));
    for (int i = 0; i < N * K; ++i) w[i / 2] |= (weight(i) & 15) << (4 * (i % 2));
    for (int i = 0; i < N * G; ++i) ws[i] = rad_f32_to_bf16((float)(1 + i % 3));
    Params p;
    p.i("M", M); p.i("K", K); p.i("N", N); p.i("group", 128);
    const int rc = launch(r4d_rad_dfly_i4fp8,
                         {mat(x.data(), RAD_F8E4M3, M, K, K), mat(xs.data(), RAD_F32, M, G, G),
                          mat(w.data(), RAD_I4, N, K, K), mat(ws.data(), RAD_BF16, N, G, G),
                          mat(y.data(), RAD_BF16, M, N, N)}, p.p);
    int bad = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0;
            for (int k = 0; k < K; ++k)
                sum += activation(m * K + k) * weight(n * K + k) * xs[m * G + k / 128] *
                       rad_bf16_to_f32(ws[n * G + k / 128]);
            bad += y[m * N + n] != rad_f32_to_bf16(sum);
        }
    }
    ++cases;
    if (rc != RAD_OK || bad) {
        std::printf("FAIL dfly_i4fp8: rc %d, %d mismatches\n", rc, bad);
        ++failures;
    }
}

}  // namespace

int main() {
    check_dfly_correction();
    for (int k : {1536, 3072, 3200}) check_token(k);
    const Form forms[] = {
        { "quant_act_fp8", r4d_rad_quant_act_fp8, 128, false, false, 448.0f },
        { "quant_act_fp8 ue8m0", r4d_rad_quant_act_fp8, 128, true, false, 448.0f },
        { "had_quant_act_fp8", r4d_rad_had_quant_act_fp8, 128, false, true, 448.0f },
        { "quant_act_i8g", r4d_rad_quant_act_i8g, 128, false, false, 127.0f },
        { "had_quant_act_i8g", r4d_rad_had_quant_act_i8g, 128, false, true, 127.0f },
        { "quant_act_i8g 256", r4d_rad_quant_act_i8g, 256, false, false, 127.0f },
    };
    uint64_t seed = 1;
    for (const Form& f : forms) {
        /* K 132 and 388 leave a ragged last group: its first lane takes the 8-byte load, the rest
         * the element loads that write zeros. The rotated and 256 grids need whole groups; 1280
         * runs a block's eight waves round more than once. */
        for (int K : { 128, 132, 256, 388, 1280 }) {
            if ((f.rot || f.group == 256) && K % f.group) continue;
            for (int M : { 1, 3 }) check(f, M, K, seed++);
        }
    }
    std::printf("%d case(s), %d failure(s)\n", cases, failures);
    return failures ? 1 : 0;
}
