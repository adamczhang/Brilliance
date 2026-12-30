// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// test_twopass.hip -- the two-pass prefill's device test (ktqi_a8.h): both rows through the plugin ABI (layout /
// relayout hooks, scratch hook, launch), the planes they leave in the op's scratch read back and compared with the C
// reference (tests/ktqi_twopass_ref.c) byte for byte, then the GEMMs against references. Usage:
//   test_twopass KTQI.so [--quick] [--mad] [--nofuse]
// Sections (each prints its line; the last line is PASS or FAIL with the count, FAIL also when nothing was checked):
//   A  A8 planes, every rate m = 2..128 (even), mad, [256, 256], M 512: the int8 weight plane (wdec8), the int8
//      activations and their f32 scales (actq) byte for byte; y byte for byte against the device arithmetic's emulation
//      (ktqi_ref_a8_gemm_dev), against the quantised operands' exact GEMM (rel rms) and x . W^T (loose)
//   B  T2's planes (the f16 path), rates x mad, M 512: the rotated rows (the region) against rotate128's
//      transcription and the f16 weight plane against the reference, byte for byte
//   C  the selftest matrix on the A8 row: real rows 1 / 15 / 511 / 512 / 513 / 952 / 1500 / 2048
//      in a band declared at 2048, y bf16 / f16 / f32, a f16 / bf16 with a padded pitch, the GDN ssm_out input
//      [T, 48, 128], the stacked seam, groups a8t / a8g256 / a8g512 / a8g1024, K2..K8 and fractional / sub-1 rates,
//      several chunks (pin A8_CHUNK_MB), two scratch sizes byte-identical, a replay byte-identical, finite outputs;
//      below the A8 threshold (KTQI_A8_MIN_ROWS) the A8 row's output byte-identical to the f16 row's
//   D  refusals through the ABI: A8 on a codebook other than mad, a group that does not divide K, rows past the scratch, act spellings
//   M  mad: A and B run mad too; the byte-sum GEMV (a8g128, 1 .. 8 rows, ktqi_mad.hip.h): M1 every rate,
//      [512, 1024] / stacked [512, 512]: its rows in the scratch (xb, sa, bias) byte for byte against the reference's
//      int8 activations, y (f32) against the exact GEMM of the quantised operands (|d| <= 2e-6 max |y|: the f32 fold
//      only); M2 the trunk shapes x rates x T 1..8 against the device's A8 path on the same rows (pin A8_MIN_ROWS 1;
//      the same integers, another f32 order); M3 a row of an 8-row launch = the 1-row launch of that row bit for bit,
//      a KS launch byte-identical over 20 repeats, and the f16 path on the same weight (pin MAD_GEMV_OFF) within the
//      int8 activations' error
// The plugin's build id is printed first: a result belongs to that build.
#include <hip/hip_runtime.h>
#include "ktqi.h"
#include "ktqi_a8.h"
#include "ktqi_fp8.h"
#include "ktqi_pin.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"
#include "ktqi_twopass_ref.h"
#include "ktqi_dev.h"   // ktqi_mad_row_bytes

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static int FAILS = 0, CHECKED = 0;
static bool QUICK = false;
static void fail(const std::string& what) { ++FAILS; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
static bool expect(bool ok, const std::string& what) { ++CHECKED; if (!ok) fail(what); return ok; }

static uint64_t RNG = 0x2545F4914F6CDD1Dull;
static uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static float rndn() { float s = 0; for (int i = 0; i < 4; ++i) s += (rnd() & 0xFFFF) / 65536.0f; return (s - 2.0f) * 1.7320508f; }
static uint16_t f2h(float f) { return ktq_half_from_double((double)f); }
static float h2f(uint16_t u) { return ktq_half_to_float(u); }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void dfree(void* p) { if (p) (void)hipFree(p); }
static void* upload(const void* h, size_t n) { void* d; HIPCHECK(hipMalloc(&d, n ? n : 256)); if (n) HIPCHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }
static std::string rate_s(int m) { char b[16]; return ktqi_rate_str(m, b); }
static const char* dtn(uint32_t dt) { return dt == RAD_F32 ? "f32" : dt == RAD_F16 ? "f16" : dt == RAD_BF16 ? "bf16" : "?"; }

// ============================================================================= the plugin
static void* PH = nullptr;
static const RadKernelInfo *RF = nullptr, *RA = nullptr;   // ktqi_gemm_nt, ktqi_gemm_nt_a8
static const RadPluginInfo* INFO = nullptr;
static void (*PIN)(int, int64_t) = nullptr;   // the plugin's ktqi_test_pin (ktqi_pin.h)
static void (*FREED)(const void*, int64_t) = nullptr;   // rad_plugin_freed: recycles per-output KS/A8 counter slots
static void (*ENV_RELOAD)(void) = nullptr;              // ktqi_ks_env_reload_for_test: reloads cached env knobs
static uint64_t (*WCACHE_HITS)(void) = nullptr;
static uint64_t (*WCACHE_MISSES)(void) = nullptr;
static void (*WCACHE_RESET)(void) = nullptr;
static int64_t PINS[KTQI_PIN_N] = {};        // what this test pinned, for the arena it expects
static void test_pin(int k, int64_t v) { PINS[k] = v; PIN(k, v); }

static void open_plugin(const char* path) {
    PH = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!PH) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); std::exit(2); }
    auto ver = (uint32_t (*)())dlsym(PH, "rad_plugin_abi_version");
    auto inf = (const RadPluginInfo* (*)())dlsym(PH, "rad_plugin_info");
    auto cnt = (int (*)())dlsym(PH, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(PH, "rad_kernel_at");
    if (!ver || !inf || !cnt || !at || ver() != RAD_ABI_VERSION) { std::fprintf(stderr, "%s: not an ABI %d plugin\n", path, RAD_ABI_VERSION); std::exit(2); }
    INFO = inf();
    for (int i = 0; i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "ktqi_gemm_nt")) RF = at(i);
        if (!std::strcmp(at(i)->name, "ktqi_gemm_nt_a8")) RA = at(i);
    }
    if (!RF || !RA) { std::fprintf(stderr, "%s: rows ktqi_gemm_nt and ktqi_gemm_nt_a8 wanted\n", path); std::exit(2); }
    PIN = (void (*)(int, int64_t))dlsym(PH, "ktqi_test_pin");
    if (!PIN) { std::fprintf(stderr, "%s: no ktqi_test_pin\n", path); std::exit(2); }
    FREED = (void (*)(const void*, int64_t))dlsym(PH, "rad_plugin_freed");
    ENV_RELOAD = (void (*)(void))dlsym(PH, "ktqi_ks_env_reload_for_test");
    WCACHE_HITS = (uint64_t (*)(void))dlsym(PH, "ktqi_wcache_hits_for_test");
    WCACHE_MISSES = (uint64_t (*)(void))dlsym(PH, "ktqi_wcache_misses_for_test");
    WCACHE_RESET = (void (*)(void))dlsym(PH, "ktqi_wcache_reset_for_test");
}

// ============================================================================= a weight, stored through the hooks
struct Weight {
    int m, cb, N, K;
    bool stacked;
    std::vector<uint32_t> rec;
    std::vector<uint16_t> suh, suh1, svh;
    std::vector<float> W;   // the oracle's decode [N][K] (made on demand)
    KtqiView view() const {
        KtqiView v{};
        v.rows = N; v.cols = K; v.m = m; v.cb = cb; v.record = rec.data(); v.suh = suh.data();
        v.suh1 = stacked ? suh1.data() : nullptr; v.svh = svh.data();
        return v;
    }
    const std::vector<float>& decoded() {
        if (W.empty()) {
            W.resize((size_t)N * K);
            KtqiView v = view();
            if (ktqi_decode_rows(&v, 0, N, W.data()) != 0) { std::fprintf(stderr, "oracle decode failed\n"); std::exit(2); }
        }
        return W;
    }
};

static Weight make_weight(int m, int cb, int N, int K, bool stacked) {
    Weight w{m, cb, N, K, stacked, {}, {}, {}, {}, {}};
    w.rec.resize((size_t)(N / 16) * ktqi_row_words(K, m));
    for (auto& x : w.rec) x = rnd() ^ (rnd() << 16);
    auto scales = [](std::vector<uint16_t>& v, int n) {
        v.resize(n);
        for (auto& x : v) x = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
    };
    scales(w.suh, K); scales(w.svh, N); scales(w.suh1, K);
    return w;
}

struct Params {
    char rate[16], codebook[16], act[16];
    std::vector<RadParam> p;
    Params(int64_t M, int N, int K, const char* rt, const char* cb, const char* ac) {
        std::snprintf(rate, sizeof rate, "%s", rt); std::snprintf(codebook, sizeof codebook, "%s", cb);
        std::snprintf(act, sizeof act, "%s", ac);
        p = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", rate), RAD_STR("codebook", codebook),
              RAD_STR("act", act) };
    }
};

static RadTensor tensor(void* d, uint32_t dt, int64_t r0, int64_t r1, int64_t pitch = -1) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1; t.stride[0] = pitch < 0 ? r1 : pitch; t.stride[1] = 1;
    return t;
}

struct Dev {
    void *rec = nullptr, *suh = nullptr, *suh1 = nullptr, *svh = nullptr;
    ~Dev() { dfree(rec); dfree(suh); dfree(suh1); dfree(svh); }
};

static int store_weight(const RadKernelInfo* row, const Weight& w, const Params& pa, Dev* d) {
    RadEncoding e;
    if (ktqi_encoding_make(w.m, w.cb, w.stacked, w.N, w.K, &e) != RAD_OK) return RAD_E_INVAL;
    struct { int opd, plane; const void* data; uint32_t dt; int64_t r, c; void** out; } ops[4] = {
        { KTQI_OPD_RECORD, KTQI_PLANE_RECORD, w.rec.data(), RAD_U32, w.N / 16, ktqi_row_words(w.K, w.m), &d->rec },
        { KTQI_OPD_SUH, KTQI_PLANE_SUH, w.suh.data(), RAD_F16, 1, w.K, &d->suh },
        { KTQI_OPD_SVH, KTQI_PLANE_SVH, w.svh.data(), RAD_F16, w.N, 1, &d->svh },
        { KTQI_OPD_SUH1, KTQI_PLANE_SUH1, w.suh1.data(), RAD_F16, 1, w.K, &d->suh1 },
    };
    for (int i = 0; i < (w.stacked ? 4 : 3); ++i) {
        RadTensor pl = tensor((void*)ops[i].data, ops[i].dt, ops[i].r, ops[i].c);
        RadLayout L;
        int sel = ops[i].plane;
        int rc = row->layout(pa.p.data(), (int)pa.p.size(), ops[i].opd, &e, &sel, &pl, 1, &L);
        if (rc != RAD_OK) return rc;
        std::vector<char> buf((size_t)L.bytes);
        rc = row->relayout(pa.p.data(), (int)pa.p.size(), ops[i].opd, &e, &sel, &pl, 1, buf.data(), L.bytes);
        if (rc != RAD_OK) return rc;
        *ops[i].out = upload(buf.data(), buf.size());
    }
    return RAD_OK;
}

// ============================================================================= x, a launch, its scratch
struct Run {
    int M; uint32_t xdt, ydt; int xpad; bool x3d;
};

struct Xin {
    std::vector<uint16_t> raw;   // [M][pitch] as the device reads it
    std::vector<float> f;        // [M][K] the values
    int64_t pitch;
    void* dev = nullptr;
    ~Xin() { dfree(dev); }
};

static void make_x(const Run& r, int K, Xin* x) {
    x->pitch = K + r.xpad;
    x->raw.assign((size_t)r.M * x->pitch, 0);
    x->f.resize((size_t)r.M * K);
    for (int i = 0; i < r.M; ++i) {
        const float rowscale = 0.25f + (float)(rnd() % 16) / 4.0f;   // rows of different size (per-token scales differ)
        for (int k = 0; k < K; ++k) {
            const float v = rndn() * rowscale * ((k % 97 == 3) ? 6.0f : 1.0f);   // a few larger channels
            const uint16_t u = r.xdt == RAD_F16 ? f2h(v) : f2bf(v);
            x->raw[(size_t)i * x->pitch + k] = u;
            x->f[(size_t)i * K + k] = r.xdt == RAD_F16 ? h2f(u) : bf2f(u);
        }
    }
    x->dev = upload(x->raw.data(), x->raw.size() * 2);
}

struct Out {
    int rc = 0;
    std::vector<char> y;
    std::vector<char> scratch;   // the op's scratch after the launch (when asked)
    int64_t scratch_bytes = 0;
};

// One launch through `row`, the band declared at Md rows. extra: bytes past the hook's answer.
static Out launch(const RadKernelInfo* row, const Params& pa, const Weight& w, const Dev& d, const Run& r, const Xin& x,
                  bool keep_scratch, int64_t extra = 0, int repeat = 1) {
    Out o;
    RadTensor t[6]{};
    t[0] = tensor(x.dev, r.xdt, r.M, w.K, x.pitch);
    if (r.x3d) { t[0].rank = 3; t[0].shape[1] = w.K / 128; t[0].shape[2] = 128; t[0].stride[0] = x.pitch; t[0].stride[1] = 128; t[0].stride[2] = 1; }
    t[1] = tensor(d.rec, KTQI_DT_TILES, w.N / 16, ktqi_row_words(w.K, w.m));
    t[2] = tensor(d.suh, RAD_F16, 1, w.K);
    t[3] = tensor(d.svh, RAD_F16, w.N, 1);
    t[4] = tensor(w.stacked ? d.suh1 : nullptr, RAD_F16, 1, w.K);
    const size_t yb = (size_t)r.M * w.N * rad_dtype_bytes(r.ydt, 1);
    void* dy; HIPCHECK(hipMalloc(&dy, yb)); HIPCHECK(hipMemset(dy, 0xCD, yb));
    t[5] = tensor(dy, r.ydt, r.M, w.N);
    RadArgs a{};
    a.t = t; a.n_t = 6; a.p = pa.p.data(); a.n_p = (int)pa.p.size(); a.world_size = 1;
    const int64_t sb = row->scratch ? row->scratch(&a) : 0;
    if (sb < 0) { o.rc = (int)sb; dfree(dy); return o; }
    o.scratch_bytes = sb + extra;
    void* sc = nullptr;
    if (o.scratch_bytes > 0) { HIPCHECK(hipMalloc(&sc, (size_t)o.scratch_bytes)); HIPCHECK(hipMemset(sc, 0x5A, (size_t)o.scratch_bytes)); }
    a.scratch = sc; a.scratch_bytes = o.scratch_bytes;
    for (int i = 0; i < repeat; ++i) o.rc = row->launch(&a, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    o.y.resize(yb);
    HIPCHECK(hipMemcpy(o.y.data(), dy, yb, hipMemcpyDeviceToHost));
    if (keep_scratch && o.scratch_bytes > 0) {
        o.scratch.resize((size_t)o.scratch_bytes);
        HIPCHECK(hipMemcpy(o.scratch.data(), sc, (size_t)o.scratch_bytes, hipMemcpyDeviceToHost));
    }
    if (FREED) FREED(dy, (int64_t)yb);
    dfree(dy); dfree(sc);
    return o;
}

static float out_val(const std::vector<char>& y, uint32_t dt, size_t i) {
    if (dt == RAD_F32) { float f; std::memcpy(&f, y.data() + 4 * i, 4); return f; }
    uint16_t u; std::memcpy(&u, y.data() + 2 * i, 2);
    return dt == RAD_F16 ? h2f(u) : bf2f(u);
}
static double ulp_of(uint32_t dt, double v) {
    v = std::fabs(v);
    if (dt == RAD_F32) return 0.0;
    const int e = v > 0 ? (int)std::floor(std::log2(v)) : -14;
    return std::ldexp(1.0, (e < -14 ? -14 : e) - (dt == RAD_F16 ? 10 : 7));
}

// y against a reference: rel rms err, worst element over (ulp(y) + tol_abs x rms), finiteness
struct Cmp { double rel = 0, worst = 0; bool finite = true; };
static Cmp compare(const std::vector<char>& y, uint32_t dt, const std::vector<double>& ref, double tol_abs) {
    Cmp c;
    double sr = 0, se = 0;
    for (double v : ref) sr += v * v;
    const double rms = std::sqrt(sr / ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const double v = out_val(y, dt, i), d = v - ref[i];
        if (!std::isfinite(v)) c.finite = false;
        se += d * d;
        const double q = std::fabs(d) / (ulp_of(dt, ref[i]) + tol_abs * rms);
        if (q > c.worst) c.worst = q;
    }
    c.rel = std::sqrt(se / ref.size()) / rms;
    return c;
}

static std::vector<double> exact_ref(Weight& w, const Xin& x, int M) {
    const std::vector<float>& W = w.decoded();
    std::vector<double> ref((size_t)M * w.N);
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < w.N; ++n) {
            double s = 0;
            const float* xr = &x.f[(size_t)i * w.K];
            const float* wr = &W[(size_t)n * w.K];
            for (int k = 0; k < w.K; ++k) s += (double)xr[k] * wr[k];
            ref[(size_t)i * w.N + n] = s;
        }
    return ref;
}

// The A8 threshold as nt.c reads it (the pin, else KTQI_A8_MIN_ROWS).
static int64_t a8_min_rows() { return PINS[KTQI_PIN_A8_MIN_ROWS] > 0 ? PINS[KTQI_PIN_A8_MIN_ROWS] : KTQI_A8_MIN_ROWS; }

// The A8 arena at real rows T as nt.c lays it out (with the pins as nt.c reads them).
static KtqiA8Plan a8_plan(int64_t T, const Weight& w, int64_t group) {
    const int64_t cm = PINS[KTQI_PIN_A8_CHUNK_MB];
    KtqiA8Plan p{};
    ktqi_a8_plan(T, w.N, w.K, w.stacked, group, cm > 0 ? cm << 20 : KTQI_A8_CHUNK_BYTES, a8_min_rows(), &p);
    return p;
}

// x rows as one [M][K] 16-bit block (the reference's input; the padded pitch dropped)
static std::vector<uint16_t> x_rows(const Xin& x, int M, int K) {
    std::vector<uint16_t> r((size_t)M * K);
    for (int i = 0; i < M; ++i) std::memcpy(&r[(size_t)i * K], &x.raw[(size_t)i * x.pitch], (size_t)K * 2);
    return r;
}

// ============================================================================= an A8 case end to end
struct A8Case {
    int m = 64, N = 256, K = 256, Md = 2048, cb = KTQI_CB_MAD;
    bool stacked = false;
    const char* act = "a8g128";
    int64_t group = 128;
    Run r{512, RAD_F16, RAD_F16, 0, false};
    bool planes = false;        // compare the scratch's planes byte for byte
    bool exact = true;          // also against x . W^T
    int64_t extra = 0;
};

struct A8Res { bool ok = false; std::vector<char> y; double rel_q = 0, rel_x = 0; };

static A8Res a8_case(const A8Case& c, const std::string& tag) {
    A8Res res;
    Weight w = make_weight(c.m, c.cb, c.N, c.K, c.stacked);
    Params pa(c.Md, c.N, c.K, rate_s(c.m).c_str(), ktqi_codebook_name(c.cb), c.act);
    Dev d;
    if (!expect(store_weight(RA, w, pa, &d) == RAD_OK, tag + ": the layout hooks refused")) return res;
    Xin x;
    make_x(c.r, c.K, &x);
    Out o = launch(RA, pa, w, d, c.r, x, c.planes, c.extra);
    if (!expect(o.rc == RAD_OK, tag + ": launch returned " + std::to_string(o.rc))) return res;
    res.y = o.y;
    const int M = c.r.M;
    const KtqiA8Plan p = a8_plan(M, w, c.group);
    const bool a8 = M >= a8_min_rows();
    bool ok = true;
    if (a8) {
        // the activation planes the device wrote, and the reference's
        const int mats = c.stacked ? 2 : 1;
        std::vector<uint16_t> xr = x_rows(x, M, c.K);
        std::vector<int8_t> aq((size_t)mats * M * c.K);
        std::vector<float> sa((size_t)mats * M * (c.K / 128));
        ktqi_ref_actq(xr.data(), c.K, c.r.xdt == RAD_BF16, w.suh.data(), w.suh1.data(), mats, M, c.K, c.group, aq.data(), sa.data());
        std::vector<int8_t> w8((size_t)c.N * c.K);
        KtqiView v = w.view();
        ktqi_ref_i8plane(&v, 0, c.N, w8.data());
        if (c.planes) {
            const char* s = o.scratch.data();
            ok &= expect(!std::memcmp(s + p.aq_off, aq.data(), aq.size()), tag + ": int8 activations differ from the reference");
            ok &= expect(!std::memcmp(s + p.sa_off, sa.data(), sa.size() * 4), tag + ": activation scales differ from the reference");
            if (p.chunk >= c.N)   // one chunk: the whole plane is in the scratch
                ok &= expect(!std::memcmp(s + p.w_off, w8.data(), w8.size()), tag + ": the int8 weight plane differs from the reference");
            else {                // the last chunk's
                const int64_t c0 = (c.N - 1) / p.chunk * p.chunk, nc = c.N - c0;
                std::vector<int8_t> last((size_t)(nc * c.K));
                ktqi_ref_i8plane(&v, c0, nc, last.data());
                ok &= expect(!std::memcmp(s + p.w_off, last.data(), last.size()), tag + ": the last chunk's int8 plane differs");
            }
        }
        // y byte for byte against the device's arithmetic emulated (the fold, the bias flushes, the epilogue's order)
        {
            const int ydc = c.r.ydt == RAD_F32 ? 1 : c.r.ydt == RAD_F16 ? 2 : 0;
            const size_t eb = rad_dtype_bytes(c.r.ydt, 1);
            std::vector<char> yd(o.y.size());
            ktqi_ref_a8_gemm_dev_cb(aq.data(), sa.data(), w8.data(), w.svh.data(), mats, M, c.N, c.K, c.cb, ydc, yd.data(), c.N);
            size_t nd = 0;
            for (size_t i = 0; i < yd.size() / eb; ++i) nd += std::memcmp(&yd[i * eb], &o.y[i * eb], eb) != 0;
            ok &= expect(nd == 0, tag + ": y differs from the device arithmetic's emulation in " + std::to_string(nd) + " of " +
                                      std::to_string(yd.size() / eb) + " values");
        }
        // ... and against the exact (double) GEMM of the same operands: the fold's f32 rounding, rel rms only (the worst
        // element grows with the activation scale's width and K -- a8t at K 1024+ passes 6e-3 of rms by ~1.2x -- and
        // the byte check above already pins every value)
        std::vector<double> ref((size_t)M * c.N);
        ktqi_ref_a8_gemm_cb(aq.data(), sa.data(), w8.data(), w.svh.data(), mats, M, c.N, c.K, c.cb, ref.data());
        const Cmp q = compare(o.y, c.r.ydt, ref, 6e-3);
        const double lim = c.r.ydt == RAD_BF16 ? 4e-3 : 1.5e-3;
        res.rel_q = q.rel;
        char s[200];
        std::snprintf(s, sizeof s, "%s: vs the quantised operands rel rms %.3g (limit %.3g), worst %.3g x (ulp + 6e-3 rms)%s",
                      tag.c_str(), q.rel, lim, q.worst, q.finite ? "" : ", NOT FINITE");
        ok &= expect(q.finite && q.rel < lim, s);
        if (q.worst > 1.0) std::printf("  note: %s\n", s);
    }
    if (c.exact) {
        const std::vector<double> ref = exact_ref(w, x, M);
        const Cmp e = compare(o.y, c.r.ydt, ref, a8 ? 0.12 : 4e-3);
        const double lim = a8 ? 2.5e-2 : (c.r.ydt == RAD_BF16 ? 4e-3 : 1.5e-3);
        res.rel_x = e.rel;
        char s[200];
        std::snprintf(s, sizeof s, "%s: vs x . W^T rel rms %.3g (limit %.3g), worst %.3g x tolerance%s", tag.c_str(), e.rel, lim,
                      e.worst, e.finite ? "" : ", NOT FINITE");
        ok &= expect(e.finite && e.rel < lim && e.worst <= 1.0, s);
    }
    res.ok = ok;
    return res;
}

// ============================================================================= A: the A8 planes at every rate
static void test_a8_planes() {
  for (int cb : { (int)KTQI_CB_MAD }) {
    int n = 0, bad = 0;
    double wq = 0, wx = 0;
    for (int m = 2; m <= 128; m += QUICK ? 14 : 2) {
        A8Case c;
        c.m = m; c.cb = cb; c.r = Run{512, (uint32_t)((m / 2) % 2 ? RAD_BF16 : RAD_F16), RAD_F16, 0, false}; c.planes = true; c.Md = 512;
        const A8Res r = a8_case(c, std::string("A ") + ktqi_codebook_name(cb) + " m " + std::to_string(m) + " (K" + rate_s(m) + ")");
        ++n; bad += !r.ok;
        wq = std::max(wq, r.rel_q); wx = std::max(wx, r.rel_x);
    }
    std::printf("A A8 planes %s: %d rates, [256, 256], M 512: %d failed (int8 weight plane, int8 activations, scales byte for "
                "byte; y byte for byte vs the device emulation; worst rel rms %.3g vs quantised operands, %.3g vs x . W^T)\n",
                ktqi_codebook_name(cb), n, bad, wq, wx);
  }
}

// ============================================================================= B: T2's planes
static void test_t2_planes() {
    int n = 0, bad = 0;
    const int rates[] = { 2, 14, 32, 40, 64, 84, 112, 128 };
    for (int cb : { (int)KTQI_CB_MAD })
        for (int m : rates) {
            const int N = cb == (int)KTQI_CB_MAD ? 512 : 256, K = 256, M = 512;   // stacked (mad): the seam on T2's 256-column block
            Weight w = make_weight(m, cb, N, K, cb == (int)KTQI_CB_MAD);
            Params pa(M, N, K, rate_s(m).c_str(), ktqi_codebook_name(cb), "f16");
            Dev d;
            if (!expect(store_weight(RF, w, pa, &d) == RAD_OK, "B hooks")) continue;
            const Run r{M, (uint32_t)(cb ? RAD_BF16 : RAD_F16), RAD_BF16, 0, false};
            Xin x;
            make_x(r, K, &x);
            test_pin(KTQI_PIN_T2_OFF, 0);
            Out o = launch(RF, pa, w, d, r, x, true);
            const std::string tag = "B m " + std::to_string(m) + " cb " + std::to_string(cb);
            bool ok = expect(o.rc == RAD_OK, tag + ": launch");
            if (ok) {
                // the region [T][2K] f16: row i's half h (suh, suh.1) at [i][h K]
                std::vector<uint16_t> xr = x_rows(x, M, K), rot(128);
                int64_t off = 0;
                for (int i = 0; i < M && ok; ++i)
                    for (int h = 0; h < (w.stacked ? 2 : 1); ++h)
                        for (int b = 0; b < K / 128; ++b) {
                            ktqi_ref_rotate128(&xr[(size_t)i * K + b * 128], r.xdt == RAD_BF16, (h ? w.suh1 : w.suh).data() + b * 128, rot.data());
                            off += std::memcmp(o.scratch.data() + ((size_t)i * 2 * K + h * K + b * 128) * 2, rot.data(), 256) != 0;
                        }
                ok &= expect(off == 0, tag + ": the rotated rows differ from rotate128's transcription (" + std::to_string(off) + " blocks)");
                std::vector<uint16_t> f16((size_t)N * K);
                KtqiView v = w.view();
                ktqi_ref_f16plane(&v, 0, N, f16.data());
                const int64_t xr_bytes = ((int64_t)M * 2 * K * 2 + 255) / 256 * 256;
                ok &= expect(!std::memcmp(o.scratch.data() + xr_bytes, f16.data(), f16.size() * 2), tag + ": T2's f16 plane differs");
            }
            ++n; bad += !ok;
        }
    // B2: T2 BM=64 and BM=128 (BN=256) register-streamed wfetch + MALL-aware t2_group:
    // N=256 (TP1 attn_k/v), N=512 stacked (same/distinct suh1), N=6656 wide o_proj,
    // exact 2048-wave cliff (M=2048, N=2048), non-128 row tails (M=513, 600, 1000),
    // bit-exact 0.0 diff between BM=64 and BM=128, plus KTQI_T2_CHUNK_MB / KTQI_T2_GROUP / KTQI_T2_BM parity.
    {
        struct T2Case { const char* name; int M, N, K, m; bool stacked, same_suh; };
        const T2Case t2c[] = {
            { "N256_K6656",      512,  256, 6656, 48, false, false },
            { "M513_tail",       513,  256,  512, 48, false, false },
            { "M600_stk_tail",   600,  512,  512, 64, true,  false },
            { "M1000_stk_tail", 1000,  512, 2048, 40, true,  true  },
            { "N512_stk_diff",   512,  512, 6656, 64, true,  false },
            { "N512_stk_same",   512,  512, 6656, 64, true,  true  },
            { "N6656_K2048",    1024, 6656, 2048, 40, false, false },
            { "cliff_2048w",    2048, 2048,  512, 48, false, false },
        };
        for (const auto& tc : t2c) {
            Weight w = make_weight(tc.m, KTQI_CB_MAD, tc.N, tc.K, tc.stacked);
            if (tc.stacked && tc.same_suh) w.suh1 = w.suh;
            Params pa(tc.M, tc.N, tc.K, rate_s(tc.m).c_str(), "mad", "f16");
            Dev d;
            const std::string tag = std::string("B2 T2 ") + tc.name;
            if (!expect(store_weight(RF, w, pa, &d) == RAD_OK, tag + ": hooks")) { ++n; ++bad; continue; }
            const Run r{tc.M, RAD_BF16, RAD_BF16, 0, false};
            Xin x;
            make_x(r, tc.K, &x);
            test_pin(KTQI_PIN_T2_OFF, 0);
            test_pin(KTQI_PIN_T2_BM, 0);
            Out o_t2 = launch(RF, pa, w, d, r, x, false);
            test_pin(KTQI_PIN_T2_BM, 64);
            Out o_64 = launch(RF, pa, w, d, r, x, false);
            test_pin(KTQI_PIN_T2_BM, 128);
            Out o_128 = launch(RF, pa, w, d, r, x, false);
            test_pin(KTQI_PIN_T2_BM, 0);
            test_pin(KTQI_PIN_T2_OFF, 1);
            Out o_nt = launch(RF, pa, w, d, r, x, false);
            test_pin(KTQI_PIN_T2_OFF, 0);
            bool ok = expect(o_t2.rc == RAD_OK && o_64.rc == RAD_OK && o_128.rc == RAD_OK && o_nt.rc == RAD_OK,
                             tag + ": launch");
            if (ok) {
                double max_64_128 = 0.0;
                const size_t cnt = (size_t)tc.M * tc.N;
                for (size_t i = 0; i < cnt; ++i)
                    max_64_128 = std::max(max_64_128, std::fabs((double)out_val(o_128.y, RAD_BF16, i) -
                                                                (double)out_val(o_64.y, RAD_BF16, i)));
                ok &= expect(o_128.y == o_64.y && max_64_128 == 0.0 && o_t2.y == o_128.y,
                             tag + ": BM=128 vs BM=64 bit-exact parity");
                double mx = 0.0, mr = 0.0;
                for (size_t i = 0; i < cnt; ++i) {
                    const double a = out_val(o_128.y, RAD_BF16, i), b = out_val(o_nt.y, RAD_BF16, i);
                    if (!std::isfinite(a) || !std::isfinite(b)) { mx = 1e30; break; }
                    mx = std::max(mx, std::fabs(a - b));
                    mr = std::max(mr, std::fabs(b));
                }
                char sb[160];
                std::snprintf(sb, sizeof sb, "%s: T2 BM128 vs nt_pass max |d| %.3g / %.3g (rel %.3g)", tag.c_str(), mx, mr,
                              mr > 0.0 ? mx / mr : 0.0);
                ok &= expect(mr > 0.0 && mx <= mr / 128.0, sb);
            }
            if (ok && ENV_RELOAD && !std::strcmp(tc.name, "N6656_K2048")) {
                const char* prev = std::getenv("KTQI_T2_CHUNK_MB");
                std::string saved = prev ? prev : "";
                const bool had = prev != nullptr;
                setenv("KTQI_T2_CHUNK_MB", "16", 1);
                ENV_RELOAD();
                Out o16 = launch(RF, pa, w, d, r, x, false);
                setenv("KTQI_T2_CHUNK_MB", "48", 1);
                ENV_RELOAD();
                Out o48 = launch(RF, pa, w, d, r, x, false);
                if (had) setenv("KTQI_T2_CHUNK_MB", saved.c_str(), 1);
                else unsetenv("KTQI_T2_CHUNK_MB");
                ENV_RELOAD();
                ok &= expect(o16.rc == RAD_OK && o48.rc == RAD_OK && o16.y == o_t2.y && o48.y == o_t2.y,
                             tag + ": KTQI_T2_CHUNK_MB 16/48/192 byte-identical");
                const char* prev_g = std::getenv("KTQI_T2_GROUP");
                std::string saved_g = prev_g ? prev_g : "";
                const bool had_g = prev_g != nullptr;
                setenv("KTQI_T2_GROUP", "4", 1);
                ENV_RELOAD();
                Out og4 = launch(RF, pa, w, d, r, x, false);
                setenv("KTQI_T2_GROUP", "8", 1);
                ENV_RELOAD();
                Out og8 = launch(RF, pa, w, d, r, x, false);
                setenv("KTQI_T2_GROUP", "16", 1);
                ENV_RELOAD();
                Out og16 = launch(RF, pa, w, d, r, x, false);
                if (had_g) setenv("KTQI_T2_GROUP", saved_g.c_str(), 1);
                else unsetenv("KTQI_T2_GROUP");
                ENV_RELOAD();
                ok &= expect(og4.rc == RAD_OK && og8.rc == RAD_OK && og16.rc == RAD_OK &&
                             og4.y == o_t2.y && og8.y == o_t2.y && og16.y == o_t2.y,
                             tag + ": KTQI_T2_GROUP 4/8/16/auto byte-identical");
                const char* prev_b = std::getenv("KTQI_T2_BM");
                std::string saved_b = prev_b ? prev_b : "";
                const bool had_b = prev_b != nullptr;
                setenv("KTQI_T2_BM", "64", 1);
                ENV_RELOAD();
                Out ob64 = launch(RF, pa, w, d, r, x, false);
                setenv("KTQI_T2_BM", "128", 1);
                ENV_RELOAD();
                Out ob128 = launch(RF, pa, w, d, r, x, false);
                if (had_b) setenv("KTQI_T2_BM", saved_b.c_str(), 1);
                else unsetenv("KTQI_T2_BM");
                ENV_RELOAD();
                ok &= expect(ob64.rc == RAD_OK && ob128.rc == RAD_OK && ob64.y == o_t2.y && ob128.y == o_t2.y,
                             tag + ": KTQI_T2_BM 64/128/auto byte-identical");
            }
            ++n; bad += !ok;
        }
    }
    std::printf("B T2 planes & BM64/BM128/BN256: %d cases: %d failed\n", n, bad);
}

// ============================================================================= C: the selftest matrix
static void test_matrix() {
    int n = 0, bad = 0;
    auto go = [&](const A8Case& c, const std::string& tag) { const A8Res r = a8_case(c, tag); ++n; bad += !r.ok; return r; };
    // real rows against a band declared at 2048, three store dtypes, both a dtypes, padded pitch
    const int Ms[] = { 1, 15, 128, 129, 130, 253, 254, 255, 511, 512, 513, 952, 1500, 2048 };
    const uint32_t ydts[] = { RAD_BF16, RAD_F16, RAD_F32 };
    int i = 0;
    for (int M : Ms) {
        if (QUICK && M > 1024) continue;
        A8Case c;
        c.m = 40; c.N = 512; c.K = 512; c.Md = 2048; c.stacked = i % 2 == 1;
        c.r = Run{M, (uint32_t)(i % 2 ? RAD_BF16 : RAD_F16), ydts[i % 3], i % 4 == 2 ? 64 : 0, false};
        c.planes = true; c.exact = M <= 1500;
        go(c, "C M " + std::to_string(M) + " in a 2048 band, y " + dtn(c.r.ydt) + (c.stacked ? ", stacked" : "") + (c.r.xpad ? ", padded" : ""));
        ++i;
    }
    // below the A8 threshold: the A8 row's output = the f16 row's (the same kernel, the same stored weight)
    for (int M : { 1, 17, KTQI_A8_MIN_ROWS - 1 }) {
        Weight w = make_weight(48, KTQI_CB_MAD, 256, 512, false);
        Params pa(2048, 256, 512, "3", "mad", "a8g128"), pf(2048, 256, 512, "3", "mad", "f16");
        Dev da, df;
        store_weight(RA, w, pa, &da);
        store_weight(RF, w, pf, &df);
        const Run r{M, RAD_BF16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, 512, &x);
        test_pin(KTQI_PIN_T2_OFF, 1);   // the f16 row's form below the threshold is nt_pass either way; keep T2 out of the f16 row
        Out oa = launch(RA, pa, w, da, r, x, false), of = launch(RF, pf, w, df, r, x, false);
        test_pin(KTQI_PIN_T2_OFF, 0);
        ++n;
        bad += !expect(oa.rc == RAD_OK && of.rc == RAD_OK && oa.y == of.y, "C M " + std::to_string(M) + ": the A8 row below the A8 threshold is not the f16 row's output");
    }
    // the GDN ssm_out input, [T, 48, 128] read as [T, 6144]
    for (int M : { 600, 129, 33 }) {
        A8Case c;
        c.m = 64; c.N = 256; c.K = 6144; c.r = Run{M, RAD_BF16, RAD_BF16, 0, true}; c.planes = M >= KTQI_A8_MIN_ROWS;
        go(c, "C ssm_out 3-D input M " + std::to_string(M));
    }
    // groups
    struct { const char* act; int64_t g; int K; } groups[] = { { "a8t", 1024, 1024 }, { "a8g256", 256, 1024 }, { "a8g512", 512, 2048 },
                                                               { "a8g1024", 1024, 2048 }, { "a8t", 2560, 2560 } };
    for (auto& g : groups) {
        A8Case c;
        c.m = 56; c.N = 256; c.K = g.K; c.act = g.act; c.group = g.g; c.r = Run{640, RAD_F16, RAD_BF16, 0, false}; c.planes = true;
        go(c, std::string("C ") + g.act + " K " + std::to_string(g.K));
    }
    // rates K2..K8 and fractional / sub-1 at M 1024, stacked (the seam), y f32
    for (int m : { 2, 8, 14, 32, 36, 40, 44, 48, 64, 72, 80, 96, 104, 112, 120, 128 }) {
        if (QUICK && m % 16) continue;
        A8Case c;
        c.m = m; c.N = 512; c.K = 512; c.stacked = true; c.r = Run{1024, RAD_BF16, RAD_F32, 0, false}; c.exact = !QUICK;
        go(c, "C rate K" + rate_s(m) + " stacked M 1024");
    }
    // several chunks: 1 MB of plane a chunk at K 1024 = 1024 columns; N 2560 -> 3 chunks (the last 512)
    test_pin(KTQI_PIN_A8_CHUNK_MB, 1);
    {
        A8Case c;
        c.m = 48; c.N = 2560; c.K = 1024; c.stacked = true; c.r = Run{777, RAD_F16, RAD_BF16, 0, false}; c.planes = true; c.exact = !QUICK;
        go(c, "C three chunks (pin A8_CHUNK_MB 1), stacked");
    }
    test_pin(KTQI_PIN_A8_CHUNK_MB, 0);
    // two scratch sizes and a replay: byte-identical
    {
        A8Case c;
        c.m = 64; c.N = 768; c.K = 1024; c.r = Run{2048, RAD_BF16, RAD_BF16, 0, false}; c.exact = false;
        const uint64_t seed = RNG;
        const A8Res a = go(c, "C M 2048 (16 bands, the raster groups)");
        RNG = seed;
        c.extra = 64 << 20;
        const A8Res b = go(c, "C M 2048, scratch + 64 MB");
        ++n;
        bad += !expect(a.ok && b.ok && a.y == b.y, "C two scratch sizes: outputs differ");
        Weight w = make_weight(64, KTQI_CB_MAD, 768, 1024, false);
        Params pa(4096, 768, 1024, "4", "mad", "a8g128");
        Dev d;
        store_weight(RA, w, pa, &d);
        const Run r{4096, RAD_BF16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, 1024, &x);
        Out o1 = launch(RA, pa, w, d, r, x, false), o2 = launch(RA, pa, w, d, r, x, false, 0, 3);
        ++n;
        bad += !expect(o1.rc == RAD_OK && o2.rc == RAD_OK && o1.y == o2.y, "C M 4096: a replay (three launches) differs from one");
    }
    // Cliff-padded A8 GEMM / GEMMD (exact 2048-wave grids: 4x64x8 and 16x16x8, fused and unfused,
    // plus K=3 JOIN, K=4/5 K4, and K=7 JOIN3 wdec8 exactness):
    for (int fuse_off : { 0, 1 }) {
        test_pin(KTQI_PIN_A8_FUSE_OFF, fuse_off);
        const struct { int M, N, K, m; } cliffs[] = {
            {  512, 8192, 512,  48 },   // gm128=4,  gn=64 -> 2048 waves -> gn_pad=65 (K=3 JOIN)
            { 2048, 2048, 512,  64 },   // gm128=16, gn=16 -> 2048 waves -> gn_pad=17 (K=4 K4)
            {  512, 8192, 512,  80 },   // K=5 K4 cliff
            {  512, 8192, 512, 112 },   // K=7 JOIN3 cliff
        };
        for (const auto& cf : cliffs) {
            A8Case c;
            c.m = cf.m; c.N = cf.N; c.K = cf.K; c.Md = cf.M;
            c.r = Run{ cf.M, RAD_BF16, RAD_BF16, 0, false };
            c.planes = true;
            c.exact = false;
            go(c, std::string("C cliff M ") + std::to_string(cf.M) + " N " + std::to_string(cf.N) +
                  " K" + rate_s(cf.m) + (fuse_off ? " unfused" : " fused"));
        }
        test_pin(KTQI_PIN_A8_FUSE_OFF, 0);
    }
    // Upgraded ktqi_8a8 (sched_group_barrier, peeled tail, dynamic kGroupM=16 for K<=8192):
    // K=128 single-block peel edge case + Muse-Glimmer K=6656 at M=256/512 (fused & unfused).
    for (int fuse_off : { 0, 1 }) {
        test_pin(KTQI_PIN_A8_FUSE_OFF, fuse_off);
        const struct { int M, N, K, m; bool st; } gl[] = {
            { 256, 256,  128, 48, false },
            { 256, 512, 6656, 48, true  },
            { 512, 512, 6656, 64, true  },
        };
        for (const auto& g : gl) {
            A8Case c;
            c.m = g.m; c.N = g.N; c.K = g.K; c.Md = g.M; c.stacked = g.st;
            c.r = Run{ g.M, RAD_BF16, RAD_BF16, 0, false };
            c.planes = true;
            c.exact = false;
            go(c, std::string("C ktqi_8a8 K ") + std::to_string(g.K) + " M " + std::to_string(g.M) +
                  (fuse_off ? " unfused" : " fused"));
        }
        test_pin(KTQI_PIN_A8_FUSE_OFF, 0);
    }
    // the threshold knob: A8 from 16 rows (what the bench's M 16-511 sweep runs)
    test_pin(KTQI_PIN_A8_MIN_ROWS, 16);
    for (int M : { 16, 100, 256 }) {
        A8Case c;
        c.m = 64; c.N = 256; c.K = 512; c.Md = 256; c.r = Run{M, RAD_F16, RAD_BF16, 0, false}; c.planes = true;
        go(c, "C pin A8_MIN_ROWS 16, M " + std::to_string(M));
    }
    test_pin(KTQI_PIN_A8_MIN_ROWS, 0);
    std::printf("C selftest matrix: %d cases, %d failed\n", n, bad);
}

// ============================================================================= D: refusals through the ABI
static void test_refusals() {
    int n = 0, bad = 0;
    auto want = [&](int got, int w, const std::string& what) { ++n; bad += !expect(got == w, "D " + what + ": got " + std::to_string(got) + ", want " + std::to_string(w)); };
    KtqiGeom g;
    { Params p(1, 256, 256, "2.5", "mad", "a8g0128"); want(ktqi_geom_parse(p.p.data(), 6, &g), RAD_E_DTYPE, "act a8g0128"); }
    { Params p(1, 256, 256, "2.5", "mad", "A8T"); want(ktqi_geom_parse(p.p.data(), 6, &g), RAD_E_DTYPE, "act A8T"); }
    { Params p(1, 256, 256, "2.5", "mad", "a8g64"); want(ktqi_geom_parse(p.p.data(), 6, &g), RAD_E_DTYPE, "act a8g64"); }
    { Params p(2048, 256, 1536, "2.5", "mad", "a8g1024"); RadArgs a{}; a.p = p.p.data(); a.n_p = 6;
      want(RA->scratch(&a) < 0, 1, "scratch: a8g1024 with K 1536"); }
    { Params p(2048, 256, 256, "2.5", "other", "a8g128"); RadArgs a{}; a.p = p.p.data(); a.n_p = 6;
      want(RA->scratch(&a) < 0, 1, "scratch: A8 on a codebook other than mad"); }
    Weight w = make_weight(40, KTQI_CB_MAD, 256, 256, false);
    Params pf(2048, 256, 256, "2.5", "mad", "f16");
    Dev d;
    store_weight(RF, w, pf, &d);
    const Run r{600, RAD_F16, RAD_BF16, 0, false};
    Xin x;
    make_x(r, 256, &x);
    {   // the f16 row's launch (the scratch the rows past the band are checked against below)
        Out o = launch(RF, pf, w, d, r, x, false);   // a sane launch first
        want(o.rc, RAD_OK, "the f16 row on mad");
        RadTensor t[6]{};
        t[0] = tensor(x.dev, RAD_F16, 600, 256); t[1] = tensor(d.rec, KTQI_DT_TILES, 16, ktqi_row_words(256, 40));
        t[2] = tensor(d.suh, RAD_F16, 1, 256); t[3] = tensor(d.svh, RAD_F16, 256, 1); t[4] = tensor(nullptr, RAD_F16, 1, 256);
        void* dy; HIPCHECK(hipMalloc(&dy, 600 * 256 * 2)); t[5] = tensor(dy, RAD_BF16, 600, 256);
        void* sc; HIPCHECK(hipMalloc(&sc, 64 << 20));
        RadArgs a{}; a.t = t; a.n_t = 6; a.scratch = sc; a.scratch_bytes = 64 << 20; a.world_size = 1;
        // rows past the band the scratch was sized for (A8 on mad, declared 512, launched at 4096 rows)
        Weight w8 = make_weight(40, KTQI_CB_MAD, 256, 256, false);
        Params p8(512, 256, 256, "2.5", "mad", "a8g128");
        Dev d8;
        store_weight(RA, w8, p8, &d8);
        void* dx; HIPCHECK(hipMalloc(&dx, 4096 * 256 * 2)); HIPCHECK(hipMemset(dx, 0, 4096 * 256 * 2));
        void* dy2; HIPCHECK(hipMalloc(&dy2, 4096 * 256 * 2));
        t[0] = tensor(dx, RAD_F16, 4096, 256); t[1] = tensor(d8.rec, KTQI_DT_TILES, 16, ktqi_row_words(256, 40));
        t[2] = tensor(d8.suh, RAD_F16, 1, 256); t[3] = tensor(d8.svh, RAD_F16, 256, 1); t[5] = tensor(dy2, RAD_BF16, 4096, 256);
        a.p = p8.p.data();
        a.n_p = 6;
        const int64_t sb = RA->scratch(&a);
        a.scratch_bytes = sb;
        want(RA->launch(&a, nullptr), RAD_E_SCRATCH, "launch: 4096 rows in a band sized at 512");
        HIPCHECK(hipDeviceSynchronize());
        dfree(dy); dfree(sc); dfree(dx); dfree(dy2);
    }
    std::printf("D refusals: %d, %d wrong\n", n, bad);
}


// ============================================================================= M: mad's byte-sum GEMV
static float f32_at(const std::vector<char>& y, size_t i) { float f; std::memcpy(&f, y.data() + 4 * i, 4); return f; }

// The exact GEMM of the quantised operands for output rows [c0, c0 + 128) of a mad weight (the activation plane of the
// rows' half): double, as ktqi_ref_a8_gemm_cb over that block alone.
static std::vector<double> mad_ref_block(const Weight& w, const std::vector<int8_t>& aq, const std::vector<float>& sa, int T,
                                         int64_t c0) {
    KtqiView v = w.view();
    std::vector<int8_t> w8((size_t)128 * w.K);
    ktqi_ref_i8plane(&v, c0, 128, w8.data());
    const int mat = w.stacked && c0 >= w.N / 2 ? 1 : 0;
    std::vector<double> ref((size_t)T * 128);
    ktqi_ref_a8_gemm_cb(aq.data() + (size_t)mat * T * w.K, sa.data() + (size_t)mat * T * (w.K / 128), w8.data(),
                         w.svh.data() + c0, 1, T, 128, w.K, KTQI_CB_MAD, ref.data());
    return ref;
}

static void test_mad() {
    test_pin(KTQI_PIN_MAD_GEMV_T, 8);   // the GEMV at every row count it takes (by itself it stops at 1 / 2 rows)
    // M1: every rate, small shapes, against the reference: the rows the GEMV quantised and y
    {
        int n = 0, bad = 0;
        double worst = 0;
        for (int m = 2; m <= 128; m += QUICK ? 14 : 2) {
            const bool st = (m / 2) % 3 == 1;
            const int N = 512, K = st ? 512 : 1024, T = 1 + (m / 2) % 8, mats = st ? 2 : 1;
            const std::string tag = "M1 m " + std::to_string(m) + " (K" + rate_s(m) + ") T " + std::to_string(T) + (st ? " stacked" : "");
            Weight w = make_weight(m, KTQI_CB_MAD, N, K, st);
            Params pa(8, N, K, rate_s(m).c_str(), "mad", "a8g128");
            Dev d;
            if (!expect(store_weight(RA, w, pa, &d) == RAD_OK, tag + ": hooks")) { ++bad; continue; }
            const Run r{T, (uint32_t)((m / 2) % 2 ? RAD_BF16 : RAD_F16), RAD_F32, (m / 2) % 4 == 3 ? 128 : 0, false};
            Xin x;
            make_x(r, K, &x);
            Out o = launch(RA, pa, w, d, r, x, true);
            bool ok = expect(o.rc == RAD_OK, tag + ": launch " + std::to_string(o.rc));
            if (ok) {
                std::vector<uint16_t> xr = x_rows(x, T, K);
                std::vector<int8_t> aq((size_t)mats * T * K);
                std::vector<float> sa((size_t)mats * T * (K / 128));
                ktqi_ref_actq(xr.data(), K, r.xdt == RAD_BF16, w.suh.data(), w.suh1.data(), mats, T, K, 128, aq.data(), sa.data());
                // the GEMV's rows (its pre-pass, AQ form xb's layout): row t, matrix i at (t mats + i) ktqi_mad_row_bytes(K)
                const int64_t rb = ktqi_mad_row_bytes(K), nkb = K / 128;
                int64_t off = 0;
                for (int i = 0; i < mats; ++i)
                    for (int t = 0; t < T; ++t) {
                        const char* row = o.scratch.data() + (size_t)(t * mats + i) * rb;
                        const int8_t* q = &aq[((size_t)i * T + t) * K];
                        for (int k = 0; k < K; ++k) {
                            uint32_t v; std::memcpy(&v, row + 4 * k, 4);
                            off += v != (uint32_t)(uint8_t)q[k] * 0x01010101u;
                        }
                        off += std::memcmp(row + 4 * K, &sa[((size_t)i * T + t) * nkb], nkb * 4) != 0;
                        for (int kb = 0; kb < nkb; ++kb)
                            for (int hh = 0; hh < 2; ++hh) {
                                int sum = 0;
                                for (int k = kb * 128; k < kb * 128 + 128; ++k) sum += ((k % 16) / 4) % 2 == hh ? q[k] : 0;
                                int32_t b; std::memcpy(&b, row + 4 * K + 4 * nkb + 4 * (2 * kb + hh), 4);
                                off += b != 126 * sum;
                            }
                    }
                ok &= expect(off == 0, tag + ": the GEMV's rows differ from the reference (" + std::to_string(off) + ")");
                double md = 0, mr = 0;
                for (int64_t c0 = 0; c0 < N; c0 += 128) {
                    const std::vector<double> ref = mad_ref_block(w, aq, sa, T, c0);
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < 128; ++j) {
                            const double rv = ref[(size_t)t * 128 + j], yv = f32_at(o.y, (size_t)t * N + c0 + j);
                            md = std::max(md, std::fabs(yv - rv)); mr = std::max(mr, std::fabs(rv));
                        }
                }
                worst = std::max(worst, md / mr);
                char sb[160];
                std::snprintf(sb, sizeof sb, "%s: y vs the quantised operands' exact GEMM max |d| %.3g of max |y| %.3g (%.2g)", tag.c_str(), md, mr, md / mr);
                ok &= expect(md <= 1e-5 * mr, sb);
            }
            ++n; bad += !ok;
        }
        std::printf("M1 mad GEMV: %d rates ([512, 1024], stacked [512, 512] every third; T 1..8): %d failed (rows byte for byte; "
                    "worst max |d| / max |y| %.3g vs the exact GEMM of the quantised operands)\n", n, bad, worst);
    }
    // M2: the trunk shapes, against the reference on three 128-row blocks, and the A8 path's y on the same rows
    {
        static const struct { const char* name; int N, K; bool st; } SH[] = {
            { "gate_up", 34816, 5120, true }, { "down", 5120, 17408, false }, { "gdn_qkv", 10240, 5120, false },
            { "gdn_z", 6144, 5120, false }, { "attn_qg", 12288, 5120, false }, { "attn_k", 1024, 5120, false },
            { "attn_o", 5120, 6144, false }, { "head", 248320, 5120, false } };
        const std::vector<int> rates = QUICK ? std::vector<int>{ 40, 66 } : std::vector<int>{ 8, 16, 32, 40, 42, 48, 64, 66, 72, 104, 128 };
        int n = 0, bad = 0;
        double worst = 0, worst_a8 = 0;
        for (const auto& sh : SH)
            for (int m : rates) {
                if (!std::strcmp(sh.name, "head") && m != 40 && m != 66) continue;
                Weight w = make_weight(m, KTQI_CB_MAD, sh.N, sh.K, sh.st);
                for (int T = 1; T <= 8; T += (QUICK ? 7 : (m == 40 || m == 66 ? 1 : 3))) {
                    const std::string tag = std::string("M2 ") + sh.name + " K" + rate_s(m) + " T " + std::to_string(T);
                    const int mats = sh.st ? 2 : 1;
                    Params pa(8, sh.N, sh.K, rate_s(m).c_str(), "mad", "a8g128");
                    Dev d;
                    if (!expect(store_weight(RA, w, pa, &d) == RAD_OK, tag + ": hooks")) { ++bad; continue; }
                    const Run r{T, RAD_BF16, RAD_F32, 0, false};
                    Xin x;
                    make_x(r, sh.K, &x);
                    Out o = launch(RA, pa, w, d, r, x, false);
                    bool ok = expect(o.rc == RAD_OK, tag + ": launch " + std::to_string(o.rc));
                    if (ok) {
                        std::vector<uint16_t> xr = x_rows(x, T, sh.K);
                        std::vector<int8_t> aq((size_t)mats * T * sh.K);
                        std::vector<float> sa((size_t)mats * T * (sh.K / 128));
                        ktqi_ref_actq(xr.data(), sh.K, 1, w.suh.data(), w.suh1.data(), mats, T, sh.K, 128, aq.data(), sa.data());
                        double md = 0, mr = 0;
                        for (int64_t c0 : { (int64_t)0, (int64_t)(sh.N / 256) * 128, (int64_t)sh.N - 128 }) {
                            const std::vector<double> ref = mad_ref_block(w, aq, sa, T, c0);
                            for (int t = 0; t < T; ++t)
                                for (int j = 0; j < 128; ++j) {
                                    const double rv = ref[(size_t)t * 128 + j], yv = f32_at(o.y, (size_t)t * sh.N + c0 + j);
                                    md = std::max(md, std::fabs(yv - rv)); mr = std::max(mr, std::fabs(rv));
                                }
                        }
                        worst = std::max(worst, md / mr);
                        char sb[200];
                        std::snprintf(sb, sizeof sb, "%s: y vs the exact GEMM (3 blocks) max |d| %.3g of %.3g (%.2g)", tag.c_str(), md, mr, md / mr);
                        ok &= expect(md <= 1e-5 * mr, sb);
                        if (T == 1 || T == 8) {   // the A8 path (prefill) on the same rows: the same integers, its own fold
                            test_pin(KTQI_PIN_A8_MIN_ROWS, 1);
                            Params pa8(T, sh.N, sh.K, rate_s(m).c_str(), "mad", "a8g128");
                            Out o8 = launch(RA, pa8, w, d, r, x, false);
                            test_pin(KTQI_PIN_A8_MIN_ROWS, 0);
                            double da = 0, ya = 0;
                            for (size_t i = 0; i < (size_t)T * sh.N; ++i) {
                                da = std::max(da, (double)std::fabs(f32_at(o.y, i) - f32_at(o8.y, i)));
                                ya = std::max(ya, (double)std::fabs(f32_at(o8.y, i)));
                            }
                            worst_a8 = std::max(worst_a8, da / ya);
                            ok &= expect(o8.rc == RAD_OK && da <= 2e-3 * ya, tag + ": GEMV vs the A8 path rel " + std::to_string(da / ya));
                        }
                    }
                    ++n; bad += !ok;
                }
            }
        std::printf("M2 mad GEMV, trunk shapes + head x %zu rates x T: %d cases, %d failed (worst max |d| / max |y| %.3g vs the "
                    "exact GEMM on 3 blocks; %.3g vs the A8 path's y)\n", rates.size(), n, bad, worst, worst_a8);
    }
    // M3: rows independent, KS repeatable, the f16 path on the same weight
    {
        int n = 0, bad = 0;
        for (int si = 0; si < 3; ++si) {
            const int N = si == 0 ? 34816 : si == 1 ? 5120 : 1024, K = si == 1 ? 17408 : 5120;
            const bool st = si == 0;
            const int m = si == 2 ? 42 : 40;
            Weight w = make_weight(m, KTQI_CB_MAD, N, K, st);
            Params pa(8, N, K, rate_s(m).c_str(), "mad", "a8g128");
            Dev d;
            if (!expect(store_weight(RA, w, pa, &d) == RAD_OK, "M3 hooks")) continue;
            const Run r8{8, RAD_BF16, RAD_F32, 0, false};
            Xin x;
            make_x(r8, K, &x);
            Out o8 = launch(RA, pa, w, d, r8, x, false);
            Out o20 = launch(RA, pa, w, d, r8, x, false, 0, 20);
            bool ok = expect(o8.rc == RAD_OK && o20.rc == RAD_OK && o8.y == o20.y, "M3 N " + std::to_string(N) + ": 20 repeats byte-identical");
            int rd = 0;
            for (int t = 0; t < 8; ++t) {
                Xin x1;
                x1.pitch = x.pitch; x1.raw.assign(x.raw.begin() + (size_t)t * x.pitch, x.raw.begin() + (size_t)(t + 1) * x.pitch);
                x1.dev = upload(x1.raw.data(), x1.raw.size() * 2);
                const Run r1{1, RAD_BF16, RAD_F32, 0, false};
                Out o1 = launch(RA, pa, w, d, r1, x1, false);
                rd += o1.rc != RAD_OK || std::memcmp(o1.y.data(), o8.y.data() + (size_t)t * N * 4, (size_t)N * 4) != 0;
            }
            ok &= expect(rd == 0, "M3 N " + std::to_string(N) + ": each row of the 8-row launch = its 1-row launch (" + std::to_string(rd) + " differ)");
            test_pin(KTQI_PIN_MAD_GEMV_OFF, 1);
            Out of = launch(RA, pa, w, d, r8, x, false);
            test_pin(KTQI_PIN_MAD_GEMV_OFF, 0);
            double se = 0, sr = 0;
            for (size_t i = 0; i < (size_t)8 * N; ++i) { const double a = f32_at(o8.y, i), b = f32_at(of.y, i); se += (a - b) * (a - b); sr += b * b; }
            const double rel = std::sqrt(se / sr);
            ok &= expect(of.rc == RAD_OK && rel < 2.5e-2, "M3 N " + std::to_string(N) + ": vs the f16 path rel rms " + std::to_string(rel));
            std::printf("  M3 N %d K %d: GEMV vs the f16 path (f16 activations) rel rms %.3g\n", N, K, rel);
            ++n; bad += !ok;
        }
        std::printf("M3 mad GEMV: %d shapes, %d failed (rows independent bit for bit, KS repeatable, the f16 path within the int8 "
                    "activations' error)\n", n, bad);
    }
    test_pin(KTQI_PIN_MAD_GEMV_T, 0);
    {   // M4: the default rule without the producer's rows: the GEMV at 1 row (2 below K4) on a trunk shape at K <= 2,
        // else the f16 path, byte for byte the MAD_GEMV_OFF pin's
        int bad = 0;
        for (int m : { 32, 42, 66 })
            for (int T : { 1, 2, 3 }) {
                Weight w = make_weight(m, KTQI_CB_MAD, 1024, 5120, false);
                Params pa(8, 1024, 5120, rate_s(m).c_str(), "mad", "a8g128");
                Dev d;
                if (!expect(store_weight(RA, w, pa, &d) == RAD_OK, "M4 hooks")) continue;
                const Run r{T, RAD_BF16, RAD_F32, 0, false};
                Xin x;
                make_x(r, 5120, &x);
                Out o = launch(RA, pa, w, d, r, x, false);
                test_pin(KTQI_PIN_MAD_GEMV_OFF, 1);
                Out of = launch(RA, pa, w, d, r, x, false);
                test_pin(KTQI_PIN_MAD_GEMV_OFF, 0);
                const bool gemv = m <= 32 && (T == 1 || (T == 2 && m < 64));
                bad += !expect(o.rc == RAD_OK && of.rc == RAD_OK && (o.y == of.y) == !gemv,
                               "M4 K" + rate_s(m) + " T " + std::to_string(T) + (gemv ? ": the GEMV" : ": the f16 path"));
            }
        std::printf("M4 mad dispatch by rows: %d wrong\n", bad);
    }
    if (WCACHE_HITS && WCACHE_MISSES && WCACHE_RESET && FREED && ENV_RELOAD) {
        // M5: opt-in KTQI_WCACHE=1 top-of-scratch decoded plane cache across 2-slice interleaved gate_up + down
        unsetenv("KTQI_WCACHE");
        ENV_RELOAD();
        setenv("KTQI_WCACHE", "1", 1);
        ENV_RELOAD();
        int bad = 0;
        for (int mode = 0; mode < 4; ++mode) {
            const RadKernelInfo* row = mode == 0 ? RA : RF;
            const char* ac = mode == 0 ? "a8g128" : mode == 1 ? "f16" : mode == 2 ? "fp8g128" : "i8g128";
            const int cb_m5 = mode < 2 ? KTQI_CB_MAD : KTQI_CB_CUB;
            const char* cb_s = mode < 2 ? "mad" : "cub";
            const int m_gu = mode < 2 ? 58 : 88, m_dn = mode < 2 ? 64 : 112;
            const int M = 512, N_gu = 1024, K_gu = 512, N_dn = 512, K_dn = 512;
            Weight w_gu = make_weight(m_gu, cb_m5, N_gu, K_gu, true);
            Weight w_dn = make_weight(m_dn, cb_m5, N_dn, K_dn, false);
            Params p_gu_ref(1024, N_gu, K_gu, rate_s(m_gu).c_str(), cb_s, ac);
            Params p_dn_ref(1024, N_dn, K_dn, rate_s(m_dn).c_str(), cb_s, ac);
            Params p_gu_wc = p_gu_ref, p_dn_wc = p_dn_ref;
            p_gu_wc.p.push_back(RAD_INT("wcache", 1));
            p_dn_wc.p.push_back(RAD_INT("wcache", 1));
            Dev d_gu, d_dn;
            if (!expect(store_weight(row, w_gu, p_gu_ref, &d_gu) == RAD_OK &&
                        store_weight(row, w_dn, p_dn_ref, &d_dn) == RAD_OK, "M5 store_weight")) continue;
            const Run run{M, RAD_BF16, RAD_BF16, 0, false};
            Xin xa_gu, xb_gu, xa_dn, xb_dn;
            make_x(run, K_gu, &xa_gu); make_x(run, K_gu, &xb_gu);
            make_x(run, K_dn, &xa_dn); make_x(run, K_dn, &xb_dn);
            Out ref_a_gu = launch(row, p_gu_ref, w_gu, d_gu, run, xa_gu, false);
            Out ref_b_gu = launch(row, p_gu_ref, w_gu, d_gu, run, xb_gu, false);
            Out ref_a_dn = launch(row, p_dn_ref, w_dn, d_dn, run, xa_dn, false);
            Out ref_b_dn = launch(row, p_dn_ref, w_dn, d_dn, run, xb_dn, false);

            RadArgs sa_gu{}, sa_dn{};
            sa_gu.p = p_gu_wc.p.data(); sa_gu.n_p = (int)p_gu_wc.p.size();
            sa_dn.p = p_dn_wc.p.data(); sa_dn.n_p = (int)p_dn_wc.p.size();
            const int64_t sb = std::max(row->scratch(&sa_gu), row->scratch(&sa_dn));
            void* sc = nullptr;
            HIPCHECK(hipMalloc(&sc, (size_t)sb));
            WCACHE_RESET();

            auto run_shared = [&](const Params& pa, const Weight& w, const Dev& d, const Xin& x) -> std::vector<char> {
                RadTensor t[6]{};
                t[0] = tensor(x.dev, RAD_BF16, M, w.K, x.pitch);
                t[1] = tensor(d.rec, KTQI_DT_TILES, w.N / 16, ktqi_row_words(w.K, w.m));
                t[2] = tensor(d.suh, RAD_F16, 1, w.K);
                t[3] = tensor(d.svh, RAD_F16, w.N, 1);
                t[4] = tensor(w.stacked ? d.suh1 : nullptr, RAD_F16, 1, w.K);
                const size_t yb = (size_t)M * w.N * 2;
                void* dy = nullptr;
                HIPCHECK(hipMalloc(&dy, yb));
                t[5] = tensor(dy, RAD_BF16, M, w.N);
                RadArgs a{};
                a.t = t; a.n_t = 6; a.p = pa.p.data(); a.n_p = (int)pa.p.size(); a.world_size = 1;
                a.scratch = sc; a.scratch_bytes = sb;
                const int rc = row->launch(&a, nullptr);
                HIPCHECK(hipDeviceSynchronize());
                std::vector<char> out(yb);
                if (rc == RAD_OK) HIPCHECK(hipMemcpy(out.data(), dy, yb, hipMemcpyDeviceToHost));
                else out.clear();
                FREED(dy, (int64_t)yb);
                dfree(dy);
                return out;
            };

            const auto wc_a_gu = run_shared(p_gu_wc, w_gu, d_gu, xa_gu);
            const auto wc_a_dn = run_shared(p_dn_wc, w_dn, d_dn, xa_dn);
            const uint64_t m_after_a = WCACHE_MISSES(), h_after_a = WCACHE_HITS();
            const auto wc_b_gu = run_shared(p_gu_wc, w_gu, d_gu, xb_gu);
            const auto wc_b_dn = run_shared(p_dn_wc, w_dn, d_dn, xb_dn);
            const uint64_t m_after_b = WCACHE_MISSES(), h_after_b = WCACHE_HITS();
            FREED(d_gu.rec, (int64_t)(N_gu / 16) * ktqi_row_words(K_gu, m_gu) * 4);
            const auto wc_c_gu = run_shared(p_gu_wc, w_gu, d_gu, xa_gu);
            const uint64_t m_after_c = WCACHE_MISSES();

            const bool ok = expect(m_after_a == 2 && h_after_a == 0 && m_after_b == 2 && h_after_b == 2 && m_after_c == 3 &&
                                   wc_a_gu == ref_a_gu.y && wc_b_gu == ref_b_gu.y &&
                                   wc_a_dn == ref_a_dn.y && wc_b_dn == ref_b_dn.y && wc_c_gu == ref_a_gu.y,
                                   std::string("M5 wcache ") + ac + ": interleaved miss/hit/freed byte-exact");
            bad += !ok;
            FREED(sc, sb);
            dfree(sc);
            dfree(xa_gu.dev); dfree(xb_gu.dev); dfree(xa_dn.dev); dfree(xb_dn.dev);
            dfree(d_gu.rec); dfree(d_gu.suh); dfree(d_gu.suh1); dfree(d_gu.svh);
            dfree(d_dn.rec); dfree(d_dn.suh); dfree(d_dn.suh1); dfree(d_dn.svh);
        }
        std::printf("M5 wcache interleaved A8 + T2: %d failed\n", bad);

        // M5b (Issue #621): sub-allocated bump-ring Ctx::scratch_take overlap on cub K=8 (i8t, i8g128, fp8g128)
        // must produce byte-exact outputs under both default KTQI_WCACHE=0 and opt-in KTQI_WCACHE=1.
        int bad621 = 0;
        for (int opt = 0; opt < 2; ++opt) {
            if (opt == 0) unsetenv("KTQI_WCACHE");
            else          setenv("KTQI_WCACHE", "1", 1);
            ENV_RELOAD();
            for (const char* ac : { "i8t", "i8g128", "fp8g128" }) {
                const int M = 256, M_decl = 512, K = 512;
                // Choose N_qg, N_k, N_v so sb_kv > 16 MiB (KTQI_WCACHE_FLOOR) and 2 * sb_kv <= sb_big,
                // while piece 1 qg at off=0 physically overlaps piece 0 v's cached plane at off=sb_kv.
                const int N_qg = 6144, N_kv = 1024;
                Weight w_qg = make_weight(128, KTQI_CB_CUB, N_qg, K, false);
                Weight w_k  = make_weight(128, KTQI_CB_CUB, N_kv, K, false);
                Weight w_v  = make_weight(128, KTQI_CB_CUB, N_kv, K, false);
                Params p_qg_ref(M_decl, N_qg, K, "8", "cub", ac);
                Params p_kv_ref(M_decl, N_kv, K, "8", "cub", ac);
                Params p_qg_wc = p_qg_ref, p_kv_wc = p_kv_ref;
                p_qg_wc.p.push_back(RAD_INT("wcache", 1));
                p_kv_wc.p.push_back(RAD_INT("wcache", 1));
                Dev d_qg, d_k, d_v;
                if (!expect(store_weight(RF, w_qg, p_qg_ref, &d_qg) == RAD_OK &&
                            store_weight(RF, w_k,  p_kv_ref, &d_k)  == RAD_OK &&
                            store_weight(RF, w_v,  p_kv_ref, &d_v)  == RAD_OK, "M5b store_weight")) continue;
                const Run run{M, RAD_BF16, RAD_BF16, 0, false};
                Xin x0, x1;
                make_x(run, K, &x0); make_x(run, K, &x1);
                Out ref_v1 = launch(RF, p_kv_ref, w_v, d_v, run, x1, false);

                // Force arena s_max = 40 MiB and sub-slices sb_kv = 19 MiB, sb_qg = 39 MiB so
                // piece 0 k=[0..19M), v=[19M..38M) (cached plane at [37.48M..38.00M)), and piece 1
                // qg=[0..39M) (cached plane at [35.90M..39.00M)) directly overwrites v's cached plane.
                const int64_t sb_kv = 19LL << 20, sb_qg = 39LL << 20, s_max = 40LL << 20;
                void* sc = nullptr;
                HIPCHECK(hipMalloc(&sc, (size_t)s_max));
                WCACHE_RESET();
                int64_t cur = 0;
                auto run_sub = [&](const Params& pa, const Weight& w, const Dev& d, const Xin& x, int64_t sb_op) -> std::vector<char> {
                    int64_t off = cur;
                    if (off + sb_op > s_max) off = 0;
                    cur = off + sb_op;
                    RadTensor t[6]{};
                    t[0] = tensor(x.dev, RAD_BF16, M, w.K, x.pitch);
                    t[1] = tensor(d.rec, KTQI_DT_TILES, w.N / 16, ktqi_row_words(w.K, w.m));
                    t[2] = tensor(d.suh, RAD_F16, 1, w.K);
                    t[3] = tensor(d.svh, RAD_F16, w.N, 1);
                    t[4] = tensor(nullptr, RAD_F16, 1, w.K);
                    const size_t yb = (size_t)M * w.N * 2;
                    void* dy = nullptr;
                    HIPCHECK(hipMalloc(&dy, yb));
                    t[5] = tensor(dy, RAD_BF16, M, w.N);
                    RadArgs a{};
                    a.t = t; a.n_t = 6; a.p = pa.p.data(); a.n_p = (int)pa.p.size(); a.world_size = 2;
                    a.scratch = (char*)sc + off; a.scratch_bytes = sb_op;
                    const int rc = RF->launch(&a, nullptr);
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<char> out(yb);
                    if (rc == RAD_OK) HIPCHECK(hipMemcpy(out.data(), dy, yb, hipMemcpyDeviceToHost));
                    else out.clear();
                    FREED(dy, (int64_t)yb);
                    dfree(dy);
                    return out;
                };
                (void)run_sub(p_qg_wc, w_qg, d_qg, x0, sb_qg);
                (void)run_sub(p_kv_wc, w_k,  d_k,  x0, sb_kv);
                (void)run_sub(p_kv_wc, w_v,  d_v,  x0, sb_kv);
                (void)run_sub(p_qg_wc, w_qg, d_qg, x1, sb_qg);
                (void)run_sub(p_kv_wc, w_k,  d_k,  x1, sb_kv);
                const auto got_v1 = run_sub(p_kv_wc, w_v, d_v, x1, sb_kv);
                const bool ok = expect((opt == 0 ? WCACHE_HITS() == 0 : WCACHE_HITS() == 0) &&
                                       got_v1 == ref_v1.y,
                                       std::string("M5b Issue #621 sub-allocated cub K8 ") + ac +
                                       (opt ? " KTQI_WCACHE=1" : " default KTQI_WCACHE=0") + " byte-exact");
                bad621 += !ok;
                FREED(sc, s_max);
                dfree(sc);
                dfree(x0.dev); dfree(x1.dev);
                dfree(d_qg.rec); dfree(d_qg.suh); dfree(d_qg.svh);
                dfree(d_k.rec);  dfree(d_k.suh);  dfree(d_k.svh);
                dfree(d_v.rec);  dfree(d_v.suh);  dfree(d_v.svh);
            }
        }
        unsetenv("KTQI_WCACHE");
        ENV_RELOAD();
        std::printf("M5b Issue #621 sub-allocated cub K8 scratch overlap: %d failed\n", bad621);
    }
}

static double cosine_sim(const std::vector<char>& y, uint32_t dt, const std::vector<double>& ref) {
    double dot = 0.0, sy = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double v = out_val(y, dt, i);
        dot += v * ref[i];
        sy += v * v;
        sr += ref[i] * ref[i];
    }
    return (sy > 0.0 && sr > 0.0) ? dot / std::sqrt(sy * sr) : 0.0;
}

static KtqiFp8Plan fp8_plan_of(int64_t T, const Weight& w, int64_t group) {
    const int64_t cm = PINS[KTQI_PIN_A8_CHUNK_MB];
    KtqiFp8Plan p{};
    ktqi_fp8_plan(T, w.N, w.K, w.stacked, group, cm > 0 ? cm << 20 : KTQI_FP8_CHUNK_BYTES,
                  a8_min_rows(), &p);
    return p;
}

struct Fp8Case {
    int m = 48, N = 256, K = 256, Md = 2048;
    int cb = KTQI_CB_MAD;
    bool stacked = false;
    const char* act = "fp8g128";
    int64_t group = 128;
    Run r{512, RAD_BF16, RAD_BF16, 0, false};
    bool planes = false;
    bool exact = true;
};

static bool fp8_case(const Fp8Case& c, const std::string& tag, double* worst_rel_x = nullptr, double* worst_cos = nullptr) {
    Weight w = make_weight(c.m, c.cb, c.N, c.K, c.stacked);
    Params pa(c.Md, c.N, c.K, rate_s(c.m).c_str(), ktqi_codebook_name(c.cb), c.act);
    Dev d;
    if (!expect(store_weight(RF, w, pa, &d) == RAD_OK, tag + ": hooks")) return false;
    Xin x;
    make_x(c.r, c.K, &x);
    Out o = launch(RF, pa, w, d, c.r, x, c.planes);
    if (!expect(o.rc == RAD_OK, tag + ": launch returned " + std::to_string(o.rc))) return false;
    const int M = c.r.M;
    const bool is_a8_route = (std::strcmp(c.act, "i8g128") == 0) && (c.cb == KTQI_CB_MAD);
    const KtqiFp8Plan p = fp8_plan_of(M, w, c.group);
    const KtqiA8Plan pa8 = a8_plan(M, w, 128);
    bool ok = true;
    if (M >= a8_min_rows()) {
        const bool is_i8g = std::strncmp(c.act, "i8", 2) == 0;
        const int mats = c.stacked ? 2 : 1;
        std::vector<uint16_t> xr = x_rows(x, M, c.K);
        std::vector<uint8_t> aq((size_t)mats * M * c.K);
        std::vector<float> sa((size_t)mats * M * (c.K / 128));
        if (is_i8g) {
            ktqi_ref_actq(xr.data(), c.K, c.r.xdt == RAD_BF16, w.suh.data(), w.suh1.data(), mats, M, c.K, c.group,
                          (int8_t*)aq.data(), sa.data());
        } else {
            ktqi_ref_fp8_actq(xr.data(), c.K, c.r.xdt == RAD_BF16, w.suh.data(), w.suh1.data(), mats, M, c.K, c.group,
                              aq.data(), sa.data());
        }
        std::vector<uint8_t> wq((size_t)c.N * c.K);
        std::vector<float> ws((size_t)c.N * (c.K / 128));
        KtqiView v = w.view();
        if (is_a8_route) ktqi_ref_i8plane(&v, 0, c.N, (int8_t*)wq.data());
        else if (is_i8g) ktqi_ref_i8g_wdec(&v, 0, c.N, (int8_t*)wq.data(), ws.data());
        else ktqi_ref_fp8_wdec(&v, 0, c.N, wq.data(), ws.data());
        if (c.planes) {
            const char* s = o.scratch.data();
            const int64_t aq_off = is_a8_route ? pa8.aq_off : p.aq_off;
            const int64_t sa_off = is_a8_route ? pa8.sa_off : p.sa_off;
            const int64_t w_off  = is_a8_route ? pa8.w_off  : p.w_off;
            const int64_t chunk  = is_a8_route ? pa8.chunk  : p.chunk;
            ok &= expect(!std::memcmp(s + sa_off, sa.data(), sa.size() * 4), tag + ": twopass sa scales differ");
            size_t aq_diff = 0;
            for (size_t i = 0; i < aq.size(); ++i)
                if ((uint8_t)s[aq_off + i] != aq[i]) ++aq_diff;
            ok &= expect(aq_diff == 0, tag + ": twopass aq differs in " + std::to_string(aq_diff) + " bytes");
            if (chunk >= c.N) {
                if (!is_a8_route)
                    ok &= expect(!std::memcmp(s + p.ws_off, ws.data(), ws.size() * 4), tag + ": twopass ws scales differ");
                size_t wq_diff = 0;
                for (size_t i = 0; i < wq.size(); ++i)
                    if ((uint8_t)s[w_off + i] != wq[i]) ++wq_diff;
                ok &= expect(wq_diff == 0, tag + ": twopass wq differs in " + std::to_string(wq_diff) + " bytes");
            } else {
                const int64_t c0 = (c.N - 1) / chunk * chunk, nc = c.N - c0;
                std::vector<uint8_t> last_w((size_t)(nc * c.K));
                std::vector<float> last_ws((size_t)(nc * (c.K / 128)));
                if (is_a8_route) ktqi_ref_i8plane(&v, c0, nc, (int8_t*)last_w.data());
                else if (is_i8g) ktqi_ref_i8g_wdec(&v, c0, nc, (int8_t*)last_w.data(), last_ws.data());
                else ktqi_ref_fp8_wdec(&v, c0, nc, last_w.data(), last_ws.data());
                if (!is_a8_route)
                    ok &= expect(!std::memcmp(s + p.ws_off, last_ws.data(), last_ws.size() * 4), tag + ": last chunk ws differs");
                size_t wq_diff = 0;
                for (size_t i = 0; i < last_w.size(); ++i)
                    if ((uint8_t)s[w_off + i] != last_w[i]) ++wq_diff;
                ok &= expect(wq_diff == 0, tag + ": last chunk wq differs in " + std::to_string(wq_diff) + " bytes");
            }
        }
        std::vector<double> ref((size_t)M * c.N);
        if (is_a8_route) {
            ktqi_ref_a8_gemm_cb((const int8_t*)aq.data(), sa.data(), (const int8_t*)wq.data(),
                                w.svh.data(), mats, M, c.N, c.K, c.cb, ref.data());
        } else if (is_i8g) {
            ktqi_ref_i8g_gemm((const int8_t*)aq.data(), sa.data(), (const int8_t*)wq.data(), ws.data(),
                              w.svh.data(), mats, M, c.N, c.K, ref.data());
        } else {
            ktqi_ref_fp8_gemm(aq.data(), sa.data(), wq.data(), ws.data(), w.svh.data(), mats, M, c.N, c.K, ref.data());
        }
        const Cmp q = compare(o.y, c.r.ydt, ref, 6e-3);
        const double cos_q = cosine_sim(o.y, c.r.ydt, ref);
        const double lim = c.r.ydt == RAD_BF16 ? 4e-3 : 1.5e-3;
        char sb[220];
        std::snprintf(sb, sizeof sb, "%s: vs fp8 operands rel rms %.3g (lim %.3g), cos %.6f%s",
                      tag.c_str(), q.rel, lim, cos_q, q.finite ? "" : ", NOT FINITE");
        ok &= expect(q.finite && q.rel < lim && cos_q > 0.99998, sb);
    }
    if (c.exact) {
        const std::vector<double> ref = exact_ref(w, x, M);
        const Cmp e = compare(o.y, c.r.ydt, ref, 0.20);
        const double cos_x = cosine_sim(o.y, c.r.ydt, ref);
        if (worst_rel_x) *worst_rel_x = std::max(*worst_rel_x, e.rel);
        if (worst_cos) *worst_cos = std::min(*worst_cos, cos_x);
        char sb[220];
        std::snprintf(sb, sizeof sb, "%s: vs x . W^T rel rms %.4f, cos %.6f%s",
                      tag.c_str(), e.rel, cos_x, e.finite ? "" : ", NOT FINITE");
        ok &= expect(e.finite && e.rel < 0.05 && cos_x > 0.9985, sb);
    }
    return ok;
}

static void test_fp8() {
    int n = 0, bad = 0;
    double worst_rel_x = 0.0, worst_cos = 1.0;
    auto go = [&](const Fp8Case& c, const std::string& tag) {
        ++n;
        bad += !fp8_case(c, tag, &worst_rel_x, &worst_cos);
    };
    // Exact bit-for-bit fallback below 129 rows (M = 1, 17, 128) for fp8g128 and fp8t
    for (const char* act : { "fp8g128", "fp8t" }) {
        for (int M : { 1, 17, KTQI_FP8_MIN_ROWS - 1 }) {
            Weight w = make_weight(48, KTQI_CB_MAD, 256, 512, true);
            Params p8(2048, 256, 512, "3", "mad", act), pf(2048, 256, 512, "3", "mad", "f16");
            Dev d8, df;
            store_weight(RF, w, p8, &d8);
            store_weight(RF, w, pf, &df);
            const Run r{M, RAD_BF16, RAD_BF16, 0, false};
            Xin x;
            make_x(r, 512, &x);
            test_pin(KTQI_PIN_T2_OFF, 1);
            Out o8 = launch(RF, p8, w, d8, r, x, false), of = launch(RF, pf, w, df, r, x, false);
            test_pin(KTQI_PIN_T2_OFF, 0);
            ++n;
            bad += !expect(o8.rc == RAD_OK && of.rc == RAD_OK && o8.y == of.y,
                           std::string("F ") + act + " M " + std::to_string(M) + ": exact f16 fallback parity");
        }
    }
    // Prefill shapes & odd row tails: M = 129, 300, 1024, 2048, stacked suh1, f16/bf16/f32
    const int Ms[] = { 129, 300, 1024, 2048 };
    const uint32_t ydts[] = { RAD_BF16, RAD_F16, RAD_F32 };
    int idx = 0;
    for (int M : Ms) {
        if (QUICK && M > 1024) continue;
        Fp8Case c;
        c.m = idx % 2 ? 48 : 40; c.N = 512; c.K = 512; c.Md = 2048;
        c.stacked = idx % 2 == 1;
        c.r = Run{M, (uint32_t)(idx % 2 ? RAD_BF16 : RAD_F16), ydts[idx % 3], idx % 2 ? 64 : 0, false};
        c.planes = true;
        c.exact = M <= 1024;
        go(c, "F fp8g128 M " + std::to_string(M) + (c.stacked ? " stacked" : "") + " " + dtn(c.r.ydt));
        ++idx;
    }
    // fp8t and fp8g256 / fp8g512 groups
    for (auto g : std::initializer_list<std::pair<const char*, int64_t>>{
             { "fp8t", 1024 }, { "fp8g256", 256 }, { "fp8g512", 512 } }) {
        Fp8Case c;
        c.m = 64; c.N = 256; c.K = 1024; c.act = g.first; c.group = g.second;
        c.r = Run{512, RAD_BF16, RAD_BF16, 0, false}; c.planes = true; c.exact = true;
        go(c, std::string("F ") + g.first + " K 1024");
    }
    // Rates (int + frac + K7) + fused vs unfused parity
    for (int m : { 2, 32, 48, 64, 80, 112 }) {
        Fp8Case c;
        c.m = m; c.N = 512; c.K = 512; c.stacked = true;
        c.r = Run{256, RAD_BF16, RAD_BF16, 0, false}; c.planes = true; c.exact = false;
        go(c, "F rate K" + rate_s(m) + " fused");
        test_pin(KTQI_PIN_A8_FUSE_OFF, 1);
        go(c, "F rate K" + rate_s(m) + " unfused");
        test_pin(KTQI_PIN_A8_FUSE_OFF, 0);
    }
    // CUB + FP8 (K4.5 .. K8.0, exact f16 fallback below 129 rows + fused/unfused FP8 two-pass prefill)
    {
        Weight wc = make_weight(84, KTQI_CB_CUB, 256, 512, true);
        Params p8(2048, 256, 512, "5.25", "cub", "fp8g128"), pf(2048, 256, 512, "5.25", "cub", "f16");
        Dev d8, df;
        store_weight(RF, wc, p8, &d8);
        store_weight(RF, wc, pf, &df);
        for (int M : { 1, 17, KTQI_FP8_MIN_ROWS - 1 }) {
            const Run r{M, RAD_BF16, RAD_BF16, 0, false};
            Xin x;
            make_x(r, 512, &x);
            test_pin(KTQI_PIN_T2_OFF, 1);
            Out o8 = launch(RF, p8, wc, d8, r, x, false), of = launch(RF, pf, wc, df, r, x, false);
            test_pin(KTQI_PIN_T2_OFF, 0);
            ++n;
            bad += !expect(o8.rc == RAD_OK && of.rc == RAD_OK && o8.y == of.y,
                           "F cub fp8g128 M " + std::to_string(M) + ": exact f16 fallback parity");
        }
        for (int m : { 72, 80, 84, 96, 108, 128 }) {
            Fp8Case c;
            c.m = m; c.cb = KTQI_CB_CUB; c.N = 512; c.K = 512; c.stacked = true;
            c.r = Run{256, RAD_BF16, RAD_BF16, 0, false}; c.planes = true; c.exact = true;
            go(c, "F cub fp8g128 rate K" + rate_s(m) + " fused");
            test_pin(KTQI_PIN_A8_FUSE_OFF, 1);
            go(c, "F cub fp8g128 rate K" + rate_s(m) + " unfused");
            test_pin(KTQI_PIN_A8_FUSE_OFF, 0);

            Fp8Case ci = c;
            ci.act = "i8g128";
            go(ci, "F cub i8g128 rate K" + rate_s(m) + " fused");
            test_pin(KTQI_PIN_A8_FUSE_OFF, 1);
            go(ci, "F cub i8g128 rate K" + rate_s(m) + " unfused");
            test_pin(KTQI_PIN_A8_FUSE_OFF, 0);
        }
        // Issue #700: cub i8g128 stays lossless exact f16 through T <= 128 even when int8_verify=1
        // (avoids fixed-grid clip=3.50 truncation), and runs fused per-128-K scaled gemmd through M=2048/4096.
        for (int m : { 72, 80, 96, 128 }) {
            Weight wv = make_weight(m, KTQI_CB_CUB, 256, 512, true);
            const std::string rs = rate_s(m);
            Params pv(2048, 256, 512, rs.c_str(), "cub", "i8g128");
            pv.p.push_back(RAD_INT("int8_verify", 1));
            Params pf(2048, 256, 512, rs.c_str(), "cub", "f16");
            Dev dv, dfv;
            store_weight(RF, wv, pv, &dv);
            store_weight(RF, wv, pf, &dfv);
            for (int M : { 1, 17, 18, 48, 64, 128 }) {
                const Run r{M, RAD_BF16, RAD_BF16, 0, false};
                Xin x;
                make_x(r, 512, &x);
                test_pin(KTQI_PIN_T2_OFF, 1);
                Out ov = launch(RF, pv, wv, dv, r, x, false);
                Out of = launch(RF, pf, wv, dfv, r, x, false);
                test_pin(KTQI_PIN_T2_OFF, 0);
                ++n;
                bad += !expect(ov.rc == RAD_OK && of.rc == RAD_OK && ov.y == of.y,
                               "F cub i8g128 K" + rs + " M " + std::to_string(M) + ": exact f16 parity");
            }
        }
        // Issue #700: large-M (2048, 4096) NW=3 (m=96, 108) cub i8g128 fused gemmd vs unfused parity.
        for (int M : { 2048, 4096 }) {
            if (QUICK && M > 2048) continue;
            Fp8Case cl;
            cl.m = 108; cl.cb = KTQI_CB_CUB; cl.N = 512; cl.K = 512; cl.Md = M; cl.stacked = true;
            cl.act = "i8g128"; cl.group = 128;
            cl.r = Run{M, RAD_BF16, RAD_BF16, 0, false}; cl.planes = true; cl.exact = false;
            go(cl, "F cub i8g128 K6.75 M " + std::to_string(M) + " fused");
            test_pin(KTQI_PIN_A8_FUSE_OFF, 1);
            go(cl, "F cub i8g128 K6.75 M " + std::to_string(M) + " unfused");
            test_pin(KTQI_PIN_A8_FUSE_OFF, 0);
        }
        for (auto g : std::initializer_list<std::pair<const char*, int64_t>>{
                 { "i8t", 1024 }, { "i8g256", 256 }, { "i8g512", 512 } }) {
            Fp8Case ci;
            ci.m = 128; ci.cb = KTQI_CB_CUB; ci.N = 256; ci.K = 1024;
            ci.act = g.first; ci.group = g.second;
            ci.r = Run{300, RAD_BF16, RAD_F32, 0, false}; ci.planes = true; ci.exact = true;
            go(ci, std::string("F cub ") + g.first + " K 1024");
        }
        // Issue #554: producer-packed KTQI_OPD_AQ (ktqi_actq 3 planes -> cub i8g128 stacked mats=2 planes 1..2)
        // matches standalone i8g128 byte for byte, plus KTQI_I8_MIN_ROWS=65 at M=64/65/96 with chain=1 parity.
        {
            const RadKernelInfo* RQ = nullptr;
            auto cnt = (int (*)())dlsym(PH, "rad_kernel_count");
            auto at = (const RadKernelInfo* (*)(int))dlsym(PH, "rad_kernel_at");
            for (int i = 0; cnt && at && i < cnt(); ++i)
                if (!std::strcmp(at(i)->name, "ktqi_actq")) RQ = at(i);
            ++n;
            if (!expect(RQ != nullptr, "F found ktqi_actq")) {
                ++bad;
            } else {
                const int M = 300, N = 512, K = 512, m = 112;
                Weight w0 = make_weight(96, KTQI_CB_CUB, 256, K, false);
                Weight wgu = make_weight(m, KTQI_CB_CUB, N, K, true);
                Params p0(512, 256, K, rate_s(96).c_str(), "cub", "i8g128");
                Params pgu_ref(512, N, K, rate_s(m).c_str(), "cub", "i8g128");
                Dev d0, dgu;
                store_weight(RF, w0, p0, &d0);
                store_weight(RF, wgu, pgu_ref, &dgu);
                const Run run{M, RAD_BF16, RAD_BF16, 0, false};
                Xin x;
                make_x(run, K, &x);
                Out o_ref = launch(RF, pgu_ref, wgu, dgu, run, x, false);

                const int64_t rb = ktqi_aq_row_bytes(K, 3);
                void* d_aq = nullptr;
                HIPCHECK(hipMalloc(&d_aq, (size_t)M * rb));
                RadTensor taq[KTQI_AQ_N_OPD]{};
                taq[KTQI_AQ_X] = tensor(x.dev, RAD_BF16, M, K, x.pitch);
                taq[KTQI_AQ_S0] = tensor(d0.suh, RAD_F16, 1, K);
                taq[KTQI_AQ_S0 + 1] = tensor(dgu.suh, RAD_F16, 1, K);
                taq[KTQI_AQ_S0 + 2] = tensor(dgu.suh1, RAD_F16, 1, K);
                taq[KTQI_AQ_OUT] = tensor(d_aq, RAD_U8, M, rb, rb);
                RadParam paq[3] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("planes", 3) };
                RadArgs aaq{};
                aaq.t = taq; aaq.n_t = KTQI_AQ_N_OPD; aaq.p = paq; aaq.n_p = 3; aaq.world_size = 1;
                const int rc_aq = RQ->launch(&aaq, nullptr);

                Params pgu_aq = pgu_ref;
                pgu_aq.p.push_back(RAD_INT("aq_plane", 1));
                pgu_aq.p.push_back(RAD_INT("aq_planes", 3));
                RadTensor t7[7]{};
                t7[0] = tensor(x.dev, RAD_BF16, M, K, x.pitch);
                t7[1] = tensor(dgu.rec, KTQI_DT_TILES, N / 16, ktqi_row_words(K, m));
                t7[2] = tensor(dgu.suh, RAD_F16, 1, K);
                t7[3] = tensor(dgu.svh, RAD_F16, N, 1);
                t7[4] = tensor(dgu.suh1, RAD_F16, 1, K);
                void* dy = nullptr;
                HIPCHECK(hipMalloc(&dy, (size_t)M * N * 2));
                t7[5] = tensor(dy, RAD_BF16, M, N);
                t7[6] = tensor(d_aq, RAD_U8, M, rb, rb);
                RadArgs ag{};
                ag.t = t7; ag.n_t = 7; ag.p = pgu_aq.p.data(); ag.n_p = (int)pgu_aq.p.size(); ag.world_size = 1;
                const int64_t sb = RF->scratch(&ag);
                void* sc = nullptr;
                HIPCHECK(hipMalloc(&sc, (size_t)sb));
                ag.scratch = sc; ag.scratch_bytes = sb;
                const int rc_g = RF->launch(&ag, nullptr);
                HIPCHECK(hipDeviceSynchronize());
                std::vector<char> y_aq((size_t)M * N * 2);
                HIPCHECK(hipMemcpy(y_aq.data(), dy, y_aq.size(), hipMemcpyDeviceToHost));
                bad += !expect(rc_aq == RAD_OK && rc_g == RAD_OK && o_ref.rc == RAD_OK && y_aq == o_ref.y,
                               "F cub i8g128 producer-packed 3-plane KTQI_OPD_AQ byte-exact vs standalone");
                if (FREED) FREED(dy, (int64_t)M * N * 2);
                dfree(dy); dfree(sc); dfree(d_aq);
            }
            if (ENV_RELOAD) {
                setenv("KTQI_I8_MIN_ROWS", "65", 1);
                ENV_RELOAD();
                for (int M : { 65, 96 }) {
                    Weight w65 = make_weight(112, KTQI_CB_CUB, 512, 512, true);
                    Params p0(256, 512, 512, "7", "cub", "i8g128");
                    Params p1 = p0;
                    p1.p.push_back(RAD_INT("chain", 1));
                    Dev d65;
                    store_weight(RF, w65, p0, &d65);
                    const Run r65{M, RAD_BF16, RAD_BF16, 0, false};
                    Xin x65;
                    make_x(r65, 512, &x65);
                    Out o0 = launch(RF, p0, w65, d65, r65, x65, false);
                    Out o1 = launch(RF, p1, w65, d65, r65, x65, false);
                    const std::vector<double> ref = exact_ref(w65, x65, M);
                    const Cmp e = compare(o0.y, RAD_BF16, ref, 0.20);
                    ++n;
                    bad += !expect(o0.rc == RAD_OK && o1.rc == RAD_OK && o0.y == o1.y && e.finite && e.rel < 0.03,
                                   "F cub i8g128 KTQI_I8_MIN_ROWS=65 M " + std::to_string(M) + " chain=0/1 byte-exact");
                }
                unsetenv("KTQI_I8_MIN_ROWS");
                ENV_RELOAD();
            }
        }
    }
    // Multi-chunk with 1 MiB chunk pin
    test_pin(KTQI_PIN_A8_CHUNK_MB, 1);
    {
        Fp8Case c;
        c.m = 48; c.N = 2560; c.K = 1024; c.stacked = true;
        c.r = Run{300, RAD_F16, RAD_BF16, 0, false}; c.planes = true; c.exact = false;
        go(c, "F multi-chunk stacked");
    }
    test_pin(KTQI_PIN_A8_CHUNK_MB, 0);
    // Refusals
    {
        KtqiGeom g{};
        { Params p(1, 256, 256, "2.5", "mad", "fp8g0128"); ++n; bad += !expect(ktqi_geom_parse(p.p.data(), 6, &g) == RAD_E_DTYPE, "F refuse fp8g0128"); }
        { Params p(1, 256, 256, "2.5", "mad", "FP8T"); ++n; bad += !expect(ktqi_geom_parse(p.p.data(), 6, &g) == RAD_E_DTYPE, "F refuse FP8T"); }
        { Params p(1, 256, 256, "2.5", "mad", "fp8g100"); ++n; bad += !expect(ktqi_geom_parse(p.p.data(), 6, &g) == RAD_E_DTYPE, "F refuse fp8g100"); }
        { Params p(2048, 256, 1536, "2.5", "mad", "fp8g1024"); RadArgs a{}; a.p = p.p.data(); a.n_p = 6;
          ++n; bad += !expect(RF->scratch(&a) < 0, "F refuse fp8g1024 K=1536"); }
    }
    std::printf("F FP8 two-pass prefill: %d cases, %d failed (worst rel rms vs x.W^T %.4f, worst cos_sim %.6f)\n",
                n, bad, worst_rel_x, worst_cos);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_twopass KTQI.so [--quick] [--mad] [--nofuse]\n"); return 2; }
    bool mad_only = false, nofuse = false;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) QUICK = true;
        if (!std::strcmp(argv[i], "--mad")) mad_only = true;     // section M alone
        if (!std::strcmp(argv[i], "--nofuse")) nofuse = true;   // the A8 path's two passes, not the fused GEMM
    }
    open_plugin(argv[1]);
    if (nofuse) test_pin(KTQI_PIN_A8_FUSE_OFF, 1);
    hipDeviceProp_t prop;
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("ktqi %s -- %s (%s); device %s %s%s\n", INFO->version, INFO->description, INFO->build_target, prop.name,
                prop.gcnArchName, QUICK ? " [quick]" : "");
    if (!mad_only) {
        test_a8_planes();
        test_t2_planes();
        test_matrix();
        test_refusals();
        test_fp8();
    }
    test_mad();
    if (!CHECKED) { std::printf("TWOPASS GPU TEST FAIL (0 checks)\n"); return 1; }
    std::printf("TWOPASS GPU TEST %s (%d checks", FAILS ? "FAIL" : "PASS", CHECKED);
    if (FAILS) std::printf(", %d failed", FAILS);
    std::printf(")\n");
    return FAILS != 0;
}
