// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* heph_gpu_test.cpp -- the kernels of ktqi_heph on a card, through the plugin ABI.
 *
 *   heph_gpu_test LIB                                             the test: exit 0 = pass, 77 = no gfx12 card
 *   heph_gpu_test LIB --bench ROUTES M[,M..] ROUNDS ARM[,ARM..] [--native NEMO.so STOCK.so]   us a launch; ARM = r4 (12), several (15:12:9, over the eight tables in turn), several launches (15x231+12x205+9x76), UP/DOWN where they differ, native, stock or patch (--patch LIB: radiance's down kernel from another build); --width F: experts of F columns a rank, 2048 if not given
 *   heph_gpu_test LIB --same M[,M..] --native NEMO.so STOCK.so    outputs against the native kernels' on the decoded weights, bit for bit. Fails if they differ where all sums are exact
 *
 * Weights are random labels and exponents; what they decode to comes from the reference decoder (heph_record.h). The test asks three things of every rate and shape:
 *   weights   activations with a single one in each row, so that every output is one weight: exact, for every column of every row
 *   sums      random activations against the exact sum, computed in integers: down's bf16 outputs within half a step plus the worst case of f32 rounding (32 x 2^-24 of the sum of the absolute terms);
 *             up's E4M3 outputs within what that and one bf16 step of the clamp allow
 *   edges     dropped slots inside runs and past the last expert's, experts without rows, E8M0 bytes 0 and 255: NaN where the weight's own scale is NaN and nowhere else, zero rows written, nothing written before the first expert's row or past row T
 *   bands     the shapes of a served layer (512 experts, the whole, half or a quarter of the width) with M the bound of the core's row band and fewer rows in the step, from one row on
 *   served    a quarter of an expert as the server does it: the segment of 2,048 columns the file has, the op's layout hooks, then a launch with the exponents in their declared shape
 *   rounding  a fixed case in which E4M3 of the clamp's square differs from E4M3 of the square rounded to bf16 first: the native kernels do the second */
#include <hip/hip_runtime.h>

#include "heph_abi.h"
#include "heph_dev.h"
#include "rad_abi.h"
#include "rad_plugin.h"

#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "HIP %s %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

static uint64_t g_s = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17; return (uint32_t)(g_s >> 16); }
static float bf16f(uint16_t u) { const uint32_t v = (uint32_t)u << 16; float f; memcpy(&f, &v, 4); return f; }
static uint16_t to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + (u >> 16 & 1)) >> 16); }
static float e4m3f(uint8_t b) { const int e = b >> 3 & 15, m = b & 7; const float v = e ? ldexpf(1 + m / 8.f, e - 7) : ldexpf((float)m, -9); return b >> 7 ? -v : v; }
static uint8_t to_e4m3(float x) {      /* x >= 0; nearest, ties to even */
    static float t[128]; static bool init = false;
    if (!init) { for (int i = 0; i < 128; ++i) t[i] = e4m3f((uint8_t)i); init = true; }
    x = std::min(x, 448.f);
    int i = (int)(std::upper_bound(t, t + 127, x) - t) - 1;
    if (i < 126) { const float a = x - t[i], b = t[i + 1] - x; if (b < a || (b == a && (i & 1))) ++i; }
    return (uint8_t)i;
}
template <class F> static void parallel(int n, F&& f) { const int T = 8; std::vector<std::thread> t; for (int i = 0; i < T; ++i) t.emplace_back([&, i] { for (int k = i; k < n; k += T) f(k); }); for (auto& x : t) x.join(); }

struct Buf {
    void* p = nullptr; size_t n = 0;
    Buf() = default; Buf(const Buf&) = delete; Buf& operator=(const Buf&) = delete;
    ~Buf() { if (p) (void)hipFree(p); }
    void alloc(size_t b) { if (p) (void)hipFree(p); n = b; HC(hipMalloc(&p, b + 256)); }
    template <class T> void set(const std::vector<T>& v) { if (!p || n != v.size() * sizeof(T)) alloc(v.size() * sizeof(T)); HC(hipMemcpy(p, v.data(), n, hipMemcpyHostToDevice)); }
    template <class T> std::vector<T> get() const { std::vector<T> h(n / sizeof(T)); HC(hipMemcpy(h.data(), p, n, hipMemcpyDeviceToHost)); return h; }
};
static RadTensor tensor(void* d, uint32_t dt, std::initializer_list<int64_t> s) { RadTensor t{}; t.data = d; t.dtype = dt; t.rank = (uint32_t)s.size(); int i = 0; for (auto x : s) t.shape[i++] = x; int64_t a = 1; for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = a; a *= t.shape[k]; } return t; }

struct Plugin {
    int (*count)(); const RadKernelInfo* (*at)(int);
    explicit Plugin(const char* so) {
        void* h = dlopen(so, RTLD_NOW | RTLD_LOCAL); if (!h) { fprintf(stderr, "%s\n", dlerror()); exit(2); }
        count = (int (*)())dlsym(h, "rad_kernel_count"); at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        auto open = (int (*)())dlsym(h, "rad_plugin_open"); if (!count || !at || (open && open() != RAD_OK)) { fprintf(stderr, "%s does not open\n", so); exit(2); }
    }
    const RadKernelInfo* get(const char* name) const { for (int i = 0; i < count(); ++i) if (!strcmp(at(i)->name, name)) return at(i); fprintf(stderr, "no kernel %s\n", name); exit(2); }
};

/* ---- weights: `pool` different experts of one rate, and what they decode to */
struct Weights {
    int r4, ring, N, K, pool;
    std::vector<uint32_t> lab; std::vector<uint8_t> exps, codes, scales;      /* pool experts in a row */
    int declared = 0, col = 0;      /* above 0: `exps` is what the layout hook stored, and a launch is told rows of so many bytes */
    int64_t lw() const { return N * heph_row_words(K, r4); }
    int64_t eb() const { return N * (declared && HEPH_SEG % K != 0 ? heph_dev_exp_bytes(K) : heph_exp_bytes(K)); }
};
static Weights make_weights(int r4, bool up, int N, int K, int pool, int kind) {      /* kind: 0 plain scales, 1 one scale a row, 2 with the bytes 0 and 255 */
    Weights w{ r4, r4 == HEPH_RAW ? 1 : up ? HEPH_UP_RING : HEPH_DOWN_RING, N, K, pool, {}, {}, {}, {} };
    const HephCode* c = heph_code_of(r4);
    w.lab.resize(pool * w.lw()); w.exps.resize(pool * w.eb()); w.codes.resize((size_t)pool * N * K / 2); w.scales.resize((size_t)pool * N * K / 32);
    for (int e = 0; e < pool; ++e) {
        std::vector<uint8_t> l((size_t)N * K), s((size_t)N * K / 32);
        if (c) { for (size_t i = 0; i < l.size(); ++i) { const HephPhase* h = c->ph + (i & 3) % c->phases; l[i] = (uint8_t)(rnd() & ((1u << (h->coded + h->free)) - 1)); } heph_pack_labels(c, N, K, l.data(), &w.lab[e * w.lw()]); }
        else for (int64_t i = 0; i < w.lw(); ++i) w.lab[e * w.lw() + i] = rnd();
        for (int n = 0; n < N; ++n) for (int g = 0, B = 0; g < K / 32; ++g) { if (g % (HEPH_SEG / 32) == 0) { B = kind == 1 ? 120 : 116 + rnd() % 6; if (kind == 2 && rnd() % 64 == 0) B = rnd() % 2 ? 255 : rnd() % 3; } s[(size_t)n * (K / 32) + g] = (uint8_t)std::max(0, B - (g % (HEPH_SEG / 32) ? (int)(rnd() % 4) : 0)); }
        if (heph_pack_exps(N, K, s.data(), &w.exps[e * w.eb()])) exit(3);
        if (heph_decode(c, w.ring, N, K, &w.lab[e * w.lw()], &w.exps[e * w.eb()], &w.codes[(size_t)e * N * K / 2], &w.scales[(size_t)e * N * K / 32])) exit(3);
    }
    return w;
}
/* One op's weights on the card: HEPH_TABLES tables, table t of rate w[t * rates / HEPH_TABLES]; its expert i is number i % pool of that rate */
struct Bank {
    std::vector<Weights> w; int ne; bool ptr;
    Buf lab[HEPH_TABLES], exps[HEPH_TABLES], tl[HEPH_TABLES], te[HEPH_TABLES];
    const Weights& of(int t) const { return w[t * w.size() / HEPH_TABLES]; }
    int len(int t) const { return heph_table_at(ne, t + 1) - heph_table_at(ne, t); }
    Bank(std::vector<Weights> v, int experts, bool pointers) : w(std::move(v)), ne(experts), ptr(pointers) {
        for (int t = 0; t < HEPH_TABLES; ++t) {
            const Weights& x = of(t); const int n = len(t), m = ptr ? std::min(n, x.pool) : n; const size_t a = x.lw() * 4, b = x.eb();
            lab[t].alloc(m * a); exps[t].alloc(m * b);
            for (int i = 0; i < m; ++i) { HC(hipMemcpy((char*)lab[t].p + i * a, &x.lab[i % x.pool * x.lw()], a, hipMemcpyHostToDevice)); HC(hipMemcpy((char*)exps[t].p + i * b, &x.exps[i % x.pool * b], b, hipMemcpyHostToDevice)); }
            if (ptr) { std::vector<void*> c, d; for (int i = 0; i < n; ++i) { c.push_back((char*)lab[t].p + i % m * a); d.push_back((char*)exps[t].p + i % m * b); } tl[t].set(c); te[t].set(d); }
        }
    }
    void operands(RadTensor* o) const {
        for (int t = 0; t < HEPH_TABLES; ++t) {
            const Weights& x = of(t);
            o[2 * t] = tensor(ptr ? tl[t].p : lab[t].p, RAD_U32, { len(t), x.N, heph_row_words(x.K, x.r4) }); o[2 * t + 1] = tensor(ptr ? te[t].p : exps[t].p, RAD_U8, { len(t), x.N, heph_exp_bytes(x.K) });
            if (x.declared) o[2 * t + 1] = tensor(te[t].p, RAD_U8, { len(t), x.N, x.declared });
            if (ptr) o[2 * t].stride[0] = o[2 * t + 1].stride[0] = 0;
        }
    }
    int table_of(int e) const { int t = 0; while (e >= heph_table_at(ne, t + 1)) ++t; return t; }
    const uint8_t* codes(int e) const { const int t = table_of(e); const Weights& x = of(t); return &x.codes[(size_t)((e - heph_table_at(ne, t)) % x.pool) * x.N * x.K / 2]; }
    const uint8_t* scales(int e) const { const int t = table_of(e); const Weights& x = of(t); return &x.scales[(size_t)((e - heph_table_at(ne, t)) % x.pool) * x.N * x.K / 32]; }
};

/* ---- a step: routing, activations */
struct Step {
    int band = 0;      /* the parameter M; 0: the rows */
    int M, tk; bool up; int K;
    std::vector<int32_t> off, so; std::vector<uint16_t> x; std::vector<uint8_t> a; std::vector<float> as;      /* up: rows are tokens; down: slots */
    Buf doff, dso, dx, da, das;
    void upload() { doff.set(off); dso.set(so); if (!x.empty()) dx.set(x); da.set(a); das.set(as); }
};
static void quantise(Step& s) {      /* up's own: E4M3 under the smallest power of two that keeps the group's largest at 448 */
    s.a.resize(s.x.size()); s.as.resize(s.x.size() / 32);
    for (size_t g = 0; g < s.as.size(); ++g) {
        float mx = 0; for (int k = 0; k < 32; ++k) mx = std::max(mx, fabsf(bf16f(s.x[32 * g + k])));
        int e = 0; const float raw = mx * (1.0f / 448.0f), f = mx > 0 ? frexpf(raw, &e) : 0, sc = mx > 0 ? ldexpf(1, f == 0.5f ? e - 1 : e) : 1;
        s.as[g] = sc; for (int k = 0; k < 32; ++k) { const float v = bf16f(s.x[32 * g + k]) / sc; s.a[32 * g + k] = (uint8_t)(to_e4m3(fabsf(v)) | (std::signbit(v) ? 0x80 : 0)); }
    }
}
static void route(Step& s, int ne, bool edges, int hot) {      /* hot: only so many experts get rows. edges: the first rows belong to another launch's experts */
    const int T = s.M * s.tk; std::vector<std::vector<int>> by(ne);
    for (int m = 0; m < s.M; ++m) for (int j = 0; j < s.tk; ++j) by[(rnd() % hot) * 7919 % ne].push_back(m * s.tk + j);
    s.off.assign(1, 0); s.so.clear(); for (auto& v : by) { s.so.insert(s.so.end(), v.begin(), v.end()); s.off.push_back((int)s.so.size()); }
    if (edges) { const int tail = std::min(T, 1 + (int)(rnd() % 7)); const int lead = s.M > 1 ? (int)(rnd() % 9) : 0; for (auto& o : s.off) o = std::max(lead, std::min(o, T - tail)); for (int r = 0; r < T; ++r) if (r >= T - tail || rnd() % 8 == 0) s.so[r] = -1; }
}
static void random_step(Step& s, int M, int tk, bool up, int K, int ne, bool edges, int hot) {
    s.M = M; s.tk = tk; s.up = up; s.K = K; route(s, ne, edges, hot);
    const size_t rows = up ? M : M * tk;
    if (up) { s.x.resize(rows * K); for (auto& v : s.x) { const float u = (rnd() % 65536) / 32768.f - 1, z = u * u * u * 8; v = rnd() % 16 ? to_bf16(z) : 0; } quantise(s); }
    else { s.a.resize(rows * K); for (auto& v : s.a) { v = rnd() & 0x7f; if (v == 0x7f) v = 0; } s.as.resize(rows * K / 32); for (auto& v : s.as) v = ldexpf(1, -(int)(rnd() % 4) - 5); }
    s.upload();
}

/* ---- launches */
struct Out { Buf q, s, y; };
static int run(const Plugin& P, const Bank& W, const Step& s, Out& o, bool chain, float limit = 16, int round = 1, int first = 0) {      /* first: the launch's first expert */
    const int N = W.w[0].N, K = W.w[0].K, T = s.M * s.tk; const bool small = s.M <= HEPH_X_ROWS; static const char* const kR4[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" };
    RadTensor t[HEPH_UP_N] = {}; std::vector<RadParam> p = { RAD_INT("M", s.band ? s.band : s.M), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", W.ne), RAD_INT("top_k", s.tk), RAD_INT("ring", s.up ? HEPH_UP_RING : HEPH_DOWN_RING), RAD_INT("chain", chain) };
    for (int b = 0; b < HEPH_TABLES; ++b) p.push_back(RAD_INT(kR4[b], W.of(b).r4));
    if (W.w[0].declared) p.push_back(RAD_INT("col", W.w[0].col));
    if (s.up) {
        if (small) t[HEPH_UP_X] = tensor(s.dx.p, RAD_BF16, { s.M, K }); else { t[HEPH_UP_A] = tensor(s.da.p, RAD_F8E4M3, { s.M, K }); t[HEPH_UP_AS] = tensor(s.das.p, RAD_F32, { s.M, K / 32 }); }
        t[HEPH_UP_SORTED] = tensor(s.dso.p, RAD_I32, { T }); t[HEPH_UP_OFFSET] = tensor((int32_t*)s.doff.p + first, RAD_I32, { W.ne + 1 }); W.operands(t + HEPH_UP_W0); t[HEPH_UP_Q] = tensor(o.q.p, RAD_F8E4M3, { T, N }); t[HEPH_UP_S] = tensor(o.s.p, RAD_F32, { T, N / 32 });
        p.push_back(RAD_F64("limit", limit)); p.push_back(RAD_INT("round", round));
    } else {
        t[HEPH_DN_A] = tensor(s.da.p, RAD_F8E4M3, { T, K }); t[HEPH_DN_AS] = tensor(s.das.p, RAD_F32, { T, K / 32 }); t[HEPH_DN_SORTED] = tensor(s.dso.p, RAD_I32, { T }); t[HEPH_DN_OFFSET] = tensor((int32_t*)s.doff.p + first, RAD_I32, { W.ne + 1 }); W.operands(t + HEPH_DN_W0); t[HEPH_DN_Y] = tensor(o.y.p, RAD_BF16, { T, N });
    }
    RadArgs a{}; a.t = t; a.n_t = s.up ? HEPH_UP_N : HEPH_DN_N; a.p = p.data(); a.n_p = (int)p.size();
    static const RadKernelInfo *ku = P.get("heph_up_relu2_fp8"), *kd = P.get("heph_down");
    return (s.up ? ku : kd)->launch(&a, nullptr);
}
static void room(Out& o, const Step& s, int N) {      /* outputs, filled with a pattern, and 16 KB behind them that must keep it */
    const size_t T = (size_t)s.M * s.tk; const size_t n[3] = { s.up ? T * N : 0, s.up ? T * N / 32 * 4 : 0, s.up ? 0 : T * N * 2 }; Buf* b[3] = { &o.q, &o.s, &o.y };
    for (int i = 0; i < 3; ++i) if (n[i]) { b[i]->alloc(n[i] + 16384); HC(hipMemset(b[i]->p, 0x5a, n[i] + 16384)); }
}
template <class T> static int64_t past(const std::vector<T>& v, size_t n) { int64_t bad = 0; const uint8_t* p = (const uint8_t*)v.data(); for (size_t i = n * sizeof(T); i < v.size() * sizeof(T); ++i) bad += p[i] != 0x5a; return bad; }

/* ---- the exact sums */
struct Tally { int64_t n = 0, bad = 0, nan = 0, drop = 0, over = 0, nans = 0, split = 0; double worst = 0; bool fine() const { return n && !bad && !nan && !drop && !over; } };
static uint16_t step_bf16(uint16_t u, int d) { const int o = (u & 0x8000 ? -(int)(u & 0x7fff) : u) + d; return (uint16_t)(o < 0 ? 0x8000 | -o : o); }
/* the clamp's t, `side` bf16 steps off where it takes a tanh; its square is rounded to bf16 before E4M3, as on the native path */
static float relu2(float v, float limit, int round, int side, bool twice = true) { if (!(v > 0)) return 0; const float x = v / limit; float t = x < 0.004f ? x * limit : tanhf(x) * limit; if (round) t = bf16f(to_bf16(t)); if (x >= 0.004f) t = bf16f(step_bf16(to_bf16(t), side)); return twice ? bf16f(to_bf16(t * t)) : t * t; }
static Tally judge(const Bank& W, const Step& s, const Out& o, float limit, int round) {
    static const int V[8] = { 0, 1, 2, 3, 4, 6, 8, 12 };      /* code x 2; E4M3 x 2^9 */
    const int N = W.w[0].N, K = W.w[0].K, T = s.M * s.tk, G = K / 32;
    const auto q = o.q.p ? o.q.get<uint8_t>() : std::vector<uint8_t>(); const auto sc = o.s.p ? o.s.get<float>() : std::vector<float>(); const auto y = o.y.p ? o.y.get<uint16_t>() : std::vector<uint16_t>();
    std::vector<int32_t> A(s.a.size()); for (size_t i = 0; i < A.size(); ++i) A[i] = (int32_t)(e4m3f(s.a[i]) * 512);
    std::vector<Tally> part(W.ne + 1);
    auto zero = [&](int r, Tally& t) { for (int n = 0; n < N; ++n) t.drop += s.up ? (q[(size_t)r * N + n] & 0x7f) != 0 || sc[((size_t)r * N + n) / 32] != 1.0f : y[(size_t)r * N + n] != 0; t.n += N; };
    parallel(W.ne, [&](int e) {
        Tally& t = part[e]; if (s.off[e + 1] == s.off[e]) return;
        std::vector<int32_t> d((size_t)N * K); const uint8_t *cp = W.codes(e), *sp = W.scales(e); for (size_t i = 0; i < d.size(); ++i) { const int c = cp[i / 2] >> (4 * (i & 1)) & 15; d[i] = c & 8 ? -V[c & 7] : V[c & 7]; }
        for (int r = s.off[e]; r < s.off[e + 1]; ++r) {
            if (s.so[r] < 0) { zero(r, t); continue; }
            const size_t ar = s.up ? s.so[r] / s.tk : r; const int32_t* a = &A[ar * K]; std::vector<double> x(N), z(N);
            for (int n = 0; n < N; ++n) {
                for (int g = 0; g < G; ++g) { int32_t u = 0, v = 0; for (int k = 0; k < 32; ++k) { const int32_t m = d[(size_t)n * K + 32 * g + k] * a[32 * g + k]; u += m; v += abs(m); } const int b = sp[n * G + g]; const double f = b == 255 ? NAN : ldexp((double)s.as[ar * G + g], b - 137); x[n] += u * f; z[n] += v * fabs(f); }
            }
            for (int n = 0; n < N; ++n) {
                const double tol = 32 * ldexp(1, -24) * z[n];
                if (!s.up) {
                    const uint16_t u = y[(size_t)r * N + n]; const bool isn = (u & 0x7fff) > 0x7f80; t.nans += isn; if (isn != std::isnan(x[n])) ++t.nan; if (isn || std::isnan(x[n])) continue;
                    const double v = bf16f(u), step = fabs((double)bf16f(u + 1) - v), over = (fabs(v - x[n]) - step / 2) / (tol + 1e-300); ++t.n; t.bad += over > 1; if (over > t.worst) t.worst = over; continue;
                }
                if (n % 32 == 0) {      /* the group: every output between what the sum's two ends give, under the scale its largest asks for */
                    const float S = sc[((size_t)r * N + n) / 32]; float lo[32], hi[32], ml = 0, mh = 0; bool nn = false;
                    for (int k = 0; k < 32; ++k) nn |= std::isnan(x[n + k]);
                    if (nn) { t.nans += 32; bool any = false; for (int k = 0; k < 32; ++k) any |= (q[(size_t)r * N + n + k] & 0x7f) == 0x7f || S != S; (void)any; continue; }      /* a NaN's code depends on the clamp; judged on down only */
                    for (int k = 0; k < 32; ++k) { const double tk_ = 32 * ldexp(1, -24) * z[n + k]; const auto f = [&](double v, int side) { return relu2(bf16f(to_bf16((float)v)), limit, round, side); }; lo[k] = f(x[n + k] - tk_, -1); hi[k] = f(x[n + k] + tk_, 1); ml = std::max(ml, lo[k]); mh = std::max(mh, hi[k]); }
                    const auto scale = [](float m) { if (!(m > 0)) return 1.0f; int e_; const float f = frexpf(m * (1.0f / 448.0f), &e_); return ldexpf(1, f == 0.5f ? e_ - 1 : e_); };
                    if (!(S >= std::min(scale(ml), scale(mh)) && S <= std::max(scale(ml), scale(mh)))) t.bad += 32;
                    else for (int k = 0; k < 32; ++k) { const uint8_t c = q[(size_t)r * N + n + k]; if (lo[k] == hi[k]) t.split += to_e4m3(relu2(bf16f(to_bf16((float)x[n + k])), limit, round, 0, false) / S) != to_e4m3(lo[k] / S); t.bad += (c & 0x7f ? c : 0) < to_e4m3(lo[k] / S) || (c & 0x7f ? c : 0) > to_e4m3(hi[k] / S); }
                    t.n += 32;
                }
            }
        }
    });
    for (int r = s.off[W.ne]; r < T; ++r) zero(r, part[W.ne]);
    { Tally& t = part[W.ne]; const size_t n = (size_t)s.off[0] * N; for (size_t i = 0; i < n; ++i) t.over += s.up ? q[i] != 0x5a : y[i] != 0x5a5a; }
    Tally t; for (auto& p : part) { t.n += p.n; t.bad += p.bad; t.nan += p.nan; t.drop += p.drop; t.nans += p.nans; t.split += p.split; t.worst = std::max(t.worst, p.worst); }
    t.over = part[W.ne].over + (s.up ? past(q, (size_t)T * N) + past(sc, (size_t)T * N / 32) : past(y, (size_t)T * N)); return t;
}
/* one weight an output: row r's only activation is 1 (up: also -1) at column r % K */
static Tally weights(const Plugin& P, bool up, int r4, int N, int K, int M, bool chain) {
    const int ne = 9, tk = 10; Tally t; const float limit = 4096; std::vector<Weights> v; v.push_back(make_weights(r4, up, N, K, ne, 1)); Bank W(std::move(v), ne, false);
    const int per = up ? M : M * tk;
    for (int base = 0; base < (up ? 2 * K : K); base += per) {
        Step s; s.M = M; s.tk = tk; s.up = up; s.K = K; route(s, ne, false, ne);
        if (up) { s.x.assign((size_t)M * K, 0); for (int m = 0; m < M; ++m) { const int c = (base + m) % (2 * K); s.x[(size_t)m * K + c % K] = to_bf16(c < K ? 1.f : -1.f); } quantise(s); }
        else { s.a.assign((size_t)per * K, 0); s.as.assign((size_t)per * K / 32, 1); for (int r = 0; r < per; ++r) s.a[(size_t)r * K + (base + r) % K] = 0x38; }
        s.upload(); Out o; room(o, s, N); if (run(P, W, s, o, chain, limit) != RAD_OK) { t.bad = -1; return t; } HC(hipDeviceSynchronize());
        const auto q = up ? o.q.get<uint8_t>() : std::vector<uint8_t>(); const auto sc = up ? o.s.get<float>() : std::vector<float>(); const auto y = up ? std::vector<uint16_t>() : o.y.get<uint16_t>();
        static const float V[8] = { 0, .5f, 1, 1.5f, 2, 3, 4, 6 };
        for (int e = 0; e < ne; ++e) for (int r = s.off[e]; r < s.off[e + 1]; ++r) for (int n = 0; n < N; ++n) {
            const int c = up ? (base + s.so[r] / tk) % (2 * K) : (base + r) % K, k = c % K, nib = W.codes(e)[((size_t)n * K + k) / 2] >> (4 * (k & 1)) & 15; float w = ldexpf(nib & 8 ? -V[nib & 7] : V[nib & 7], W.scales(e)[n * (K / 32) + k / 32] - 127); if (c >= K) w = -w;
            const float got = up ? e4m3f(q[(size_t)r * N + n]) * sc[((size_t)r * N + n) / 32] : bf16f(y[(size_t)r * N + n]); ++t.n; t.bad += got != (up ? (w > 0 ? w * w : 0) : w); }
    }
    return t;
}

static std::vector<std::string> split(const std::string& s, char c) { std::vector<std::string> r(1); for (char x : s) if (x == c) r.emplace_back(); else r.back() += x; return r; }

static std::vector<std::vector<int>> sets(bool up, bool several) {
    std::vector<std::vector<int>> v;
#define X(...) v.push_back({ __VA_ARGS__ });
    if (up) { HEPH_UP_SETS(X) } else { HEPH_DOWN_SETS(X) }
#undef X
    v.erase(std::remove_if(v.begin(), v.end(), [&](const std::vector<int>& s) { return (s.size() > 1) != several; }), v.end()); return v;
}
enum { HEPH_CASE = 12 };
static bool g_ok = true;
static void say(const char* what, bool up, const std::vector<int>& r, int N, int K, int M, const char* form, const Tally& t) {
    const bool ok = t.fine(); g_ok &= ok; std::string k; for (int x : r) { char b[16]; snprintf(b, sizeof b, "%s%g", k.empty() ? "" : "+", x / 4.0); k += b; }
    printf("%-8s %-4s K %-12s %4d x %4d  %4d tokens %-9s %10ld outputs, wrong %lld, NaN misplaced %lld (of %lld), nonzero in empty rows %lld, written outside %lld, furthest %.2f of the limit  %s\n", what, up ? "up" : "down", k.c_str(), N, K, M, form, t.n, t.bad, t.nan, t.nans, t.drop, t.over, t.worst, ok ? "ok" : "WRONG"); fflush(stdout);
}
static void sums(const Plugin& P, bool up, const std::vector<int>& r, int N, int K, int M, bool chain, bool edges, bool tab, int ne, int band = 0) {
    std::vector<Weights> v; for (int x : r) v.push_back(make_weights(x, up, N, K, 6, edges ? 2 : 0)); Bank W(std::move(v), ne, tab);
    Step s; random_step(s, M, 10, up, K, ne, edges, M > 64 ? std::min(ne, 24) : ne); s.band = band; Out o; room(o, s, N);
    Tally t; if (run(P, W, s, o, chain) == RAD_OK) { HC(hipDeviceSynchronize()); t = judge(W, s, o, 16, 1); } say(band ? ("to " + std::to_string(band)).c_str() : edges ? "edges" : "sums", up, r, N, K, M, chain ? "chained" : "", t);
}
/* The K columns from col on of experts of 2,048, by the way a rank of four gets them: labels cut as they lie, exponents through the plugin's hooks. */
static Weights hooked(const Plugin& P, const Weights& s, int K, int col) {
    Weights w{ s.r4, s.ring, s.N, K, s.pool, {}, {}, {}, {} }; w.declared = (int)heph_exp_bytes(s.K); w.col = col;
    const RadKernelInfo* k = P.get("heph_down"); RadEncoding enc{}; if (heph_encoding_make(s.r4, s.ring, s.N, s.K, &enc) != RAD_OK) exit(3);
    int sel = -1; for (int i = 0; i < (int)enc.n_planes; ++i) if (!strcmp(enc.plane[i].role, "exps")) sel = i;
    const RadParam p[] = { RAD_INT("K", K), RAD_INT("col", col) }; const int64_t rw = heph_row_words(s.K, s.r4), at = col / 128 * s.r4, cw = heph_row_words(K, s.r4);
    for (int e = 0; e < s.pool; ++e) {
        RadTensor t = tensor((void*)&s.exps[e * s.eb()], RAD_U8, { s.N, w.declared }); RadLayout l{};
        if (k->layout(p, 2, HEPH_DN_W0 + 1, &enc, &sel, &t, 1, &l) != RAD_OK || l.bytes <= 0) { puts("the layout hook declines"); exit(3); }
        std::vector<uint8_t> b(l.bytes); if (k->relayout(p, 2, HEPH_DN_W0 + 1, &enc, &sel, &t, 1, b.data(), l.bytes) != RAD_OK) { puts("the relayout hook fails"); exit(3); }
        w.exps.insert(w.exps.end(), b.begin(), b.end());
        for (int n = 0; n < s.N; ++n) {
            const uint32_t* l0 = &s.lab[e * s.lw() + n * rw + at]; w.lab.insert(w.lab.end(), l0, l0 + cw);
            const uint8_t *c = &s.codes[((size_t)(e * s.N + n) * s.K + col) / 2], *g = &s.scales[((size_t)(e * s.N + n) * s.K + col) / 32]; w.codes.insert(w.codes.end(), c, c + K / 2); w.scales.insert(w.scales.end(), g, g + K / 32);
        }
    }
    if ((int64_t)w.exps.size() != s.pool * w.eb()) { puts("the hook's bytes are not the piece's"); exit(3); }
    return w;
}
static void served(const Plugin& P, int r4, int col, int M, int band, bool chain, bool edges) {
    std::vector<Weights> v; v.push_back(hooked(P, make_weights(r4, false, 768, HEPH_SEG, 6, edges ? 2 : 0), 1024, col)); Bank W(std::move(v), 512, true);
    Step s; random_step(s, M, 10, false, 1024, 512, edges, M > 64 ? 24 : 512); s.band = band; Out o; room(o, s, 768);
    Tally t; if (run(P, W, s, o, chain) == RAD_OK) { HC(hipDeviceSynchronize()); t = judge(W, s, o, 16, 1); } say("served", false, { r4 }, 768, 1024, M, col ? "col 1024" : "col 0", t);
}
static int test(const Plugin& P) {
    {   /* fixed data, whatever runs before or after it */
        const uint64_t keep = g_s; g_s = 0x9E3779B97F4A7C15ull;
        std::vector<Weights> v; v.push_back(make_weights(HEPH_CASE, true, 256, 768, 6, 0)); Bank W(std::move(v), 64, false);
        for (int M : { 4, 80 }) { Step s; random_step(s, M, 10, true, 768, 64, false, 64); Out o; room(o, s, 256); Tally t; if (run(P, W, s, o, false) == RAD_OK) { HC(hipDeviceSynchronize()); t = judge(W, s, o, 16, 1); }
            say("rounding", true, { HEPH_CASE }, 256, 768, M, "", t); const bool ok = t.split >= 10; g_ok &= ok; printf("         %lld outputs tell the two roundings apart%s\n", t.split, ok ? "" : ": too few, WRONG"); }
        g_s = keep;
    }
    for (int up = 1; up >= 0; --up) {
        const int K0 = up ? 768 : 2048;
        for (auto& r : sets(up, false)) {
            for (int M : { 64, 512 }) say("weights", up, r, 128, K0, M, M == 64 ? "chained" : "", weights(P, up, r[0], 128, K0, M, M == 64));
            if (!up) for (int K : { 1024, 4096 }) say("weights", up, r, 128, K, 64, "", weights(P, up, r[0], 128, K, 64, false));
            for (int M : { 1, 2, 3, 5, 16, 28, 33, 64 }) sums(P, up, r, 256, K0, M, M & 1, false, M & 2, 64);
            for (int M : { 1, 4, 28, 64, 65, 300 }) sums(P, up, r, 256, K0, M, M & 1, true, M & 4, 64);
            for (int M : { 65, 300, 1200 }) sums(P, up, r, 256, K0, M, false, false, M & 4, 64);
            for (int M : { 1, 3, 16, 28, 48, 64, 65, 300, 1200 }) sums(P, up, r, up ? 1024 : 768, up ? 768 : 1024, M, M <= 64, M & 1, true, M & 3 ? 512 : 64);      /* a quarter of the width */
            sums(P, up, r, up ? 4096 : 768, up ? 768 : 4096, 4, true, true, true, 512); sums(P, up, r, up ? 4096 : 768, up ? 768 : 4096, 80, false, true, true, 512);
        }
        static const int B[][2] = { { 1, 1 }, { 1, 16 }, { 15, 16 }, { 16, 16 }, { 1, 64 }, { 17, 64 }, { 33, 64 }, { 64, 64 }, { 1, 4096 }, { 17, 4096 }, { 64, 4096 }, { 65, 4096 }, { 300, 4096 } };      /* rows, band */
        const std::vector<int> r0 = sets(up, false)[0];
        for (int F : { 1024, 2048, 4096 }) { for (auto& b : B) for (int chain = 0; chain < 2; ++chain) sums(P, up, r0, up ? F : 768, up ? 768 : F, b[0], chain, true, true, 512, b[1]); }
        if (!up) for (auto& r : sets(up, false)) for (int col : { 0, 1024 }) for (auto& b : { std::pair<int, int>{ 4, 16 }, { 24, 64 }, { 64, 64 }, { 65, 4096 }, { 1200, 4096 } }) for (int edges = 0; edges < 2; ++edges) served(P, r[0], col, b.first, b.second, b.first <= 64, edges);
        for (auto& r : sets(up, true)) for (int M : { 1, 3, 16, 64, 200 }) for (int edges = 0; edges < 2; ++edges) sums(P, up, r, 256, K0, M, M & 1, edges, true, 100);
    }
    /* NemoChonk-Flash-422B shapes (latent 1536, intermediate 7168 and WS2=3584 / WS4=1792 / WS8=896 straddling slices). */
    for (int r4 : { 8, 9, 11, 12, 14, 15, 16 }) {
        for (int M : { 1, 3, 16, 33, 64, 65, 300 })
            sums(P, true, { r4 }, 256, 1536, M, M <= 64 && (M & 1), M & 2, true, 64);
        for (int K : { 896, 1792, 3584, 7168 })
            for (int M : { 1, 4, 24, 64, 65, 300 })
                sums(P, false, { r4 }, 256, K, M, M <= 64 && (M & 1), true, true, 64);
    }
    for (int K : { 896, 1792, 3584 })
        for (int col : { 0, K, 2 * K })
            if (col + K <= 7168)
                for (int M : { 4, 24, 64, 65, 300 }) {
                    std::vector<Weights> v;
                    v.push_back(hooked(P, make_weights(13, false, 256, 7168, 4, 2), K, col));
                    Bank W(std::move(v), 64, true);
                    Step s; random_step(s, M, 10, false, K, 64, true, M > 64 ? 16 : 64);
                    Out o; room(o, s, 256);
                    Tally t; if (run(P, W, s, o, M <= 64) == RAD_OK) { HC(hipDeviceSynchronize()); t = judge(W, s, o, 16, 1); }
                    say("flash-ws", false, { 13 }, 256, K, M, "sliced", t);
                }
    puts(g_ok ? "PASS" : "FAIL"); return g_ok ? 0 : 1;
}

/* ---- native kernels, times */
struct Native {      /* MXFP4 [512, N, K]; even / odd experts are every second one */
    Buf w, s; int N, K, ne;
    Native(const Weights& v, int experts) : N(v.N), K(v.K), ne(experts) { const size_t a = (size_t)N * K / 2, b = (size_t)N * K / 32; w.alloc(a * ne); s.alloc(b * ne); for (int e = 0; e < ne; ++e) { HC(hipMemcpy((char*)w.p + a * e, &v.codes[a * (e % v.pool)], a, hipMemcpyHostToDevice)); HC(hipMemcpy((char*)s.p + b * e, &v.scales[b * (e % v.pool)], b, hipMemcpyHostToDevice)); } }
};
static int (*g_patch)(const RadArgs*, RadStream) = nullptr;      /* --patch LIB: another build of radiance's MXFP4 down kernel */
static int run_native(const Plugin* nemo, const Plugin& stock, const Native& W, const Step& s, Out& o, bool chain, bool patch = false) {
    const int N = W.N, K = W.K, T = s.M * s.tk, n = W.ne / 2; const size_t a = (size_t)N * K / 2, b = (size_t)N * K / 32;
    RadTensor w[4] = { tensor(W.w.p, RAD_FP4E2M1, { n, N, K }), tensor(W.s.p, RAD_E8M0, { n, N, K / 32 }), tensor((char*)W.w.p + a, RAD_FP4E2M1, { n, N, K }), tensor((char*)W.s.p + b, RAD_E8M0, { n, N, K / 32 }) }; for (auto& t : w) t.stride[0] *= 2;
    const RadTensor so = tensor(s.dso.p, RAD_I32, { T }), of = tensor(s.doff.p, RAD_I32, { W.ne + 1 }), q = tensor(o.q.p, RAD_F8E4M3, { T, N }), qs = tensor(o.s.p, RAD_F32, { T, N / 32 }), y = tensor(o.y.p, RAD_BF16, { T, N });
    std::vector<RadParam> p = { RAD_INT("M", s.M), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", W.ne), RAD_INT("top_k", s.tk), RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", chain) }; if (s.up) { p.push_back(RAD_F64("limit", 16)); p.push_back(RAD_INT("round", 1)); }
    std::vector<RadTensor> t; const RadKernelInfo* k;
    if (nemo) { t = s.up ? std::vector<RadTensor>{ tensor(s.dx.p, RAD_BF16, { s.M, K }), w[0], w[1], so, of, w[2], w[3], q, qs } : std::vector<RadTensor>{ tensor(s.da.p, RAD_F8E4M3, { T, K }), tensor(s.das.p, RAD_F32, { T, K / 32 }), w[0], w[1], so, of, w[2], w[3], y }; k = nemo->get(s.up ? "nemo_moe_mxfp4_up_relu2_fp8" : "nemo_moe_mxfp4_down_decode"); }
    else { const int R = s.up ? s.M : T; t = { tensor(s.da.p, RAD_F8E4M3, { R, K }), tensor(s.das.p, RAD_F32, { R, K / 32 }), w[0], w[1], so, of, w[2], w[3] }; if (s.up) { t.push_back(q); t.push_back(qs); } else t.push_back(y);
        for (auto& x : { RAD_INT("group", 128), RAD_STR("a_order", s.up ? "token" : "sorted"), RAD_INT("a_group", 32), RAD_INT("out_group", 32), RAD_INT("ue8m0", 1) }) p.push_back(x); k = stock.get(s.up ? "moe_mxfp4_relu2_fp8" : "moe_gemm_mxfp4a8"); }
    RadArgs g{}; g.t = t.data(); g.n_t = (int)t.size(); g.p = p.data(); g.n_p = (int)p.size(); return patch && !s.up ? g_patch(&g, nullptr) : k->launch(&g, nullptr);
}
/* Activations with one to three values a row: every sum is exact in f32 in any order, so two kernels can differ in nothing but what they do with it. The outputs run from far below the clamp's
 * linear part (0.004 of the limit) over its edge to far beyond the limit. */
static void sparse_step(Step& s, int M, int tk, bool up, int K, int ne, bool edges) {
    s.M = M; s.tk = tk; s.up = up; s.K = K; route(s, ne, edges, ne);
    const size_t rows = up ? M : M * tk;
    if (up) s.x.assign(rows * K, 0); s.a.assign(rows * K, 0); s.as.assign(rows * K / 32, 1.f);
    for (size_t r = 0; r < rows; ++r) {
        const int e = (int)(rnd() % 20) - 4;
        for (int i = 0, n = 1 + rnd() % 3; i < n; ++i) {
            const int k = rnd() % K, sign = rnd() & 1; const float v = ldexpf(1 + (rnd() % 128) / 128.f, e);
            if (up) s.x[r * K + k] = to_bf16(sign ? -v : v); else { s.a[r * K + k] = (uint8_t)(sign << 7 | 7 << 3 | rnd() % 8); s.as[(r * K + k) / 32] = ldexpf(1, e); }
        }
    }
    if (up) quantise(s);
    s.upload();
}
static int same(const Plugin& P, const Plugin& nemo, const Plugin& stock, const std::vector<int>& Ms) {
    int bad = 0;
    for (int up = 1; up >= 0; --up) for (auto& r : sets(up, false)) for (int edges = 0; edges < 2; ++edges) {
        const int N = up ? 2048 : 768, K = up ? 768 : 2048, U = up ? 32 : 1; const Weights v = make_weights(r[0], up, N, K, 8, edges ? 2 : 0); Bank W({ v }, 512, false); Native Z(v, 512);
        std::vector<char> nan(8 * N / U, 0); for (int e = 0; e < 8; ++e) for (int n = 0; n < N; ++n) for (int g = 0; g < K / 32; ++g) if (v.scales[((size_t)e * N + n) * (K / 32) + g] == 255) nan[(e * N + n) / U] = 1;
        for (int M : Ms) for (int exact = 1; exact >= 0; --exact) for (int who = 0; who < 2; ++who) {
            if (who == 0 && M > 32) continue;
            Step s; if (exact) sparse_step(s, M, 10, up, K, 512, edges); else random_step(s, M, 10, up, K, 512, edges, 512);
            Out a, b; room(a, s, N); room(b, s, N); if (run(P, W, s, a, false) || run_native(who ? nullptr : &nemo, stock, Z, s, b, false)) { puts("refused"); return 1; } HC(hipDeviceSynchronize());
            const auto q = up ? a.q.get<uint8_t>() : std::vector<uint8_t>(), q2 = up ? b.q.get<uint8_t>() : q; const auto c = up ? a.s.get<uint32_t>() : std::vector<uint32_t>(), c2 = up ? b.s.get<uint32_t>() : c; const auto y = up ? std::vector<uint16_t>() : a.y.get<uint16_t>(), y2 = up ? y : b.y.get<uint16_t>();
            int64_t n[3] = {}, d[3] = {}, low = 0, edge = 0, high = 0;      /* kept rows, NaN outputs of kept rows, rows without an expert */
            for (int e = 0; e < 512; ++e) for (int t = s.off[e]; t < s.off[e + 1]; ++t) for (int k = 0; k < N; ++k) {
                const size_t i = (size_t)t * N + k; const int w = s.so[t] < 0 ? 2 : nan[(e % 8 * N + k) / U] ? 1 : 0;
                ++n[w]; d[w] += up ? q[i] != q2[i] || c[i / 32] != c2[i / 32] : y[i] != y2[i] && !((y[i] & 0x7fff) > 0x7f80 && (y2[i] & 0x7fff) > 0x7f80);      /* any NaN is a NaN */

                if (up && w == 0) { const float z = sqrtf(e4m3f(q[i]) * ldexpf(1, (int)(c[i / 32] >> 23) - 127)); low += z > 0 && z < 0.056f; edge += z >= 0.056f && z < 0.072f; high += z > 15.5f; }
            }
            for (int t = s.off[512]; t < M * 10; ++t) for (int k = 0; k < N; ++k) { const size_t i = (size_t)t * N + k; ++n[2]; d[2] += up ? q[i] != q2[i] || c[i / 32] != c2[i / 32] : y[i] != y2[i]; }
            const bool ok = !exact || (!d[0] && !d[1] && (who == 0 || !d[2])); bad += !ok;      /* nemochonk's kernels leave rows without an expert as they are */
            printf("same  %-6s %-4s K %-5g %4d tokens, %-9s kept rows %lld of %lld differ, NaN outputs %lld of %lld, rows without an expert %lld of %lld", exact ? "exact" : "random", up ? "up" : "down", r[0] / 4.0, M, who ? "radiance" : "nemochonk", d[0], n[0], d[1], n[1], d[2], n[2]);
            if (up) printf("; clamp: %lld in the linear part, %lld at its edge, %lld at the limit", low, edge, high);
            puts(ok ? "" : "  WRONG"); fflush(stdout);
        }
    }
    printf("same: %s\n", bad ? "FAILED" : "PASS"); return bad;
}
static int g_width = 2048;      /* --width: the experts' intermediate width on this rank */
static int parts(const Plugin& P, const std::vector<Bank*>& B, const Step& s, Out& o) { int at = 0; for (const Bank* b : B) { if (int r = run(P, *b, s, o, false, 16, 1, at)) return r; at += b->ne; } return RAD_OK; }
/* Unchained: a chained form reads the engine's record at byte 992 of its arguments, which HIP does not allocate, and thousands of launches reach the end of its argument buffer. */
static int bench(const Plugin& P, const Plugin* nemo, const Plugin* stock, const std::string& dir, const std::vector<int>& Ms, int rounds, const std::vector<std::string>& arms) {
    std::map<std::string, std::vector<Bank*>> B[2]; Native* Z[2] = {};
    for (int up = 0; up < 2; ++up) for (auto& a : arms) { const int N = up ? g_width : 768, K = up ? 768 : g_width; if (a == "native" || a == "stock" || a == "patch") { if (!Z[up]) Z[up] = new Native(make_weights(12, up, N, K, 16, 0), 512); continue; } const auto ud = split(a, '/');
        for (auto& part : split(up ? ud[0] : ud.back(), '+')) { const auto rn = split(part, 'x'); std::vector<Weights> v; for (auto& r : split(rn[0], ':')) v.push_back(make_weights(atoi(r.c_str()), up, N, K, 16, 0)); B[up][a].push_back(new Bank(std::move(v), rn.size() > 1 ? atoi(rn[1].c_str()) : 512, false)); } }
    for (int M : Ms) {
        FILE* f = fopen((dir + "/r" + std::to_string(M) + ".bin").c_str(), "rb"); int sets_ = 0; if (!f || fread(&sets_, 4, 1, f) != 1) { fprintf(stderr, "no routes for %d\n", M); return 2; } std::vector<Step> S[2]; double live = 0;
        for (int up = 0; up < 2; ++up) S[up] = std::vector<Step>(sets_);
        for (int z = 0; z < sets_; ++z) { std::vector<int32_t> off(513), so(M * 10); if (fread(off.data(), 4, 513, f) != 513 || fread(so.data(), 4, so.size(), f) != so.size()) return 2; for (int e = 0; e < 512; ++e) live += off[e + 1] > off[e]; for (int up = 0; up < 2; ++up) { Step& s = S[up][z]; random_step(s, M, 10, up, up ? 768 : g_width, 512, false, 512); s.off = off; s.so = so; s.upload(); } }
        fclose(f); Out o[2]; for (int up = 0; up < 2; ++up) room(o[up], S[up][0], up ? g_width : 768);
        hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1)); std::map<std::string, std::vector<float>> t[2]; const int rep = M > 64 ? 1 : M <= 4 ? 6 : 3;
        for (int r = -1; r < rounds; ++r) for (size_t i = 0; i < arms.size(); ++i) for (int up = 1; up >= 0; --up) {
            const std::string& a = arms[(i + r + 1) % arms.size()]; const bool nat = a == "native" || a == "stock" || a == "patch"; HC(hipDeviceSynchronize()); HC(hipEventRecord(e0, nullptr));
            for (int k = 0; k < rep; ++k) for (auto& s : S[up]) if ((nat ? run_native(a == "native" && M <= 32 ? nemo : nullptr, *stock, *Z[up], s, o[up], false, a == "patch") : parts(P, B[up][a], s, o[up])) != RAD_OK) { fprintf(stderr, "%s refused\n", a.c_str()); return 2; }
            HC(hipEventRecord(e1, nullptr)); HC(hipEventSynchronize(e1)); float ms; HC(hipEventElapsedTime(&ms, e0, e1)); if (r >= 0) t[up][a].push_back(ms * 1e3f / (rep * sets_)); }
        for (auto& a : arms) { float m[2]; for (int up = 0; up < 2; ++up) { auto v = t[up][a]; std::sort(v.begin(), v.end()); m[up] = v[v.size() / 2]; } printf("time M %4d live %5.1f %-10s up %8.2f down %8.2f pair %8.2f us\n", M, live / sets_, a.c_str(), m[1], m[0], m[0] + m[1]); } fflush(stdout);
    }
    return 0;
}

int main(int n, char** v) {
    if (n < 2) { fprintf(stderr, "usage: see the head of heph_gpu_test.cpp\n"); return 2; }
    int cards = 0; hipDeviceProp_t pr; if (hipGetDeviceCount(&cards) != hipSuccess || !cards || hipGetDeviceProperties(&pr, 0) != hipSuccess || strncmp(pr.gcnArchName, "gfx12", 5)) { puts("no gfx12 card: skipped"); return 77; }
    const Plugin P(v[1]); const Plugin *nemo = nullptr, *stock = nullptr; for (int i = 2; i + 2 < n; ++i) if (!strcmp(v[i], "--native")) { nemo = new Plugin(v[i + 1]); stock = new Plugin(v[i + 2]); }
    for (int i = 2; i + 1 < n; ++i) if (!strcmp(v[i], "--patch")) { void* h = dlopen(v[i + 1], RTLD_NOW | RTLD_LOCAL); g_patch = h ? (int (*)(const RadArgs*, RadStream))dlsym(h, "r4d_rad_moe_mxfp4") : nullptr; if (!g_patch) { fprintf(stderr, "no patch\n"); return 2; } }
    for (int i = 2; i + 1 < n; ++i) if (!strcmp(v[i], "--width")) g_width = atoi(v[i + 1]);
    auto ints = [](const char* s) { std::vector<int> r; for (auto& x : split(s, ',')) r.push_back(atoi(x.c_str())); return r; };
    if (n > 6 && !strcmp(v[2], "--bench")) return bench(P, nemo, stock, v[3], ints(v[4]), atoi(v[5]), split(v[6], ','));
    if (n > 6 && !strcmp(v[2], "--same") && nemo) return same(P, *nemo, *stock, ints(v[3]));
    return test(P);
}
