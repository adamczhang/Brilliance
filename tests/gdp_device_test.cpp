/* NemoChonk's gated DeltaProduct mixer on the card: libr4d's gdp_update and gdp_chunk rows
 * (libr4d/r4d_gdp.hip) against libref's launches of the same ops, and the libgeneric rows that
 * serve the rest of the mixer (arch/mistrallarge5/rad_block_gdp.h: ple_conv, act_mul, the
 * gainless rmsnorm over head_v groups, mul_weight) against libref at the mixer's shapes.
 *
 * Every token operand is laid out as the block issues it: q, k and v are column slices of the
 * convolution's [T, q|k|v] rows, a and b of the [T, a|b] projection's, each read at the fused
 * row's pitch. Inputs draw a release-like spread of decays (one head at layer 0's A_log 7.84,
 * dt_bias 3.5, whose state is wiped every token), a few zero keys (the L2 eps alone in the root),
 * decay logits past softplus's threshold and saturated betas. Both plugins are dlopen'd and rows
 * found by name, so the device answer is the one the engine would reach.
 *
 * Usage: gdp_device_test libr4d.dll libref.dll nano_r4d.dll [--perf]. Exits 77 when no gfx12 card is visible.
 * --perf adds the timing table at NemoChonk's shapes (24 heads, TP1; 12, TP2; 40, Flash) and
 * libr4d's gdn_chunk_scan at the equivalent expanded-step count for comparison. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using Fn = int (*)(const RadArgs*, RadStream);

constexpr int K = 128;

std::mt19937 rng(20261217);
float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
uint16_t bf(float x) { return rad_f32_to_bf16(x); }
float fb(uint16_t h) { return rad_bf16_to_f32(h); }

RadTensor tensor(const void* p, uint32_t dt, std::vector<int64_t> shape,
                 std::vector<int64_t> strides = {}) {
    RadTensor t{};
    t.data = const_cast<void*>(p);
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = strides.empty() ? st : strides[i];
        st *= shape[i];
    }
    return t;
}

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void f(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void s(const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); }
};

double rel_l2_bf(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, double* norm) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = fb(ref[i]), g = fb(got[i]);
        se += (g - r) * (g - r);
        sr += r * r;
    }
    if (norm) *norm = std::sqrt(sr);
    return std::sqrt(se / std::max(sr, 1e-30));
}
double rel_l2_f(const std::vector<float>& ref, const std::vector<float>& got, double* maxabs) {
    double se = 0, sr = 0, ma = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        se += d * d;
        sr += (double)ref[i] * ref[i];
        ma = std::max(ma, std::fabs(d));
        if (std::isnan(got[i]) != std::isnan(ref[i])) ma = INFINITY;
    }
    if (maxabs) *maxabs = ma;
    return std::sqrt(se / std::max(sr, 1e-30));
}

/* ================================================================== the gated DeltaProduct */

struct Case {
    const char* name;
    bool chunk;
    std::vector<int> len;       /* tokens a sequence */
    int H = 24, V = 64, n = 3;
    int width = 1;              /* state_idx columns (verify: candidates a row) */
    std::vector<int> accepted;  /* verify: num_accepted a sequence (empty: all 1) */
    std::vector<int> init;      /* has_init a sequence (empty: all 1) */
    int dead = -1;              /* a sequence whose slot is -1 */
    bool edges = true;          /* zero keys, softplus past 20, saturated betas */
    int chunk_param = 64;
    bool perf = false;          /* a timing row, not a correctness one */
    bool anchor = false;        /* state_form anchor: columns 0..2 the anchor, 3..5 the records */
};

struct Data {
    int T = 0, N = 0, cw = 0, abw = 0, slots = 0;
    std::vector<uint16_t> qkv, ab, o;
    std::vector<float> alog, dtb, state;
    std::vector<int32_t> idx, cu, acc, init;
};

Data make(const Case& c) {
    Data d;
    d.N = (int)c.len.size();
    d.cu.assign(d.N + 1, 0);
    for (int s = 0; s < d.N; ++s) d.cu[s + 1] = d.cu[s] + c.len[s];
    d.T = d.cu[d.N];
    const int H = c.H, V = c.V, n = c.n;
    /* The fused rows, each a little wider than its parts so the views carry a real pitch. */
    d.cw = H * K + H * n * K + H * n * V + 16;
    d.abw = H + H * n + 8;
    d.qkv.resize((size_t)d.T * d.cw);
    for (auto& x : d.qkv) x = bf(nrm());
    d.ab.resize((size_t)d.T * d.abw);
    for (int t = 0; t < d.T; ++t) {
        for (int h = 0; h < H; ++h) d.ab[(size_t)t * d.abw + h] = bf(1.5f * nrm());
        for (int j = 0; j < H * n; ++j) d.ab[(size_t)t * d.abw + H + j] = bf(1.5f * nrm());
        for (int j = H + H * n; j < d.abw; ++j) d.ab[(size_t)t * d.abw + j] = bf(9.f);
    }
    if (c.edges) {
        for (int t = 0; t < d.T; t += 7) {
            const int h = t % H, j = t % n;
            uint16_t* kp = &d.qkv[(size_t)t * d.cw + H * K + (size_t)(h * n + j) * K];
            std::fill(kp, kp + K, (uint16_t)0);                             /* a zero key */
        }
        for (int t = 3; t < d.T; t += 11) d.ab[(size_t)t * d.abw + (t % H)] = bf(30.f);
        for (int t = 5; t < d.T; t += 13) {
            d.ab[(size_t)t * d.abw + H + (t % (H * n))] = bf(t % 2 ? 25.f : -25.f);
        }
        for (int t = 2; t < d.T; t += 17) d.ab[(size_t)t * d.abw + ((t + 1) % H)] = bf(-30.f);
    }
    d.alog.resize(H);
    d.dtb.resize(H);
    for (int h = 0; h < H; ++h) { d.alog[h] = uni(-4.f, 1.5f); d.dtb[h] = uni(-5.f, 1.f); }
    d.alog[0] = 7.84f; d.dtb[0] = 3.5f;           /* layer 0's head 5: g = -8900 a token */
    if (H > 2) { d.alog[1] = -8.f; d.dtb[1] = -6.f; }   /* almost no decay */
    /* Slots: width a sequence, shuffled, and two the batch never names. */
    d.slots = d.N * c.width + 2;
    std::vector<int32_t> perm(d.slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    d.idx.resize((size_t)d.N * c.width);
    for (int s = 0; s < d.N; ++s)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)s * c.width + j] = perm[(size_t)s * c.width + j];
    /* The anchor's row names one anchor slot in columns 0..2 and one factor slot in 3..5 (the core's
     * two copies, KVManager::state_index_row). */
    if (c.anchor)
        for (int s = 0; s < d.N; ++s)
            for (int j = 0; j < c.width; ++j)
                d.idx[(size_t)s * c.width + j] = perm[(size_t)s * c.width + (j < 3 ? 0 : 3)];
    if (c.dead >= 0)
        for (int j = 0; j < c.width; ++j) d.idx[(size_t)c.dead * c.width + j] = -1;
    d.state.resize((size_t)d.slots * H * V * K);
    for (auto& x : d.state) x = 0.3f * nrm();
    /* A factor block starts zero, as the core clears a granted slot: a zero record replays as the
     * identity. */
    if (c.anchor)
        for (int s = 0; s < d.N; ++s)
            std::fill(d.state.begin() + (size_t)perm[(size_t)s * c.width + 3] * H * V * K,
                      d.state.begin() + (size_t)(perm[(size_t)s * c.width + 3] + 1) * H * V * K, 0.f);
    d.acc = c.accepted.empty() ? std::vector<int32_t>(d.N, 1) : c.accepted;
    d.init = c.init.empty() ? std::vector<int32_t>(d.N, 1) : c.init;
    d.o.assign((size_t)d.T * H * V, bf(7.f));
    return d;
}

struct Bufs { const void *qkv, *ab, *alog, *dtb, *idx, *cu, *acc, *init; void *state, *o; };

int launch_gdp(const Case& c, const Data& d, const Bufs& b, Fn fn, RadStream stream = nullptr,
               void* scratch = nullptr, int64_t scratch_bytes = 0) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    std::vector<RadTensor> t;
    t.push_back(tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }));
    t.push_back(tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }));
    t.push_back(tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }));
    t.push_back(tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }));
    t.push_back(tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }));
    t.push_back(tensor(b.alog, RAD_F32, { H }));
    t.push_back(tensor(b.dtb, RAD_F32, { H }));
    t.push_back(tensor(b.state, RAD_F32, { d.slots, H, V, K }));
    t.push_back(tensor(b.idx, RAD_I32, { d.N, c.width }));
    t.push_back(tensor(b.cu, RAD_I32, { d.N + 1 }));
    if (!c.chunk) t.push_back(tensor(b.acc, RAD_I32, { d.N }));
    t.push_back(tensor(b.init, RAD_I32, { d.N }));
    t.push_back(tensor(b.o, RAD_BF16, { T, H, V }));
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    if (c.chunk) P.i("chunk", c.chunk_param);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    if (!c.chunk) P.s("mode", "verify");
    if (c.anchor) P.s("state_form", "anchor");
    P.s("dtype", "bf16");
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = P.p.data(); a.n_p = (int)P.p.size();
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, stream);
}

/* gdp_chunk's scratch at this case's M, from the row's own hook (0: the row asks for none). */
int64_t chunk_scratch_bytes(const Case& c, const Data& d, const RadKernelInfo* k) {
    if (!k->scratch) return 0;
    Params P;
    P.i("M", d.T); P.i("heads", c.H); P.i("head_k", K); P.i("head_v", c.V); P.i("householder", c.n);
    P.i("chunk", c.chunk_param); P.s("dtype", "bf16");
    RadArgs a{};
    a.p = P.p.data(); a.n_p = (int)P.p.size();
    return k->scratch(&a);
}

/* A device scratch buffer, poisoned so a read of anything the preamble did not write shows. */
struct Scratch {
    void* p = nullptr;
    int64_t bytes = 0;
    explicit Scratch(int64_t b) : bytes(b) {
        if (b > 0) {
            hipcheck(hipMalloc(&p, (size_t)b), "scratch");
            hipcheck(hipMemset(p, 0xff, (size_t)b), "scratch poison");
        }
    }
    ~Scratch() { if (p) (void)hipFree(p); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
};

/* gdp_update in prefill mode: the same operands, mode "prefill". */
int launch_gdp_prefill(const Case& c, const Data& d, const Bufs& b, Fn fn) {
    const int H = c.H, V = c.V, n = c.n, T = d.T;
    const uint16_t* base = (const uint16_t*)b.qkv;
    const uint16_t* abb = (const uint16_t*)b.ab;
    RadTensor t[13] = {
        tensor(base, RAD_BF16, { T, H, K }, { d.cw, K, 1 }),
        tensor(base + H * K, RAD_BF16, { T, H, n, K }, { d.cw, n * K, K, 1 }),
        tensor(base + H * K + H * n * K, RAD_BF16, { T, H, n, V }, { d.cw, n * V, V, 1 }),
        tensor(abb, RAD_BF16, { T, H }, { d.abw, 1 }),
        tensor(abb + H, RAD_BF16, { T, H, n }, { d.abw, n, 1 }),
        tensor(b.alog, RAD_F32, { H }), tensor(b.dtb, RAD_F32, { H }),
        tensor(b.state, RAD_F32, { d.slots, H, V, K }),
        tensor(b.idx, RAD_I32, { d.N, c.width }), tensor(b.cu, RAD_I32, { d.N + 1 }),
        RadTensor{}, tensor(b.init, RAD_I32, { d.N }), tensor(b.o, RAD_BF16, { T, H, V }) };
    Params P;
    P.i("M", T); P.i("heads", H); P.i("head_k", K); P.i("head_v", V); P.i("householder", n);
    P.f("scale", 1.0 / std::sqrt((double)K)); P.f("l2_eps", 1e-6);
    P.s("mode", "prefill"); P.s("dtype", "bf16");
    RadArgs a{};
    a.t = t; a.n_t = 13; a.p = P.p.data(); a.n_p = (int)P.p.size();
    return fn(&a, nullptr);
}

int g_fail = 0;

namespace nc_elem {

/* bf16 bit patterns as a monotone integer line, so |a - b| counts representable steps. */
inline int64_t ord(uint16_t h) { return (h & 0x8000u) ? -(int64_t)(h & 0x7fffu) : (int64_t)h; }
inline bool is_nan(uint16_t h) { return (h & 0x7f80u) == 0x7f80u && (h & 0x7fu); }

struct Cmp {
    int64_t diff = 0, worst = 0, nan_bad = 0;
    void add(uint16_t got, uint16_t want) {
        if (is_nan(want) || is_nan(got)) { nan_bad += is_nan(want) != is_nan(got); return; }
        const int64_t d = ord(got) > ord(want) ? ord(got) - ord(want) : ord(want) - ord(got);
        if (d) { ++diff; worst = std::max(worst, d); }
    }
    bool ok() const { return nan_bad == 0 && worst <= 1; }

};

/* A draw over the activations a block sees: mostly O(1..30) (both sides of the clamp at 16), with
 * the specials on the first row: +-0, +-inf, NaN, values at and beyond the limit, and tiny ones. */
inline void fill(std::vector<uint16_t>& v, int64_t rows, int64_t n, int64_t ld, uint64_t seed,
                 float scale, bool specials) {
    std::mt19937_64 r(seed | 1);
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t i = 0; i < n; ++i) {
            const float u = (float)((int64_t)(r() % 200001) - 100000) / 100000.0f;
            v[(size_t)(m * ld + i)] = bf(u * scale * (1 + (float)(r() % 4)));
        }
    if (!specials) return;
    const float sp[] = { 0.0f, -0.0f, INFINITY, -INFINITY, NAN, 16.0f, -16.0f, 15.9f, 64.0f,
                         -64.0f, 1e-30f, -1e-30f, 3.0e38f, -3.0e38f, 0.5f, 1.0f };
    for (int64_t i = 0; i < n && i < (int64_t)(sizeof sp / sizeof *sp); ++i)
        v[(size_t)i] = bf(sp[i]);
}

}  /* namespace nc_elem */

// Nano elementwise rows, adapted from hazyumps' selftest at 6c2cd2ca3.
// Host and device start with identical inputs, including sentinel padding.
void check_nano_elements(const KernelPlugin& nano, const KernelPlugin& ref) {
    auto check = [&](const char* op, int64_t M, int64_t n, int64_t ns, int64_t pad,
                     bool second, bool rounded, double limit, bool bf_logits) {
        const bool relu = !ns, write = !std::strcmp(op, "wres_write");
        const int64_t width = write ? ns * n : n, pitch = width + pad;
        const auto* gpu = nano.row((std::string(op) + "_bf16").c_str());
        const auto* cpu = ref.row((std::string("ref_") + op).c_str());
        if (!gpu || !cpu) { ++g_fail; std::printf("missing %s\n", op); return; }
        std::vector<uint16_t> y(M * pitch, 0x1234), x(M * (n + pad)), v(M * (n + 3 * pad));
        std::vector<uint16_t> s(M * (ns * n + pad)), logits(ns);
        std::vector<float> w(ns), ret(ns);
        for (int64_t i = 0; i < ns; ++i) {
            w[i] = i ? 1.7f * (float)i - 1.3f : 9.f;
            ret[i] = i ? 2.3f - 1.4f * (float)i : -12.f;
            logits[i] = bf(w[i]);
        }
        nc_elem::fill(x, M, n, n + pad, 119, relu ? 12.f : 2.f, relu);
        nc_elem::fill(v, M, n, n + 3 * pad, 153, 2.f, false);
        if (ns) nc_elem::fill(write ? y : s, M, ns * n, ns * n + pad, 81, 4.f, M > 1);
        Device<uint16_t> dy(y), dx(x), dv(v), ds(s), dl(logits);
        Device<float> dw(w), dr(ret);
        Params params;
        params.i("M", M); params.i("n", n); params.s("dtype", "bf16");
        if (relu) {
            params.f("limit", limit);
            if (rounded) params.i("round", 1);
        } else {
            params.i("streams", ns);
            if (write) params.f("max_forget", limit);
        }
        auto run = [&](const RadKernelInfo* row, bool device) {
            std::vector<RadTensor> args;
            if (relu || write) args.push_back(tensor(device ? dx.p : x.data(), RAD_BF16, {M, n}, {n + pad, 1}));
            if (write) {
                args.push_back(second ? tensor(device ? dv.p : v.data(), RAD_BF16, {M, n}, {n + 3 * pad, 1}) : RadTensor{});
                args.push_back(tensor(device ? dw.p : w.data(), RAD_F32, {ns}));
                args.push_back(tensor(device ? dr.p : ret.data(), RAD_F32, {ns}));
            } else if (!relu) {
                args.push_back(tensor(device ? ds.p : s.data(), RAD_BF16, {M, ns * n}, {ns * n + pad, 1}));
                args.push_back(bf_logits ? tensor(device ? dl.p : logits.data(), RAD_BF16, {ns})
                                         : tensor(device ? dw.p : w.data(), RAD_F32, {ns}));
            }
            args.push_back(tensor(device ? dy.p : y.data(), RAD_BF16, {M, width}, {pitch, 1}));
            RadArgs a{};
            a.t = args.data(); a.n_t = (int)args.size(); a.world_size = 1;
            a.p = params.p.data(); a.n_p = (int)params.p.size();
            return row->launch(&a, nullptr);
        };
        bool pass = run(cpu, false) == RAD_OK && run(gpu, true) == RAD_OK;
        hipcheck(hipDeviceSynchronize(), op);
        auto result = dy.get();
        nc_elem::Cmp cmp;
        for (size_t i = 0; i < result.size(); ++i) {
            if ((int64_t)i % pitch < width) cmp.add(result[i], y[i]);
            else pass = pass && result[i] == 0x1234;
        }
        pass = pass && cmp.ok();
        std::printf("  %s M=%lld width=%lld pad=%lld worst=%lld ulp %s\n", op,
                    (long long)M, (long long)width, (long long)pad, (long long)cmp.worst, pass ? "PASS" : "FAIL");
        if (!pass) ++g_fail;
    };
    auto relu2_clamped_check = [&](int m, int n, int round, double limit, int pad) {
        check("relu2_clamped", m, n, 0, pad, false, round != 0, limit, false);
    };
    auto wres_read_check = [&](int m, int n, int ns, int pad, bool bf_logits) {
        check("wres_read", m, n, ns, pad, false, false, 0, bf_logits);
    };
    auto wres_write_check = [&](int m, int n, int ns, bool second, double mf, int pad) {
        check("wres_write", m, n, ns, pad, second, false, mf, false);
    };
    {
        for (int round : { 0, 1 }) {
            relu2_clamped_check(1, 4096, round, 16.0, 0);      /* one token's shared expert */
            relu2_clamped_check(10, 4096, round, 16.0, 8);     /* one token's routed slots */
            relu2_clamped_check(37, 12288, round, 16.0, 0);    /* the dense FFN */
            relu2_clamped_check(7, 645, round, 16.0, 3);       /* ragged: one column a thread */
        }
        relu2_clamped_check(3, 33, 0, 0.5, 1);
        relu2_clamped_check(70000, 8, 1, 16.0, 0);             /* past 65535 rows */
    }
    {
        wres_read_check(1, 3072, 3, 0, false);
        wres_read_check(37, 3072, 3, 8, false);
        wres_read_check(5, 645, 3, 3, true);
        wres_read_check(4, 256, 8, 0, false);
        wres_read_check(3, 40, 1, 0, true);
    }
    {
        for (bool u2 : { false, true }) {
            wres_write_check(1, 3072, 3, u2, 0.1, 0);
            wres_write_check(37, 3072, 3, u2, 0.1, 8);
            wres_write_check(5, 645, 3, u2, 0.1, 3);
        }
        wres_write_check(4, 256, 8, true, 1.0, 0);
        wres_write_check(3, 40, 1, false, 0.0, 0);
    }
}


struct DevData {
    Device<uint16_t> qkv, ab, o;
    Device<float> alog, dtb, state;
    Device<int32_t> idx, cu, acc, init;
    explicit DevData(const Data& d)
        : qkv(d.qkv), ab(d.ab), o(d.o), alog(d.alog), dtb(d.dtb), state(d.state), idx(d.idx),
          cu(d.cu), acc(d.acc), init(d.init) {}
    Bufs bufs() const {
        return { qkv.p, ab.p, alog.p, dtb.p, idx.p, cu.p, acc.p, init.p, state.p, o.p };
    }
};

/* Bounds: libref is f32 throughout and so are these kernels' state products, so the gap is
 * summation order plus bf16 output rounding. The kbench tolerance of the gdn rows is 2e-2; these
 * hold the device ten to a hundred times tighter. */
constexpr double kOutTol = 2e-3, kStateTol = 2e-4;

void check_case(const Case& c, const KernelPlugin& r4d, const KernelPlugin& ref, bool prefill_mode) {
    const Data d = make(c);
    const char* ref_name = c.chunk ? "ref_gdp_chunk" : "ref_gdp_update";
    const char* dev_name = c.chunk ? "gdp_chunk_k128_c64_bf16" : "gdp_update_k128_bf16";
    const RadKernelInfo* rk = ref.row(ref_name);
    const RadKernelInfo* dk = r4d.row(dev_name);
    if (!rk || !dk) { std::printf("  missing row %s or %s\n", ref_name, dev_name); ++g_fail; return; }
    std::vector<uint16_t> ro = d.o;
    std::vector<float> rs = d.state;
    Bufs hb{ d.qkv.data(), d.ab.data(), d.alog.data(), d.dtb.data(), d.idx.data(), d.cu.data(),
             d.acc.data(), d.init.data(), rs.data(), ro.data() };
    const int rrc = prefill_mode ? launch_gdp_prefill(c, d, hb, rk->launch) : launch_gdp(c, d, hb, rk->launch);
    /* gdp_chunk twice: the fused kernel (no scratch) and the split prep + scan (the row's
     * scratch); gdp_update once. */
    const int forms = c.chunk ? 2 : 1;
    for (int f = 0; f < forms; ++f) {
        DevData dd(d);
        Scratch scr(c.chunk && f == 1 ? chunk_scratch_bytes(c, d, dk) : 0);
        if (c.chunk && f == 1 && !scr.p) {
            std::printf("  %-70s the row asks for no scratch  FAIL\n", c.name);
            ++g_fail;
            continue;
        }
        const int drc = prefill_mode ? launch_gdp_prefill(c, d, dd.bufs(), dk->launch)
                                     : launch_gdp(c, d, dd.bufs(), dk->launch, nullptr, scr.p, scr.bytes);
        hipcheck(hipDeviceSynchronize(), "sync");
        const std::string name = std::string(c.name) + (!c.chunk ? "" : f ? " [split]" : " [fused]");
        if (rrc != RAD_OK || drc != RAD_OK) {
            std::printf("  %-70s ref rc %d, card rc %d  FAIL\n", name.c_str(), rrc, drc);
            ++g_fail;
            continue;
        }
        double onorm = 0, sma = 0;
        const double eo = rel_l2_bf(ro, dd.o.get(), &onorm);
        const double es = rel_l2_f(rs, dd.state.get(), &sma);
        /* Untouched slots and a dead sequence's rows must match exactly; rel_l2 covers both, and a
         * zero reference must still be a real answer. */
        const bool ok = eo < kOutTol && es < kStateTol && onorm > 0 && std::isfinite(sma);
        std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e (max abs %.1e)  %s\n", name.c_str(), eo, es,
                    sma, ok ? "PASS" : "FAIL");
        if (!ok) ++g_fail;
    }
}

/* The chunk must agree with the sequential recurrence on the same inputs (gdp_update prefill). */
void check_chunk_vs_update(const Case& c, const KernelPlugin& r4d) {
    const Data d = make(c);
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    DevData a(d), b(d);
    Case cc = c; cc.chunk = true;
    Scratch scr(chunk_scratch_bytes(cc, d, ck));
    const int r1 = launch_gdp(cc, d, a.bufs(), ck->launch, nullptr, scr.p, scr.bytes);
    const int r2 = launch_gdp_prefill(c, d, b.bufs(), uk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    double sma = 0;
    const double eo = rel_l2_bf(b.o.get(), a.o.get(), nullptr);
    const double es = rel_l2_f(b.state.get(), a.state.get(), &sma);
    const bool ok = r1 == RAD_OK && r2 == RAD_OK && eo < kOutTol && es < kStateTol;
    std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e  %s\n",
                (std::string(c.name) + ": chunk [split] vs update prefill").c_str(), eo, es, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

/* The anchor form across two steps: step one verifies a window of four candidates a sequence and
 * accepts c1.accepted; step two verifies two tokens a sequence and replays step one's records. libref
 * runs both steps from the same initial state; the device runs step two from its own step-one state.
 * Step two's outputs and the whole state must agree. */
void check_anchor_two_steps(const Case& c1, const KernelPlugin& r4d, const KernelPlugin& ref) {
    const RadKernelInfo* rk = ref.row("ref_gdp_update");
    const RadKernelInfo* dk = r4d.row("gdp_update_k128_bf16");
    if (!rk || !dk) { std::printf("  missing rows\n"); ++g_fail; return; }
    const Data d1 = make(c1);
    std::vector<uint16_t> ro1 = d1.o;
    std::vector<float> rs1 = d1.state;
    Bufs hb1{ d1.qkv.data(), d1.ab.data(), d1.alog.data(), d1.dtb.data(), d1.idx.data(), d1.cu.data(),
              d1.acc.data(), d1.init.data(), rs1.data(), ro1.data() };
    const int rc1 = launch_gdp(c1, d1, hb1, rk->launch);
    DevData dd1(d1);
    const int dc1 = launch_gdp(c1, d1, dd1.bufs(), dk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    /* Step two: two tokens a sequence, each sequence's accepted count from step one's window. */
    Case c2 = c1;
    c2.len.assign(c1.len.size(), 2);
    c2.accepted.assign(c1.len.size(), 1);
    for (size_t s = 0; s < c2.accepted.size(); ++s) c2.accepted[s] = 1 + (int)(s % 4);
    Data d2 = make(c2);
    d2.idx = d1.idx;
    d2.alog = d1.alog;
    d2.dtb = d1.dtb;
    d2.acc = c2.accepted;
    std::vector<uint16_t> ro2 = d2.o;
    std::vector<float> rs2 = rs1;
    Bufs hb2{ d2.qkv.data(), d2.ab.data(), d2.alog.data(), d2.dtb.data(), d2.idx.data(), d2.cu.data(),
              d2.acc.data(), d2.init.data(), rs2.data(), ro2.data() };
    const int rc2 = launch_gdp(c2, d2, hb2, rk->launch);
    Data d2d = d2;
    d2d.state = dd1.state.get();
    DevData dd2(d2d);
    const int dc2 = launch_gdp(c2, d2d, dd2.bufs(), dk->launch);
    hipcheck(hipDeviceSynchronize(), "sync");
    double onorm = 0, sma = 0;
    const double eo = rel_l2_bf(ro2, dd2.o.get(), &onorm);
    const double es = rel_l2_f(rs2, dd2.state.get(), &sma);
    const bool ok = rc1 == RAD_OK && dc1 == RAD_OK && rc2 == RAD_OK && dc2 == RAD_OK &&
                    eo < kOutTol && es < kStateTol && onorm > 0 && std::isfinite(sma);
    std::printf("  %-70s o rel_l2 %.2e  state rel_l2 %.2e  %s\n",
                (std::string(c1.name) + ": step two").c_str(), eo, es, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
}

/* ================================================================== the rest of the mixer */

/* ple_conv over the block's [q|k|v] slice of the gdp_in row, prefill (has_init) and a decode step
 * (num_accepted), against libref; then act_mul, the per-head rmsnorm and mul_weight. */
void check_mixer_ops(const KernelPlugin& r4d, const KernelPlugin& ref, int H) {
    const int n = 3, V = 64;
    const int conv = H * K + H * n * K + H * n * V, zd = H * V, inw = conv + zd;
    struct Shape { const char* name; std::vector<int> len; bool decode; };
    const Shape shapes[] = { { "prefill 2 sequences (300, 212 rows)", { 300, 212 }, false },
                             { "decode 4 sequences, one row each", { 1, 1, 1, 1 }, true } };
    for (const Shape& sh : shapes) {
        const int N = (int)sh.len.size();
        std::vector<int32_t> cu(N + 1, 0);
        for (int s = 0; s < N; ++s) cu[s + 1] = cu[s] + sh.len[s];
        const int T = cu[N];
        std::vector<uint16_t> in((size_t)T * inw), w((size_t)conv * 4), core((size_t)T * zd);
        for (auto& x : in) x = bf(nrm());
        for (auto& x : w) x = bf(0.5f * nrm());
        for (auto& x : core) x = bf(nrm());
        const int slots = N + 3, SL = 3;
        std::vector<uint16_t> cst((size_t)slots * conv * SL);
        for (auto& x : cst) x = bf(nrm());
        std::vector<int32_t> cidx(N), hinit(N), nacc(N, 1);
        for (int s = 0; s < N; ++s) { cidx[s] = slots - 1 - s; hinit[s] = s % 2; }
        std::vector<float> gain(zd);
        for (auto& x : gain) x = uni(0.5f, 1.5f);

        auto run_conv = [&](Fn fn, void* x, void* wv, void* st, void* c, void* ci, void* hi,
                            void* na, void* y) {
            RadTensor t[9] = {
                tensor(x, RAD_BF16, { T, conv }, { inw, 1 }), tensor(wv, RAD_BF16, { conv, 4 }),
                tensor(st, RAD_BF16, { slots, conv, SL }), tensor(c, RAD_I32, { N + 1 }), RadTensor{},
                tensor(ci, RAD_I32, { N }), sh.decode ? RadTensor{} : tensor(hi, RAD_I32, { N }),
                sh.decode ? tensor(na, RAD_I32, { N }) : RadTensor{}, tensor(y, RAD_BF16, { T, conv }) };
            Params P;
            P.i("M", T); P.i("n", conv); P.i("width", 4); P.i("dilation", 1); P.s("dtype", "bf16");
            RadArgs a{};
            a.t = t; a.n_t = 9; a.p = P.p.data(); a.n_p = (int)P.p.size();
            return fn(&a, nullptr);
        };
        /* conv */
        {
            std::vector<uint16_t> ry((size_t)T * conv, 0), rst = cst;
            const RadKernelInfo* rk = ref.row("ref_ple_conv");
            const RadKernelInfo* gk = r4d.row("ple_conv_bf16");
            const int rrc = run_conv(rk->launch, in.data(), w.data(), rst.data(), cu.data(),
                                     cidx.data(), hinit.data(), nacc.data(), ry.data());
            Device<uint16_t> din(in), dw(w), dst(cst), dy(std::vector<uint16_t>((size_t)T * conv, 0));
            Device<int32_t> dcu(cu), dci(cidx), dhi(hinit), dna(nacc);
            const int grc = run_conv(gk->launch, din.p, dw.p, dst.p, dcu.p, dci.p, dhi.p, dna.p, dy.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            double nn = 0;
            const double ey = rel_l2_bf(ry, dy.get(), &nn), es = rel_l2_bf(rst, dst.get(), nullptr);
            const bool ok = rrc == RAD_OK && grc == RAD_OK && ey < 4e-3 && es == 0.0 && nn > 0;
            std::printf("  ple_conv_bf16 (libgeneric), n %d, %-36s y %.2e  window %.1e  %s\n", conv,
                        sh.name, ey, es, ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
        /* act_mul(silu(z), o) with z the gate slice of the gdp_in row */
        std::vector<uint16_t> ry((size_t)T * zd, 0);
        {
            auto run = [&](Fn fn, void* z, void* o, void* y) {
                RadTensor t[3] = { tensor(z, RAD_BF16, { T, zd }, { inw, 1 }),
                                   tensor(o, RAD_BF16, { T, zd }), tensor(y, RAD_BF16, { T, zd }) };
                Params P;
                P.i("M", T); P.i("n", zd); P.s("act", "silu"); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            const int rrc = run(ref.row("ref_act_mul")->launch, in.data() + conv, core.data(), ry.data());
            Device<uint16_t> din(in), dc(core), dy(std::vector<uint16_t>((size_t)T * zd, 0));
            const int grc = run(r4d.row("act_mul_bf16")->launch, din.p + conv, dc.p, dy.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const double e = rel_l2_bf(ry, dy.get(), nullptr);
            const bool ok = rrc == RAD_OK && grc == RAD_OK && e < 4e-3;
            std::printf("  act_mul_bf16 (libgeneric), silu gate, n %d, %-36s %.2e  %s\n", zd, sh.name, e,
                        ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
        /* rmsnorm with no gain over rows of head_v (M = T * H), in place, then mul_weight */
        {
            auto run_norm = [&](Fn fn, void* x) {
                RadTensor t[3] = { tensor(x, RAD_BF16, { (int64_t)T * H, V }), RadTensor{},
                                   tensor(x, RAD_BF16, { (int64_t)T * H, V }) };
                Params P;
                P.i("M", (int64_t)T * H); P.i("n", V); P.f("eps", 1e-5); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            auto run_gain = [&](Fn fn, void* x, void* gw) {
                RadTensor t[3] = { tensor(x, RAD_BF16, { T, zd }), tensor(gw, RAD_F32, { zd }),
                                   tensor(x, RAD_BF16, { T, zd }) };
                Params P;
                P.i("M", T); P.i("n", zd); P.s("dtype", "bf16");
                RadArgs a{};
                a.t = t; a.n_t = 3; a.p = P.p.data(); a.n_p = (int)P.p.size();
                return fn(&a, nullptr);
            };
            std::vector<uint16_t> rx = ry;
            const int r1 = run_norm(ref.row("ref_rmsnorm")->launch, rx.data());
            std::vector<uint16_t> rn = rx;
            const int r2 = run_gain(ref.row("ref_mul_weight")->launch, rx.data(), gain.data());
            Device<uint16_t> dx(ry);
            Device<float> dg(gain);
            const int g1 = run_norm(r4d.row("rmsnorm_bf16")->launch, dx.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const std::vector<uint16_t> dn = dx.get();
            const int g2 = run_gain(r4d.row("mul_weight_bf16")->launch, dx.p, dg.p);
            hipcheck(hipDeviceSynchronize(), "sync");
            const double en = rel_l2_bf(rn, dn, nullptr), eg = rel_l2_bf(rx, dx.get(), nullptr);
            const bool ok = r1 == RAD_OK && r2 == RAD_OK && g1 == RAD_OK && g2 == RAD_OK && en < 4e-3 &&
                            eg < 6e-3;
            std::printf("  rmsnorm_bf16 gainless (n %d) + mul_weight_bf16 f32 gain, %-26s %.2e / %.2e  %s\n",
                        V, sh.name, en, eg, ok ? "PASS" : "FAIL");
            if (!ok) ++g_fail;
        }
    }
}

/* ================================================================== timing */

float time_ms(const std::function<void()>& f, int iters) {
    hipEvent_t a, b;
    hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b));
    f();
    hipcheck(hipDeviceSynchronize(), "warm");
    hipcheck(hipEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) f();
    hipcheck(hipEventRecord(b, nullptr));
    hipcheck(hipEventSynchronize(b));
    float ms = 0;
    hipcheck(hipEventElapsedTime(&ms, a, b));
    (void)hipEventDestroy(a); (void)hipEventDestroy(b);
    return ms / iters;
}

void perf(const KernelPlugin& r4d, const KernelPlugin& stock) {
    std::printf("\ntiming (us a launch, mean of 20 after one warm-up):\n");
    const RadKernelInfo* ck = r4d.row("gdp_chunk_k128_c64_bf16");
    const RadKernelInfo* uk = r4d.row("gdp_update_k128_bf16");
    for (int H : { 24, 12, 40 }) {
        for (int M : { 512, 2048 }) {
            Case c{ "perf", true, { M } };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            Scratch scr(chunk_scratch_bytes(c, d, ck));
            const float uf = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), ck->launch); }, 20);
            const float us = 1e3f * time_ms([&] {
                (void)launch_gdp(c, d, dd.bufs(), ck->launch, nullptr, scr.p, scr.bytes); }, 20);
            std::printf("  gdp_chunk   heads %2d  prefill M=%4d (one sequence)  fused %9.1f us  split %9.1f us"
                        "  (%.2f us a token, scratch %.1f MB)\n", H, M, uf, us, us / M, scr.bytes / 1e6);
        }
        for (int N : { 1, 8, 32 }) {
            Case c{ "perf", false, std::vector<int>(N, 1) };
            c.H = H;
            c.edges = false;
            const Data d = make(c);
            DevData dd(d);
            const float us = 1e3f * time_ms([&] { (void)launch_gdp(c, d, dd.bufs(), uk->launch); }, 20);
            std::printf("  gdp_update  heads %2d  decode M=1 x %2d sequences (verify)   %9.1f us\n", H, N, us);
        }
    }
    /* libr4d's gated delta net chunk scan over the same expanded-step count (3 x M steps), for
     * scale: its value head is 128 wide where GDP's is 64, and it takes A from gdn_kkt_solve. */
    const RadKernelInfo* gk = stock.row("gdn_chunk_scan_k128_v128_c64_bf16");
    if (gk) {
        for (int M : { 512, 2048 }) {
            const int T = 3 * M, H = 24;
            std::vector<uint16_t> q((size_t)T * H * K), A((size_t)T * H * 64, bf(0.01f)), vv((size_t)T * H * 128);
            for (auto& x : q) x = bf(0.1f * nrm());
            for (auto& x : vv) x = bf(nrm());
            std::vector<float> g((size_t)T * H, -0.01f), be((size_t)T * H, 0.5f), st((size_t)H * 128 * K, 0.f);
            std::vector<int32_t> cu = { 0, T }, sidx = { 0 };
            Device<uint16_t> dq(q), dA(A), dv(vv), dout(std::vector<uint16_t>((size_t)T * H * 128));
            Device<float> dg(g), db(be), dst(st);
            Device<int32_t> dcu(cu), dsi(sidx);
            RadTensor t[11] = {
                tensor(dq.p, RAD_BF16, { T, H, K }), tensor(dq.p, RAD_BF16, { T, H, K }),
                tensor(dv.p, RAD_BF16, { T, H, 128 }), tensor(dA.p, RAD_BF16, { T, H, 64 }),
                tensor(dg.p, RAD_F32, { T, H }), tensor(db.p, RAD_F32, { T, H }),
                tensor(dst.p, RAD_F32, { 1, H, 128, K }), tensor(dcu.p, RAD_I32, { 2 }),
                tensor(dout.p, RAD_BF16, { T, H, 128 }), tensor(dst.p, RAD_F32, { 1, H, 128, K }),
                tensor(dsi.p, RAD_I32, { 1, 1 }) };
            Params P;
            P.i("M", T); P.i("head_k", K); P.i("head_v", 128); P.i("chunk", 64); P.f("scale", 0.088);
            RadArgs a{};
            a.t = t; a.n_t = 11; a.p = P.p.data(); a.n_p = (int)P.p.size();
            const float us = 1e3f * time_ms([&] { (void)gk->launch(&a, nullptr); }, 20);
            std::printf("  gdn_chunk_scan (reference) heads 24, V 128, %5d steps (= 3 x %4d)  %9.1f us\n",
                        T, M, us);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s libr4d.dll libref.dll nano_r4d.dll [--perf]\n", argv[0]);
        return 2;
    }
    const bool want_perf = argc > 4 && !std::strcmp(argv[4], "--perf");
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin stock, r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(stock, ref, argv[1], argv[2]) || !r4d.open(argv[3])) return 1;

    std::printf("gdp_chunk / gdp_update against libref (o: bf16 output, state: f32 slots):\n");
    std::vector<Case> cases;
    /* prefill (gdp_chunk) */
    cases.push_back({ "chunk: one sequence of 512 tokens, 24 heads", true, { 512 } });
    cases.push_back({ "chunk: one sequence of 2048 tokens, 24 heads", true, { 2048 } });
    {
        Case c{ "chunk: ragged 1, 21, 22, 300, 7 tokens; cold, dead and warm", true, { 1, 21, 22, 300, 7 } };
        c.init = { 1, 0, 1, 1, 0 };
        c.dead = 3;
        cases.push_back(c);
    }
    { Case c{ "chunk: 12 heads (TP2), 3 sequences of 100, 64 and 333", true, { 100, 64, 333 } }; c.H = 12; cases.push_back(c); }
    { Case c{ "chunk: 40 heads (Flash), 200 tokens", true, { 200 } }; c.H = 40; cases.push_back(c); }
    { Case c{ "chunk: householder 2, head_v 32, 4 heads, 257 tokens", true, { 257 } }; c.H = 4; c.V = 32; c.n = 2; cases.push_back(c); }
    { Case c{ "chunk: householder 4, head_v 128, 3 heads, 130 tokens", true, { 130 } }; c.H = 3; c.V = 128; c.n = 4; cases.push_back(c); }
    { Case c{ "chunk: `chunk` 16 requested (blocks of 64 served), 150 tokens", true, { 150 } }; c.chunk_param = 16; cases.push_back(c); }
    { Case c{ "chunk: no edge inputs, 24 heads, 1000 tokens", true, { 1000 } }; c.edges = false; cases.push_back(c); }
    /* decode and verify (gdp_update) */
    cases.push_back({ "update: decode, 1 sequence, 24 heads", false, { 1 } });
    { Case c{ "update: decode, 32 sequences, 24 heads, one cold, one dead", false, std::vector<int>(32, 1) };
      c.init = std::vector<int>(32, 1); c.init[5] = 0; c.dead = 9; cases.push_back(c); }
    { Case c{ "update: verify 4 candidates, num_accepted 1..4, 12 heads", false, { 4, 3, 4, 2 } };
      c.H = 12; c.width = 4; c.accepted = { 1, 2, 4, 3 }; cases.push_back(c); }
    { Case c{ "update: 40 heads (Flash), decode 8 sequences", false, std::vector<int>(8, 1) }; c.H = 40; cases.push_back(c); }
    /* the anchor form (state_form anchor): one window, then cold, dead and ragged windows */
    { Case c{ "anchor: verify 4 candidates, num_accepted 1..4, 12 heads", false, { 4, 4, 4, 4 } };
      c.H = 12; c.width = 6; c.anchor = true; c.accepted = { 1, 2, 3, 4 }; cases.push_back(c); }
    { Case c{ "anchor: cold, dead and ragged windows of 4, 3, 2, 4, 1 tokens, 24 heads", false, { 4, 3, 2, 4, 1 } };
      c.width = 6; c.anchor = true; c.accepted = { 4, 1, 2, 3, 1 }; c.init = { 1, 0, 1, 1, 1 }; c.dead = 3;
      cases.push_back(c); }
    { Case c{ "update: householder 1, head_v 128, 2 heads", false, { 1, 1 } }; c.H = 2; c.V = 128; c.n = 1; cases.push_back(c); }
    for (const Case& c : cases) check_case(c, r4d, ref, false);
    /* gdp_update's prefill mode: a sequential run of tokens, column 0 read and written once. */
    { Case c{ "update: prefill mode, 2 sequences of 37 and 90 tokens", false, { 37, 90 } };
      check_case(c, r4d, ref, true); }
    { Case c{ "chunk vs update, 24 heads, 700 tokens", false, { 700 } }; check_chunk_vs_update(c, r4d); }
    { Case c{ "anchor: two steps, windows of 4 then 2, 12 heads", false, { 4, 4, 4, 4 } };
      c.H = 12; c.width = 6; c.anchor = true; c.accepted = { 1, 2, 3, 4 }; check_anchor_two_steps(c, r4d, ref); }

    std::printf("\nthe rest of the mixer (libgeneric rows the selector reaches on gfx1201) against libref:\n");
    for (const char* name : {"ple_conv_bf16", "act_mul_bf16", "rmsnorm_bf16", "mul_weight_bf16"})
        if (!stock.row(name)) { std::fprintf(stderr, "missing mixer row %s\n", name); return 1; }
    check_mixer_ops(stock, ref, 24);
    check_nano_elements(r4d, ref);

    if (want_perf) perf(r4d, stock);
    std::printf("\ngdp device test: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
