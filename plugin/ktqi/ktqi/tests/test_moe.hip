// test_moe.hip -- Device verification and microbenchmark for routed-expert ops
// (moe_ktq_gate_up, moe_ktq_down, moe_ktq_up) against moe_ref.c through the plugin ABI.
//
// Usage:
//   test_moe KTQI.so [--mode <f16|auto|dot|i8>]
//   test_moe KTQI.so --bench [--mode <f16|auto|dot|i8>] [--shapes SUBSTR[,SUBSTR..]] [--tokens N[,N..]] [--rate K] [--cold N]
//     (--shapes: only the bench shapes whose name contains one of the substrings; --tokens: those pass lengths;
//      --rate: both projections of every bench shape at rate K instead of the shape's own;
//      --cold N: consecutive launches cycle through N routings, so short passes read experts the cache does not hold)
//
// Modes:
//   When KTQI_MOE_MODE is unset and --mode is omitted (ctest default), test_moe runs:
//     1) Strict f16 baseline parity (h max|err| <= max|ref|/256, y <= max|ref|/128, bit-exact invariants).
//     2) Multi-mode (auto, dot, i8) rel_rms parity, edge cases, and per-mode invariants.
//   When KTQI_MOE_MODE or --mode is set, test_moe runs the verification suite for that mode.
//   The last line of test output is PASS or FAIL with the failure count.
#include <hip/hip_runtime.h>
#include "moe_fixture.h"
#include "ktqi_moe_dev.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace moefx;

#define HIPCHECK(x)                                                                             \
    do {                                                                                        \
        hipError_t e_ = (x);                                                                    \
        if (e_ != hipSuccess) {                                                                 \
            std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_));                        \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while (0)

static int FAILS = 0;
static void fail(const std::string& what) {
    ++FAILS;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

struct Plugin {
    void* h = nullptr;
    const RadKernelInfo *gu = nullptr, *dn = nullptr, *up = nullptr, *dense = nullptr;
    const RadPluginInfo* info = nullptr;
};
static Plugin PI;

static void open_plugin(const char* path, bool bench_mode) {
    PI.h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!PI.h) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); std::exit(2); }
    auto ver = (uint32_t (*)())dlsym(PI.h, "rad_plugin_abi_version");
    auto inf = (const RadPluginInfo* (*)())dlsym(PI.h, "rad_plugin_info");
    auto cnt = (int (*)())dlsym(PI.h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(PI.h, "rad_kernel_at");
    if (!ver || !inf || !cnt || !at || ver() != RAD_ABI_VERSION) {
        std::fprintf(stderr, "%s: not an ABI %d plugin\n", path, RAD_ABI_VERSION);
        std::exit(2);
    }
    PI.info = inf();
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* r = at(i);
        if (r->domain != RAD_DOMAIN_DEVICE) continue;
        if (!std::strcmp(r->op, KTQI_OP_MOE_GU) && !PI.gu) PI.gu = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_DN) && !PI.dn) PI.dn = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_UP) && !PI.up) PI.up = r;
        if (!std::strcmp(r->op, KTQI_OP_NT) && !PI.dense) PI.dense = r;
    }
    if (!PI.gu || !PI.dn || (!bench_mode && (!PI.up || !PI.dense))) {
        std::fprintf(stderr, "%s: the routed-expert rows are missing\n", path);
        std::exit(2);
    }
}

static void set_env_opt(const char* name, const char* val) {
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
}

// Device memory owned by a case.
struct Arena {
    std::vector<void*> a;
    void* get(size_t n) {
        void* d;
        HIPCHECK(hipMalloc(&d, n ? n : 16));
        a.push_back(d);
        return d;
    }
    void* up(const void* h, size_t n) {
        void* d = get(n);
        if (n) HIPCHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice));
        return d;
    }
    ~Arena() {
        for (void* p : a) (void)hipFree(p);
    }
};

struct DevOp {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    void* scratch = nullptr;
    int64_t scratch_bytes = 0;
};

static int build_dev(const Case& c, int op, bool stacked, bool one_class, const RadTensor& x, const RadTensor& y,
                     Arena& ar, DevOp* d, const HostOp& ho, bool verify_unrelayout = true, bool chain = false,
                     int64_t container_W = 0) {
    const bool gate_up = op == KTQI_MOE_GATE_UP;
    const bool is_up = op == KTQI_MOE_UP;
    const bool first_proj = gate_up || is_up;
    const RadKernelInfo* row = gate_up ? PI.gu : is_up ? PI.up : PI.dn;
    const KtqiMoePos* at = ktqi_moe_positions(op);
    const int64_t N = gate_up ? 2 * c.W : is_up ? c.W : c.D, K = first_proj ? c.D : c.W, ne = c.rt.n_expert;
    const int64_t enc_W = container_W > 0 ? container_W : c.W;
    d->p = ho.p;
    if (chain) d->p.push_back(RAD_INT("chain", 1));
    d->t.assign((size_t)at->n_opd, RadTensor{});
    d->t[(size_t)at->x] = x;
    d->t[(size_t)at->y] = y;
    d->t[(size_t)at->sorted] = vec_t(ar.up(c.rt.sorted.data(), (size_t)c.rt.T * 4), RAD_I32, c.rt.T);
    d->t[(size_t)at->offset] = vec_t(ar.up(c.rt.off.data(), (size_t)(ne + 1) * 4), RAD_I32, ne + 1);
    RadEncoding enc_gu, enc_dn;
    if (ktqi_encoding_make(c.m, KTQI_CB_MAD, gate_up ? 1 : 0, gate_up ? 2 * enc_W : enc_W, c.D, &enc_gu) != RAD_OK ||
        ktqi_encoding_make(c.m, KTQI_CB_MAD, 0, c.D, enc_W, &enc_dn) != RAD_OK)
        return RAD_E_INVAL;
    const int n_class = one_class ? 1 : 2;
    for (int cl = 0; cl < n_class; ++cl)
        for (int p = 0; p < KTQI_MP_N; ++p) {
            const int opd = at->plane[cl][p];
            if (opd < 0 || (p == KTQI_MP_DN_SUH && !c.h_rot)) continue;
            const int64_t ent = ktqi_moe_class_entries(ne, n_class, cl);
            const bool rec = p == KTQI_MP_RECORD;
            const RadEncoding* enc = (first_proj && p != KTQI_MP_DN_SUH) ? &enc_gu : &enc_dn;
            const int plane = rec ? KTQI_PLANE_RECORD : p == KTQI_MP_SVH ? KTQI_PLANE_SVH
                              : p == KTQI_MP_SUH1 ? KTQI_PLANE_SUH1 : KTQI_PLANE_SUH;
            std::vector<std::vector<char>> stored((size_t)ent);
            RadLayout L{};
            for (int64_t j = 0; j < ent; ++j) {
                const int64_t e = j * n_class + cl;
                const void* src = rec ? (const void*)(first_proj ? c.gu : c.dn)[(size_t)e].rec.data()
                                      : (const void*)scale_of(c, first_proj, p, e)->data();
                const int64_t numel = rec ? 0 : (int64_t)scale_of(c, first_proj, p, e)->size();
                RadTensor pl = rec ? mat_t((void*)src, RAD_U32, N / 16, ktqi_row_words(K, c.m))
                                   : p == KTQI_MP_SVH ? mat_t((void*)src, RAD_F16, numel, 1)
                                                       : mat_t((void*)src, RAD_F16, 1, numel);
                int sel = plane;
                int rc = row->layout(d->p.data(), (int)d->p.size(), opd, enc, &sel, &pl, 1, &L);
                if (rc != RAD_OK) return rc;
                stored[(size_t)j].resize((size_t)L.bytes);
                rc = row->relayout(d->p.data(), (int)d->p.size(), opd, enc, &sel, &pl, 1, stored[(size_t)j].data(), L.bytes);
                if (rc != RAD_OK) return rc;
                if (verify_unrelayout) {
                    const size_t pb = rec ? (size_t)(N / 16 * ktqi_row_words(K, c.m)) * 4 : (size_t)numel * 2;
                    std::vector<char> back(pb);
                    RadTensor pbk = pl;
                    pbk.data = back.data();
                    rc = row->unrelayout(d->p.data(), (int)d->p.size(), opd, enc, &sel, stored[(size_t)j].data(), L.bytes,
                                         &pbk, 1);
                    if (rc != RAD_OK || std::memcmp(back.data(), src, pb)) fail("unrelayout does not give the plane back");
                }
            }
            RadTensor t{};
            t.dtype = L.dtype;
            t.rank = 1 + L.rank;
            t.shape[0] = ent;
            int64_t numel = 1;
            for (uint32_t r = 0; r < L.rank; ++r) { t.shape[1 + r] = L.shape[r]; numel *= L.shape[r]; }
            for (int r = (int)L.rank, acc = 1; r >= 1; --r) { t.stride[r] = acc; acc *= (int)t.shape[r]; }
            if (stacked) {
                std::vector<char> all((size_t)(ent * L.bytes));
                for (int64_t j = 0; j < ent; ++j)
                    std::memcpy(all.data() + j * L.bytes, stored[(size_t)j].data(), (size_t)L.bytes);
                t.data = ar.up(all.data(), all.size());
                t.stride[0] = numel;
            } else {
                std::vector<void*> ptr((size_t)ent);
                for (int64_t j = 0; j < ent; ++j) ptr[(size_t)j] = ar.up(stored[(size_t)j].data(), (size_t)L.bytes);
                t.data = ar.up(ptr.data(), ptr.size() * sizeof(void*));
                t.stride[0] = 0;
            }
            d->t[(size_t)opd] = t;
        }
    RadArgs a{};
    a.p = d->p.data();
    a.n_p = (int)d->p.size();
    d->scratch_bytes = row->scratch(&a);
    if (d->scratch_bytes < 0) return RAD_E_SCRATCH;
    d->scratch = ar.get((size_t)d->scratch_bytes);
    return RAD_OK;
}

static int launch(const RadKernelInfo* row, const DevOp& d) {
    RadArgs a{};
    a.t = d.t.data();
    a.n_t = (int)d.t.size();
    a.p = d.p.data();
    a.n_p = (int)d.p.size();
    a.scratch = d.scratch;
    a.scratch_bytes = d.scratch_bytes;
    a.world_size = 1;
    return row->launch(&a, nullptr);
}

struct DevRun {
    std::vector<uint16_t> h, y;
    int rc = 0;
};

static DevRun run_dev(const Case& c, bool stacked, bool one_class, const std::vector<uint16_t>* h_in = nullptr,
                      bool chain = false, int64_t container_W = 0) {
    DevRun r;
    Arena ar;
    const int64_t T = c.rt.T;
    r.h.assign((size_t)(T * c.W), 0x7E00);
    r.y.assign((size_t)(T * c.D), 0x7FC0);
    void* dx = ar.up(c.a.data(), c.a.size() * 2);
    void* dh = ar.up(r.h.data(), r.h.size() * 2);
    void* dy = ar.up(r.y.data(), r.y.size() * 2);
    HostOp hg, hd;
    const RadTensor tx = mat_t(dx, c.a_bf16 ? RAD_BF16 : RAD_F16, c.rt.n_tok, c.D);
    const RadTensor th = mat_t(dh, RAD_F16, T, c.W);
    const RadTensor ty = mat_t(dy, RAD_BF16, T, c.D);
    const int first_op = c.ungated ? KTQI_MOE_UP : KTQI_MOE_GATE_UP;
    const RadKernelInfo* first_row = c.ungated ? PI.up : PI.gu;
    build_op(c, first_op, false, one_class, tx, th, &hg);
    build_op(c, KTQI_MOE_DOWN, false, one_class, th, ty, &hd);
    DevOp g, d;
    if ((r.rc = build_dev(c, first_op, stacked, one_class, tx, th, ar, &g, hg, true, chain, container_W)) != RAD_OK)
        return r;
    if ((r.rc = build_dev(c, KTQI_MOE_DOWN, stacked, one_class, th, ty, ar, &d, hd, true, chain, container_W)) != RAD_OK)
        return r;
    if ((r.rc = launch(first_row, g)) != RAD_OK) return r;
    HIPCHECK(hipDeviceSynchronize());
    HIPCHECK(hipMemcpy(r.h.data(), dh, r.h.size() * 2, hipMemcpyDeviceToHost));
    if (h_in) HIPCHECK(hipMemcpy(dh, h_in->data(), h_in->size() * 2, hipMemcpyHostToDevice));
    if ((r.rc = launch(PI.dn, d)) != RAD_OK) return r;
    HIPCHECK(hipDeviceSynchronize());
    HIPCHECK(hipMemcpy(r.y.data(), dy, r.y.size() * 2, hipMemcpyDeviceToHost));
    return r;
}

struct Err {
    double e = 0, m = 0;
    double se = 0, sr = 0;
    long zbad = 0;
    long nbad = 0;
    double rel_rms() const { return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se); }
};

static Err cmp(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const Case& c, int64_t width, bool bf) {
    Err r;
    const int64_t ne = c.rt.n_expert;
    for (int64_t i = 0; i < c.rt.T; ++i) {
        const bool zero = i < c.rt.off[0] || i >= c.rt.off[(size_t)ne] || c.rt.sorted[(size_t)i] < 0;
        for (int64_t n = 0; n < width; ++n) {
            const uint16_t g = got[(size_t)(i * width + n)], f = ref[(size_t)(i * width + n)];
            if (zero) { r.zbad += g != 0; continue; }
            const double a = bf ? bf2f(g) : h2f(g), b = bf ? bf2f(f) : h2f(f);
            if (!std::isfinite(a)) {
                ++r.nbad;
                r.e = 1e30;
            } else {
                const double d = std::fabs(a - b);
                if (d > r.e) r.e = d;
                r.se += d * d;
            }
            if (std::fabs(b) > r.m) r.m = std::fabs(b);
            r.sr += b * b;
        }
    }
    return r;
}

// Build explicit deterministic routing from expert run lengths.
static Case make_custom_case(int m, int64_t W, int64_t D, const std::vector<int>& run_lens, int protect, int trail,
                             const std::vector<int>& hole_experts, int h_rot = 0, bool a_bf16 = true,
                             bool ungated = false, double limit = 0.0, const char* glu = nullptr) {
    const int64_t ne = (int64_t)run_lens.size();
    int64_t active = 0;
    for (int len : run_lens) active += len;
    const int64_t T = protect + active + trail;
    Case c{};
    c.m = m;
    c.h_rot = h_rot;
    c.glu = glu;
    c.limit = limit;
    c.has_limit = limit > 0.0 ? 1 : 0;
    c.W = W;
    c.D = D;
    c.a_bf16 = a_bf16;
    c.ungated = ungated;
    ktqi_rate_str(m, c.rate);
    c.rt.n_tok = T > 0 ? T : 1;
    c.rt.top_k = 1;
    c.rt.n_expert = ne;
    c.rt.T = T;
    c.rt.sorted.assign((size_t)T, -1);
    c.rt.off.resize((size_t)ne + 1);
    int64_t pos = protect;
    for (int i = 0; i < protect; ++i) c.rt.sorted[(size_t)i] = i;
    for (int64_t e = 0; e < ne; ++e) {
        c.rt.off[(size_t)e] = (int32_t)pos;
        const bool hole = std::find(hole_experts.begin(), hole_experts.end(), (int)e) != hole_experts.end();
        for (int k = 0; k < run_lens[(size_t)e]; ++k) {
            const int64_t idx = pos++;
            c.rt.sorted[(size_t)idx] = (hole && k == run_lens[(size_t)e] / 2) ? -1 : (int32_t)idx;
        }
    }
    c.rt.off[(size_t)ne] = (int32_t)pos;
    const float gs = 12.f / std::sqrt((float)D), ds = 12.f / std::sqrt((float)W);
    for (int64_t e = 0; e < ne; ++e) {
        c.gu.push_back(make_expert(m, ungated ? W : 2 * W, D, !ungated, gs));
        c.dn.push_back(make_expert(m, D, W, false, ds));
    }
    c.a.resize((size_t)(c.rt.n_tok * D));
    for (auto& x : c.a) {
        const float v = rndn();
        x = a_bf16 ? f2bf(v) : f2h(v);
    }
    return c;
}

// ============================================================================= verification suites
struct Stats {
    double worst_h_max = 0, worst_y_max = 0, worst_p_max = 0;
    double worst_h_rms = 0, worst_y_rms = 0, worst_p_rms = 0;
    double worst_dot_i8_h = 0, worst_dot_i8_y = 0;
    long n_cases = 0, n_rows = 0;
    bool i8_active = false;
};

static bool check_strict(const char* tag, const Case& c, const DevRun& a, const DevRun& b, const std::vector<uint16_t>& h0,
                         const std::vector<uint16_t>& y0, const std::vector<uint16_t>& h1, Stats* st) {
    const Err eh = cmp(a.h, h0, c, c.W, false), ey = cmp(a.y, y0, c, c.D, true);
    const Err ep = cmp(b.y, y0, c, c.D, true), er = cmp(b.h, h1, c, c.W, false);
    const double tol = 1.0 / 256.0, toly = 1.0 / 128.0;
    const bool ok = !eh.nbad && !ey.nbad && !ep.nbad && !er.nbad && !eh.zbad && !ey.zbad && !ep.zbad && !er.zbad &&
                    (eh.e <= eh.m * tol) && (ey.e <= ey.m * toly) && (ep.e <= ep.m * toly) && (er.e <= er.m * tol);
    if (!ok) {
        char s[320];
        std::snprintf(s, sizeof s,
                      "%s: h %.3g / %.3g, y(ref h) %.3g / %.3g, pair y %.3g / %.3g, rot h %.3g / %.3g, "
                      "zbad %ld, nbad %ld",
                      tag, eh.e, eh.m, ey.e, ey.m, ep.e, ep.m, er.e, er.m,
                      eh.zbad + ey.zbad + ep.zbad + er.zbad, eh.nbad + ey.nbad + ep.nbad + er.nbad);
        fail(s);
    }
    if (eh.m > 0) st->worst_h_max = std::max(st->worst_h_max, eh.e / eh.m);
    if (ey.m > 0) st->worst_y_max = std::max(st->worst_y_max, ey.e / ey.m);
    if (ep.m > 0) st->worst_p_max = std::max(st->worst_p_max, ep.e / ep.m);
    return ok;
}

static bool check_rel_rms(const char* tag, const Case& c, const DevRun& a, const DevRun& b, const std::vector<uint16_t>& h0,
                          const std::vector<uint16_t>& y0, const std::vector<uint16_t>& h1,
                          const DevRun* f16_a, const DevRun* f16_b, Stats* st) {
    const Err eh = cmp(a.h, h0, c, c.W, false), ey = cmp(a.y, y0, c, c.D, true);
    const Err ep = cmp(b.y, y0, c, c.D, true), er = cmp(b.h, h1, c, c.W, false);
    const double tol_dn = 2.5e-2, tol_gu = 3.5e-2;
    bool ok = !eh.nbad && !ey.nbad && !ep.nbad && !er.nbad && !eh.zbad && !ey.zbad && !ep.zbad && !er.zbad &&
              eh.rel_rms() < tol_gu && ey.rel_rms() < tol_dn && ep.rel_rms() < tol_gu && er.rel_rms() < tol_gu;
    double fh_rms = 0, fy_rms = 0, fp_rms = 0;
    if (f16_a && f16_b) {
        const Err fh = cmp(a.h, f16_a->h, c, c.W, false);
        const Err fy = cmp(a.y, f16_a->y, c, c.D, true);
        const Err fp = cmp(b.y, f16_b->y, c, c.D, true);
        const Err fr = cmp(b.h, f16_b->h, c, c.W, false);
        fh_rms = fh.rel_rms();
        fy_rms = fy.rel_rms();
        fp_rms = fp.rel_rms();
        ok &= !fh.nbad && !fy.nbad && !fp.nbad && !fr.nbad &&
              fh_rms < tol_gu && fy_rms < tol_dn && fp_rms < tol_gu && fr.rel_rms() < tol_gu;
    }
    if (!ok) {
        char s[360];
        std::snprintf(s, sizeof s,
                      "%s: rel_rms h %.3g, y(ref h) %.3g, pair y %.3g, rot h %.3g "
                      "(vs f16: h %.3g y %.3g pair %.3g), zbad %ld, nbad %ld",
                      tag, eh.rel_rms(), ey.rel_rms(), ep.rel_rms(), er.rel_rms(),
                      fh_rms, fy_rms, fp_rms,
                      eh.zbad + ey.zbad + ep.zbad + er.zbad, eh.nbad + ey.nbad + ep.nbad + er.nbad);
        fail(s);
    }
    st->worst_h_rms = std::max(st->worst_h_rms, eh.rel_rms());
    st->worst_y_rms = std::max(st->worst_y_rms, ey.rel_rms());
    st->worst_p_rms = std::max(st->worst_p_rms, ep.rel_rms());
    return ok;
}

static void run_case(const char* name, Case c, bool strict, const char* mode_label, Stats* st,
                     const char* form_override = nullptr, bool chain = false) {
    char s[256];
    ++st->n_cases;
    st->n_rows += c.rt.T;
    std::vector<uint16_t> h0, y0, h1, y1;
    c.h_rot = 0;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail(std::string(name) + ": the reference refused"); return; }
    c.h_rot = 1;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || y1 != y0) {
        fail(std::string(name) + ": the reference h_rot pair mismatch");
        return;
    }
    if (form_override) set_env_opt("KTQI_MOE_FORM", form_override);
    c.h_rot = 0;
    const DevRun a = run_dev(c, false, false, &h0, chain);
    if (a.rc != RAD_OK) {
        if (form_override) set_env_opt("KTQI_MOE_FORM", nullptr);
        std::snprintf(s, sizeof s, "%s [%s]: device launch rc %d", name, mode_label, a.rc);
        fail(s);
        return;
    }
    c.h_rot = 1;
    const DevRun b = run_dev(c, false, false, nullptr, chain);
    if (form_override) set_env_opt("KTQI_MOE_FORM", nullptr);
    if (b.rc != RAD_OK) {
        std::snprintf(s, sizeof s, "%s [%s]: device h_rot launch rc %d", name, mode_label, b.rc);
        fail(s);
        return;
    }
    std::snprintf(s, sizeof s, "%s [%s]", name, mode_label);
    if (strict) check_strict(s, c, a, b, h0, y0, h1, st);
    else check_rel_rms(s, c, a, b, h0, y0, h1, nullptr, nullptr, st);
}

static void test_values_suite(bool strict, const char* mode_label) {
    Stats st;
    const int rates[] = {32, 40, 48, 56, 64, 72, 80, 96, 66, 8, 122};
    char nm[128];
    for (int m : rates) {
        std::snprintf(nm, sizeof nm, "A m%d tok1", m);  run_case(nm, make_case(m, 128, 256, 4, 2, 1, 0), strict, mode_label, &st);
        std::snprintf(nm, sizeof nm, "A m%d tok3", m);  run_case(nm, make_case(m, 128, 256, 9, 2, 3, 0, 2, 1, 40, 1, false), strict, mode_label, &st);
        std::snprintf(nm, sizeof nm, "A m%d tok16", m); run_case(nm, make_case(m, 256, 256, 9, 8, 16, 0, 1, 0, 16, 2), strict, mode_label, &st);
        std::snprintf(nm, sizeof nm, "A m%d tok17", m); run_case(nm, make_case(m, 256, 256, 9, 8, 17, 0, 1, 3, 16, 2), strict, mode_label, &st);
    }
    run_case("A k4 e64 k8 tok100", make_case(64, 128, 384, 64, 8, 100, 0, 1, 0, 8, 5), strict, mode_label, &st);
    run_case("A k4 e64 k8 tok100 sparse", make_case(64, 128, 384, 64, 8, 100, 0, 5, 7, 8, 5), strict, mode_label, &st);
    run_case("A k2.5 e4 k1 tok700", make_case(40, 128, 128, 4, 1, 700, 0, 1, 0, 0, 0, false), strict, mode_label, &st);
    run_case("A k3 e9 k2 tok300", make_case(48, 384, 256, 9, 2, 300, 0, 2, 5, 30, 9), strict, mode_label, &st);
    run_case("A k4 e1 k1 tok5", make_case(64, 128, 128, 1, 1, 5, 0), strict, mode_label, &st);
    {   // Every slot dropped: total_units == 0.
        Case c = make_case(64, 128, 128, 4, 2, 4, 0, 1, 0, 256, 0);
        run_case("A all dropped", c, strict, mode_label, &st);
    }
    for (int m : {64, 40, 122}) {   // gelu_tanh and clamped limit cases.
        Case c = make_case(m, 128, 256, 4, 2, 1, 0);
        c.glu = "gelu_tanh";
        std::snprintf(nm, sizeof nm, "A m%d tok1 gelu_tanh", m);
        run_case(nm, c, strict, mode_label, &st);
        c = make_case(m, 256, 256, 9, 8, 17, 0, 1, 3, 16, 2);
        c.glu = "gelu_tanh";
        c.has_limit = 1;
        c.limit = 2.0;
        std::snprintf(nm, sizeof nm, "A m%d tok17 gelu_tanh lim2", m);
        run_case(nm, c, strict, mode_label, &st);
    }
    for (int m : {32, 40, 64, 122}) {   // Ungated relu2 (moe_ktq_up).
        std::snprintf(nm, sizeof nm, "A up m%d tok1 bf16", m);
        run_case(nm, make_case(m, 128, 256, 4, 2, 1, 0, 1, 0, 0, 0, true, true), strict, mode_label, &st);
        std::snprintf(nm, sizeof nm, "A up m%d tok3 f16 W384", m);
        run_case(nm, make_case(m, 384, 256, 9, 2, 3, 0, 2, 1, 32, 1, false, true), strict, mode_label, &st);
        std::snprintf(nm, sizeof nm, "A up m%d tok17 bf16 W384", m);
        run_case(nm, make_case(m, 384, 256, 9, 4, 17, 0, 1, 3, 16, 2, true, true), strict, mode_label, &st);
    }
    // Width-sharded Hy4 / Ling geometries (W_moe = 768 and W_moe = 384, D = 512).
    run_case("A W768 D512 k16 tok2", make_case(48, 768, 512, 16, 16, 2, 0, 1, 0, 0, 0), strict, mode_label, &st, nullptr, true);
    run_case("A W768 D512 k16 tok8", make_case(64, 768, 512, 16, 16, 8, 0, 1, 0, 0, 0), strict, mode_label, &st, nullptr, true);
    run_case("A W384 D512 k8 tok2", make_case(56, 384, 512, 16, 8, 2, 0, 1, 0, 0, 0), strict, mode_label, &st, nullptr, true);
    run_case("A W384 D512 k8 tok16", make_case(64, 384, 512, 16, 8, 16, 0, 1, 0, 0, 0), strict, mode_label, &st, nullptr, true);
    if (strict) {
        std::printf("A values [%s]: %ld cases, %ld sorted rows; max |err| / max |ref|: h %.3g, y(ref h) %.3g, "
                    "pair y %.3g (bounds: h 1/256 = 0.0039, y 1/128 = 0.0078)\n",
                    mode_label, st.n_cases, st.n_rows, st.worst_h_max, st.worst_y_max, st.worst_p_max);
    } else {
        std::printf("A values [%s]: %ld cases, %ld sorted rows; worst rel_rms: h %.3g, y(ref h) %.3g, "
                    "pair y %.3g (bounds: down < 2.5e-2, gu/pair < 3.5e-2)\n",
                    mode_label, st.n_cases, st.n_rows, st.worst_h_rms, st.worst_y_rms, st.worst_p_rms);
    }
}

static void test_edge_cases_suite(bool strict, const char* mode_label) {
    Stats st;
    // T = 1 (single token, single slot), with r4dchain enabled.
    run_case("E T1 chain", make_custom_case(64, 128, 256, {0, 0, 1, 0}, 0, 0, {}, 0, true, false, 0.0, nullptr),
             strict, mode_label, &st, nullptr, true);
    // max_units == T (full-active singletons: 16 experts x 1 row each, T = 16), with r4dchain.
    {
        std::vector<int> ones(16, 1);
        run_case("E max_units==T singletons chain",
                 make_custom_case(48, 128, 256, ones, 0, 0, {}, 0, true, false, 2.0, nullptr),
                 strict, mode_label, &st, nullptr, true);
    }
    // total_units == 0 (all slots dropped, T = 8), with r4dchain.
    run_case("E total_units==0 chain",
             make_custom_case(64, 128, 256, {0, 0, 0, 0}, 0, 8, {}, 0, true, false, 0.0, nullptr),
             strict, mode_label, &st, nullptr, true);
    // Both leading (off[0] > 0) and trailing (off[ne] < T) unowned rows + hole, with r4dchain.
    run_case("E off0>0 offN<T hole chain",
             make_custom_case(40, 128, 256, {2, 0, 3, 2}, 2, 3, {2}, 0, true, false, 2.0, "gelu_tanh"),
             strict, mode_label, &st, nullptr, true);
    // kDotRows boundary: nrows = 1, 2, 3, 4, 5, 16, 17, 0 in one pass (T = 52 <= 64), decode and prefill, with chain.
    {
        const std::vector<int> lens = {1, 2, 3, 4, 5, 16, 17, 0};
        Case c_gu = make_custom_case(56, 128, 256, lens, 2, 2, {4, 6}, 0, true, false, 2.0, nullptr);
        run_case("E nrows 1..5,16,17 gu decode chain", c_gu, strict, mode_label, &st, "decode", true);
        run_case("E nrows 1..5,16,17 gu prefill chain", c_gu, strict, mode_label, &st, "prefill", true);
        Case c_up = make_custom_case(64, 256, 256, lens, 2, 2, {4, 6}, 0, false, true, 0.0, nullptr);
        run_case("E nrows 1..5,16,17 up decode chain", c_up, strict, mode_label, &st, "decode", true);
        run_case("E nrows 1..5,16,17 up prefill chain", c_up, strict, mode_label, &st, "prefill", true);
    }
    // Extended nrows boundaries: 15 (non-multiple-of-16 decode), 64 (full MT=4 down/up prefill), 65 (64 + 1 tail).
    {
        const std::vector<int> lens = {15, 64, 65, 2, 0};
        Case c_gu = make_custom_case(56, 128, 256, lens, 2, 3, {1, 2}, 0, true, false, 2.0, nullptr);
        run_case("E nrows 15,64,65 gu decode", c_gu, strict, mode_label, &st, "decode", false);
        run_case("E nrows 15,64,65 gu prefill", c_gu, strict, mode_label, &st, "prefill", false);
        Case c_up = make_custom_case(64, 256, 256, lens, 2, 3, {1, 2}, 0, false, true, 0.0, nullptr);
        run_case("E nrows 15,64,65 up decode", c_up, strict, mode_label, &st, "decode", false);
        run_case("E nrows 15,64,65 up prefill", c_up, strict, mode_label, &st, "prefill", false);
    }
    // Multi-expert scan C > 1 (n_expert = 256 and 512) with sparse active experts, off[0] > 0, and off[ne] < T.
    {
        std::vector<int> l256(256, 0);
        l256[0] = 2; l256[17] = 1; l256[127] = 3; l256[128] = 5; l256[255] = 2;
        Case c256 = make_custom_case(64, 128, 256, l256, 2, 3, {127}, 0, true, false, 0.0, nullptr);
        run_case("E ne256 sparse decode", c256, strict, mode_label, &st, "decode", true);
        run_case("E ne256 sparse prefill", c256, strict, mode_label, &st, "prefill", true);

        std::vector<int> l512(512, 0);
        l512[1] = 1; l512[128] = 2; l512[255] = 4; l512[384] = 3; l512[511] = 17;
        Case c512_gu = make_custom_case(48, 128, 256, l512, 3, 4, {255, 511}, 0, true, false, 2.0, nullptr);
        run_case("E ne512 sparse gu decode", c512_gu, strict, mode_label, &st, "decode", true);
        run_case("E ne512 sparse gu prefill", c512_gu, strict, mode_label, &st, "prefill", true);
        Case c512_up = make_custom_case(40, 128, 256, l512, 3, 4, {255, 511}, 0, true, true, 0.0, nullptr);
        run_case("E ne512 sparse up decode", c512_up, strict, mode_label, &st, "decode", true);
    }
    // r4dchain ceiling: M = 64 (<= KTQI_CHAIN_MAX_M) vs M = 65 (> KTQI_CHAIN_MAX_M) with top_k = 2 and chain = true.
    {
        run_case("E M64 k2 chain", make_case(64, 128, 256, 8, 2, 64, 0, 1, 2, 16, 2), strict, mode_label, &st, nullptr, true);
        run_case("E M65 k2 chain", make_case(48, 128, 256, 8, 2, 65, 0, 1, 2, 16, 2), strict, mode_label, &st, nullptr, true);
        run_case("E up M64 k2 chain", make_case(64, 128, 256, 8, 2, 64, 0, 1, 2, 16, 2, true, true), strict, mode_label, &st, nullptr, true);
        run_case("E up M65 k2 chain", make_case(48, 128, 256, 8, 2, 65, 0, 1, 2, 16, 2, true, true), strict, mode_label, &st, nullptr, true);
    }
    // kRbFlush = 8 boundary: K = 1024 (nkb = 8) and K = 2560, N = 3072 (nkb = 20).
    {
        run_case("E K1024 gu nkb8", make_case(64, 128, 1024, 4, 2, 3, 0, 1, 1, 16, 1), strict, mode_label, &st);
        run_case("E K1024 dn nkb8 prefill", make_case(40, 1024, 128, 4, 2, 17, 0, 1, 1, 16, 1), strict, mode_label, &st);
        run_case("E K2560 N3072 dec", make_case(64, 1536, 2560, 2, 1, 3, 0, 1, 0, 0, 0), strict, mode_label, &st);
        run_case("E K2560 N3072 pre", make_custom_case(48, 1536, 2560, {9, 8}, 0, 0, {}), strict, mode_label, &st);
    }
    // Duplicate expert slots and out-of-range sorted[r] >= M * top_k clamping.
    {
        Case cd = make_custom_case(64, 128, 256, {4, 2}, 1, 1, {}, 0, true, false, 0.0, nullptr);
        cd.rt.n_tok = 4;
        cd.rt.top_k = 2;
        cd.a.resize((size_t)(cd.rt.n_tok * cd.D));
        for (auto& x : cd.a) x = f2bf(rndn());
        cd.rt.sorted = {0, 0, 0, 2, 2, 5, 5, 7};
        run_case("E duplicate slots", cd, strict, mode_label, &st, nullptr, true);

        Case co_dev = make_case(64, 128, 256, 2, 2, 3, 0, 1, 0, 0, 0);
        co_dev.rt.off = {0, 4, 6};
        co_dev.rt.sorted = {6, 100, 0x7FFFFFFF, 2, 7, 1};
        Case co_ref = co_dev;
        const int32_t clamped_slot = (int32_t)((co_ref.rt.n_tok - 1) * co_ref.rt.top_k);
        for (int32_t& s : co_ref.rt.sorted)
            if (s >= co_ref.rt.n_tok * co_ref.rt.top_k) s = clamped_slot;
        std::vector<uint16_t> h0, y0, h1, y1;
        co_ref.h_rot = 0;
        if (ref_pair(co_ref, false, false, &h0, &y0) != RAD_OK) { fail("E oob sorted ref0"); }
        else {
            co_ref.h_rot = 1;
            if (ref_pair(co_ref, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail("E oob sorted ref1"); }
            else {
                co_dev.h_rot = 0;
                const DevRun da = run_dev(co_dev, false, false, &h0, true);
                co_dev.h_rot = 1;
                const DevRun db = run_dev(co_dev, false, false, nullptr, true);
                if (da.rc != RAD_OK || db.rc != RAD_OK) {
                    fail("E oob sorted device launch");
                } else {
                    char tag[64];
                    std::snprintf(tag, sizeof tag, "E oob sorted clamp [%s]", mode_label);
                    if (strict) check_strict(tag, co_ref, da, db, h0, y0, h1, &st);
                    else check_rel_rms(tag, co_ref, da, db, h0, y0, h1, nullptr, nullptr, &st);
                    ++st.n_cases;
                    st.n_rows += co_ref.rt.T;
                }
            }
        }
    }
    // Rate sweep across all 64 rates m = 2..128 step 2.
    char nm[64];
    for (int m = 2; m <= 128; m += 2) {
        std::snprintf(nm, sizeof nm, "E rate m%d", m);
        run_case(nm, make_case(m, 128, 256, 4, 2, 3, 0, 1, 1, 16, 1), strict, mode_label, &st, nullptr, true);
    }
    if (strict) {
        std::printf("E edge + rate sweep [%s]: %ld cases (T=1, max_units==T, total_units==0, off[0]>0 & off[N]<T, "
                    "nrows 1..5/16/17, r4dchain, m=2..128 step 2); max rel %.3g\n",
                    mode_label, st.n_cases, std::max({st.worst_h_max, st.worst_y_max, st.worst_p_max}));
    } else {
        std::printf("E edge + rate sweep [%s]: %ld cases; worst rel_rms h %.3g y %.3g pair %.3g\n",
                    mode_label, st.n_cases, st.worst_h_rms, st.worst_y_rms, st.worst_p_rms);
    }
}

static void test_invariants_suite(bool strict, const char* mode_label) {
    long n = 0;
    double worst_form_h = 0, worst_form_y = 0;
    for (int m : {64, 40, 8, 112}) {
        for (int ntok : {3, 40}) {
            for (bool ungated : {false, true}) {
                Case c = make_case(m, ungated ? 384 : 256, 256, 9, 4, ntok, 0, 1, 2, 24, 2, true, ungated);
                char s[192];
                const char* fix_form = ntok <= 16 ? "decode" : "prefill";
                const char* alt_form = ntok <= 16 ? "prefill" : "decode";
                set_env_opt("KTQI_MOE_FORM", fix_form);
                const DevRun base = run_dev(c, false, false);
                if (base.rc != RAD_OK) { set_env_opt("KTQI_MOE_FORM", nullptr); fail("B: launch"); continue; }
                const DevRun again = run_dev(c, false, false);
                const DevRun st = run_dev(c, true, false), oc = run_dev(c, false, true);
                c.h_rot = 1;
                const DevRun hr = run_dev(c, false, false);
                c.h_rot = 0;
                set_env_opt("KTQI_MOE_FORM", alt_form);
                const DevRun of = run_dev(c, false, false);
                set_env_opt("KTQI_MOE_FORM", nullptr);
                bool form_ok = of.rc == RAD_OK;
                if (strict) {
                    form_ok &= of.h == base.h && of.y == base.y;
                } else {
                    const Err fh = cmp(of.h, base.h, c, c.W, false);
                    const Err fy = cmp(of.y, base.y, c, c.D, true);
                    worst_form_h = std::max(worst_form_h, fh.rel_rms());
                    worst_form_y = std::max(worst_form_y, fy.rel_rms());
                    form_ok &= !fh.nbad && !fy.nbad && !fh.zbad && !fy.zbad &&
                               fh.rel_rms() < 4e-3 && fy.rel_rms() < 4e-3;
                }
                struct { const char* what; bool ok; } chk[] = {
                    { "repeated launch", again.h == base.h && again.y == base.y },
                    { "stacked tables == pointer tables", st.rc == RAD_OK && st.h == base.h && st.y == base.y },
                    { "one class == two classes", oc.rc == RAD_OK && oc.h == base.h && oc.y == base.y },
                    { "h_rot 1 pair y == h_rot 0 pair y", hr.rc == RAD_OK && hr.y == base.y && hr.h != base.h },
                    { strict ? "decode == prefill (bit-exact)" : "decode vs prefill (< 4e-3)", form_ok },
                };
                for (auto& k : chk) {
                    ++n;
                    if (!k.ok) {
                        std::snprintf(s, sizeof s, "B [%s] %s m%d tok%d: %s", mode_label, ungated ? "up" : "gu", m, ntok, k.what);
                        fail(s);
                    }
                }
            }
        }
    }
    if (strict) {
        std::printf("B invariants [%s] (bit-exact): %ld checks over 4 rates x {3, 40} tokens x {gu, up}\n", mode_label, n);
    } else {
        std::printf("B invariants [%s]: %ld checks (per-mode bit-exact; decode vs prefill worst rel_rms h %.3g, y %.3g)\n",
                    mode_label, n, worst_form_h, worst_form_y);
    }
}

// The int8 prefill form's wider units (ktqi_moe_rw_i8: gate_up 4 tiles a unit from a pass of 32 rows an expert on average)
// against ktqi_moe_rw_for's (KTQI_MOE_I8_WIDE=0): bit for bit -- a row's sums do not depend on the unit it lands in.
static void test_i8_wide_units() {
    const char* env_mode_raw = std::getenv("KTQI_MOE_MODE");
    const std::string keep = env_mode_raw ? env_mode_raw : "";
    set_env_opt("KTQI_MOE_MODE", "i8");
    long n = 0;
    for (int m : {48, 64, 80, 40, 104}) {
        for (bool ungated : {false, true}) {
            for (int ntok : {120, 301}) {   // 480 / 1204 rows over 9 experts: runs of ~50 / ~130 rows
                const Case c = make_case(m, ungated ? 384 : 256, 256, 9, 4, ntok, 1, 1, 2, 24, 2, true, ungated);
                set_env_opt("KTQI_MOE_FORM", "prefill");
                const DevRun wide = run_dev(c, false, false);
                set_env_opt("KTQI_MOE_I8_WIDE", "0");
                const DevRun narrow = run_dev(c, false, false);
                set_env_opt("KTQI_MOE_I8_WIDE", nullptr);
                set_env_opt("KTQI_MOE_FORM", nullptr);
                ++n;
                if (wide.rc != RAD_OK || narrow.rc != RAD_OK || wide.h != narrow.h || wide.y != narrow.y) {
                    char s[160];
                    std::snprintf(s, sizeof s, "W [i8] %s m%d tok%d: wide units != ktqi_moe_rw_for's units", ungated ? "up" : "gu", m, ntok);
                    fail(s);
                }
            }
        }
    }
    set_env_opt("KTQI_MOE_MODE", keep.empty() ? nullptr : keep.c_str());
    std::printf("W int8 prefill units [i8] (bit-exact): %ld checks over 5 rates x {120, 301} tokens x {gu, up}\n", n);
}

// Multi-mode cross-check: runs each case across f16, auto (unset), dot, and i8 once per CPU reference.
static void test_multimode_suite() {
    Stats st[3]; // 0: auto, 1: dot, 2: i8
    const char* mode_envs[3] = { nullptr, "dot", "i8" };
    const char* mode_names[3] = { "auto", "dot", "i8" };
    bool i8_differs_from_f16 = false;

    auto check_multi = [&](const char* name, Case c, const char* form_override, bool chain, bool tight_dot_i8) {
        std::vector<uint16_t> h0, y0, h1, y1;
        c.h_rot = 0;
        if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail(std::string(name) + ": ref failed"); return; }
        c.h_rot = 1;
        if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail(std::string(name) + ": ref h_rot"); return; }

        if (form_override) set_env_opt("KTQI_MOE_FORM", form_override);
        set_env_opt("KTQI_MOE_MODE", "f16");
        c.h_rot = 0;
        const DevRun f16_a = run_dev(c, false, false, &h0, chain);
        c.h_rot = 1;
        const DevRun f16_b = run_dev(c, false, false, nullptr, chain);

        DevRun m_a[3], m_b[3];
        for (int mi = 0; mi < 3; ++mi) {
            set_env_opt("KTQI_MOE_MODE", mode_envs[mi]);
            c.h_rot = 0;
            m_a[mi] = run_dev(c, false, false, &h0, chain);
            c.h_rot = 1;
            m_b[mi] = run_dev(c, false, false, nullptr, chain);
        }
        set_env_opt("KTQI_MOE_MODE", nullptr);
        if (form_override) set_env_opt("KTQI_MOE_FORM", nullptr);

        if (f16_a.rc != RAD_OK || f16_b.rc != RAD_OK) {
            fail(std::string(name) + " [f16]: launch failed");
            return;
        }
        if (m_a[2].h != f16_a.h || m_a[2].y != f16_a.y || m_b[2].y != f16_b.y) i8_differs_from_f16 = true;

        for (int mi = 0; mi < 3; ++mi) {
            ++st[mi].n_cases;
            st[mi].n_rows += c.rt.T;
            if (m_a[mi].rc != RAD_OK || m_b[mi].rc != RAD_OK) {
                char s[192];
                std::snprintf(s, sizeof s, "%s [%s]: launch failed", name, mode_names[mi]);
                fail(s);
                continue;
            }
            char s[192];
            std::snprintf(s, sizeof s, "%s [%s]", name, mode_names[mi]);
            check_rel_rms(s, c, m_a[mi], m_b[mi], h0, y0, h1, &f16_a, &f16_b, &st[mi]);
        }

        // Cross-check dot vs i8 on identical quantized rows (all runs <= 2).
        if (tight_dot_i8 && m_a[1].rc == RAD_OK && m_a[2].rc == RAD_OK && m_b[1].rc == RAD_OK && m_b[2].rc == RAD_OK) {
            const Err dh = cmp(m_a[1].h, m_a[2].h, c, c.W, false);
            const Err dy = cmp(m_a[1].y, m_a[2].y, c, c.D, true);
            const Err dp = cmp(m_b[1].y, m_b[2].y, c, c.D, true);
            st[1].worst_dot_i8_h = std::max(st[1].worst_dot_i8_h, dh.rel_rms());
            st[1].worst_dot_i8_y = std::max(st[1].worst_dot_i8_y, std::max(dy.rel_rms(), dp.rel_rms()));
            const double h_lim = i8_differs_from_f16 ? 1.5e-3 : 3.5e-2;
            const double y_lim = i8_differs_from_f16 ? 4.0e-3 : 3.5e-2;
            const double p_lim = i8_differs_from_f16 ? 8.0e-3 : 3.5e-2;
            if (dh.nbad || dy.nbad || dp.nbad || dh.rel_rms() >= h_lim || dy.rel_rms() >= y_lim || dp.rel_rms() >= p_lim) {
                char s[256];
                std::snprintf(s, sizeof s,
                              "%s [dot vs i8]: rel_rms h %.3g (lim %.3g), y %.3g (lim %.3g), pair %.3g (lim %.3g)",
                              name, dh.rel_rms(), h_lim, dy.rel_rms(), y_lim, dp.rel_rms(), p_lim);
                fail(s);
            }
        }
        // Cross-check auto vs i8 when auto routes to an a8g128 path (same quantization).
        const bool auto_uses_a8 = (c.rt.T <= (int64_t)KTQI_MOE_DOT_ROWS * c.rt.n_expert) ||
                                  (c.W >= 1024 ? c.rt.T >= 512 : c.rt.T >= 128);
        if (auto_uses_a8 && i8_differs_from_f16 && m_a[0].rc == RAD_OK && m_a[2].rc == RAD_OK &&
            m_b[0].rc == RAD_OK && m_b[2].rc == RAD_OK) {
            const Err ah = cmp(m_a[0].h, m_a[2].h, c, c.W, false);
            const Err ay = cmp(m_a[0].y, m_a[2].y, c, c.D, true);
            const Err ap = cmp(m_b[0].y, m_b[2].y, c, c.D, true);
            if (ah.nbad || ay.nbad || ap.nbad || ah.rel_rms() >= 1.5e-3 ||
                ay.rel_rms() >= 4.0e-3 || ap.rel_rms() >= 8.0e-3) {
                char s[256];
                std::snprintf(s, sizeof s, "%s [auto vs i8]: rel_rms h %.3g, y %.3g, pair %.3g",
                              name, ah.rel_rms(), ay.rel_rms(), ap.rel_rms());
                fail(s);
            }
        }
    };

    // Probe a 16-row case first so i8_differs_from_f16 is known before small dot-vs-i8 checks.
    check_multi("M probe tok16", make_case(64, 128, 256, 4, 2, 16, 0), "prefill", false, false);
    // Exercise auto->dot/a8 (W>=1024, T<=64) and auto->i8 (W<1024, m%16==0, T>=128) tight checks.
    check_multi("M auto dot W1024 T4", make_case(64, 1024, 256, 4, 2, 2, 0), "decode", true, true);
    check_multi("M auto i8 W128 T128", make_case(64, 128, 256, 8, 4, 32, 0), "prefill", true, false);
    // Width-sharded Hy4 / Ling geometries (W_moe = 768 and W_moe = 384, D = 512) across decode and T=128.
    check_multi("M W768 D512 k16 tok2", make_case(48, 768, 512, 16, 16, 2, 0), "decode", true, false);
    check_multi("M W768 D512 k16 tok8", make_case(64, 768, 512, 16, 16, 8, 0), "prefill", true, false);
    check_multi("M W384 D512 k8 tok2", make_case(56, 384, 512, 16, 8, 2, 0), "decode", true, false);
    check_multi("M W384 D512 k8 tok16", make_case(64, 384, 512, 16, 8, 16, 0), "prefill", true, false);

    // Rate coverage across decode (<= kDotRows) and prefill (> kDotRows).
    for (int m : {32, 40, 48, 56, 64, 72, 80, 96, 128, 8, 122}) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "M m%d tok2", m);
        check_multi(nm, make_case(m, 128, 256, 4, 2, 2, 0, 1, 1, 16, 1), "decode", true, true);
        std::snprintf(nm, sizeof nm, "M m%d tok17", m);
        check_multi(nm, make_case(m, 128, 256, 4, 2, 17, 0, 1, 2, 16, 1), "prefill", true, false);
    }

    // Activations, limits, input dtypes, and ungated moe_ktq_up.
    {
        Case cg = make_case(48, 128, 256, 4, 2, 2, 0);
        cg.glu = "gelu_tanh";
        cg.has_limit = 1;
        cg.limit = 2.0;
        check_multi("M gelu_tanh lim2", cg, "decode", true, true);
        check_multi("M up bf16 tok2", make_case(64, 256, 256, 6, 2, 2, 0, 1, 1, 16, 1, true, true), "decode", true, true);
        check_multi("M up f16 tok17", make_case(40, 256, 256, 6, 2, 17, 0, 1, 1, 16, 1, false, true), "prefill", true, false);
    }

    // All boundary edge cases.
    check_multi("M T1 chain", make_custom_case(64, 128, 256, {0, 0, 1, 0}, 0, 0, {}), nullptr, true, true);
    check_multi("M max_units==T chain",
                make_custom_case(48, 128, 256, std::vector<int>(16, 1), 0, 0, {}, 0, true, false, 2.0, nullptr),
                nullptr, true, true);
    check_multi("M total_units==0 chain", make_custom_case(64, 128, 256, {0, 0, 0, 0}, 0, 8, {}), nullptr, true, true);
    check_multi("M off0>0 offN<T chain", make_custom_case(40, 128, 256, {2, 0, 3, 2}, 2, 3, {2}), nullptr, true, false);
    {
        const std::vector<int> lens = {1, 2, 3, 4, 5, 16, 17, 0};
        Case cb = make_custom_case(56, 128, 256, lens, 2, 2, {4, 6}, 0, true, false, 2.0, nullptr);
        check_multi("M nrows 1..5,16,17 decode", cb, "decode", true, false);
        check_multi("M nrows 1..5,16,17 prefill", cb, "prefill", true, false);
    }

    for (int mi = 0; mi < 3; ++mi) {
        std::printf("M multi [%s]: %ld cases, %ld rows; worst rel_rms h %.3g y %.3g pair %.3g\n",
                    mode_names[mi], st[mi].n_cases, st[mi].n_rows,
                    st[mi].worst_h_rms, st[mi].worst_y_rms, st[mi].worst_p_rms);
    }
    std::printf("M dot vs i8: i8_active=%d, worst rel_rms h %.3g, y %.3g\n",
                i8_differs_from_f16 ? 1 : 0, st[1].worst_dot_i8_h, st[1].worst_dot_i8_y);

    // Rate sweep m=2..128 step 2 across auto, dot, and i8.
    Stats sweep[3];
    for (int m = 2; m <= 128; m += 2) {
        Case c = make_case(m, 128, 256, 4, 2, 3, 0, 1, 1, 16, 1);
        std::vector<uint16_t> h0, y0, h1, y1;
        c.h_rot = 0;
        if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("M rate sweep: ref0 failed"); continue; }
        c.h_rot = 1;
        if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail("M rate sweep: ref1 failed"); continue; }
        for (int mi = 0; mi < 3; ++mi) {
            set_env_opt("KTQI_MOE_MODE", mode_envs[mi]);
            c.h_rot = 0;
            const DevRun da = run_dev(c, false, false, &h0, true);
            c.h_rot = 1;
            const DevRun db = run_dev(c, false, false, nullptr, true);
            ++sweep[mi].n_cases;
            sweep[mi].n_rows += c.rt.T;
            if (da.rc != RAD_OK || db.rc != RAD_OK) {
                char s[128];
                std::snprintf(s, sizeof s, "M %s rate m%d: launch rc=%d/%d", mode_names[mi], m, da.rc, db.rc);
                fail(s);
                continue;
            }
            char nm[64];
            std::snprintf(nm, sizeof nm, "M %s rate m%d", mode_names[mi], m);
            check_rel_rms(nm, c, da, db, h0, y0, h1, nullptr, nullptr, &sweep[mi]);
        }
    }
    set_env_opt("KTQI_MOE_MODE", nullptr);
    for (int mi = 0; mi < 3; ++mi) {
        std::printf("M %s rate sweep m=2..128: %ld cases; worst rel_rms h %.3g y %.3g pair %.3g\n",
                    mode_names[mi], sweep[mi].n_cases,
                    sweep[mi].worst_h_rms, sweep[mi].worst_y_rms, sweep[mi].worst_p_rms);
    }

    // Per-mode invariants for auto, dot, i8.
    for (int mi = 0; mi < 3; ++mi) {
        set_env_opt("KTQI_MOE_MODE", mode_envs[mi]);
        test_invariants_suite(false, mode_names[mi]);
    }

    // Regression cases evaluated independently per mode (without assuming auto picks i8 over f16).
    {
        Stats rs[3];
        auto check_modes_indep = [&](const char* name, Case c, const char* form_override, bool chain) {
            std::vector<uint16_t> h0, y0, h1, y1;
            c.h_rot = 0;
            if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail(std::string(name) + ": ref failed"); return; }
            c.h_rot = 1;
            if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail(std::string(name) + ": ref h_rot"); return; }
            if (form_override) set_env_opt("KTQI_MOE_FORM", form_override);
            for (int mi = 0; mi < 3; ++mi) {
                set_env_opt("KTQI_MOE_MODE", mode_envs[mi]);
                c.h_rot = 0;
                const DevRun da = run_dev(c, false, false, &h0, chain);
                c.h_rot = 1;
                const DevRun db = run_dev(c, false, false, nullptr, chain);
                ++rs[mi].n_cases;
                rs[mi].n_rows += c.rt.T;
                if (da.rc != RAD_OK || db.rc != RAD_OK) {
                    char s[192];
                    std::snprintf(s, sizeof s, "%s [%s]: launch failed rc=%d/%d", name, mode_names[mi], da.rc, db.rc);
                    fail(s);
                    continue;
                }
                char s[192];
                std::snprintf(s, sizeof s, "%s [%s]", name, mode_names[mi]);
                check_rel_rms(s, c, da, db, h0, y0, h1, nullptr, nullptr, &rs[mi]);
            }
            set_env_opt("KTQI_MOE_MODE", nullptr);
            if (form_override) set_env_opt("KTQI_MOE_FORM", nullptr);
        };

        // 1. kRbFlush = 8 boundary (K = 1024 nkb = 8, K = 2560 N = 3072 nkb = 20).
        check_modes_indep("R K1024 gu nkb8", make_case(64, 128, 1024, 4, 2, 3, 0, 1, 1, 16, 1), nullptr, true);
        check_modes_indep("R K1024 dn nkb8 prefill", make_case(40, 1024, 128, 4, 2, 17, 0, 1, 1, 16, 1), nullptr, true);
        check_modes_indep("R K2560 N3072 dec", make_case(64, 1536, 2560, 2, 1, 3, 0, 1, 0, 0, 0), nullptr, true);
        check_modes_indep("R K2560 N3072 pre", make_custom_case(48, 1536, 2560, {9, 8}, 0, 0, {}), nullptr, true);

        // 2. Multi-expert scan C > 1 (n_expert = 256 and 512) with off[0] > 0 and off[ne] < T.
        {
            std::vector<int> l256(256, 0);
            l256[0] = 2; l256[17] = 1; l256[127] = 3; l256[128] = 5; l256[255] = 2;
            Case c256 = make_custom_case(64, 128, 256, l256, 2, 3, {127}, 0, true, false, 0.0, nullptr);
            check_modes_indep("R ne256 sparse dec", c256, "decode", true);
            check_modes_indep("R ne256 sparse pre", c256, "prefill", true);

            std::vector<int> l512(512, 0);
            l512[1] = 1; l512[128] = 2; l512[255] = 4; l512[384] = 3; l512[511] = 17;
            Case c512_gu = make_custom_case(48, 128, 256, l512, 3, 4, {255, 511}, 0, true, false, 2.0, nullptr);
            check_modes_indep("R ne512 sparse gu dec", c512_gu, "decode", true);
            check_modes_indep("R ne512 sparse gu pre", c512_gu, "prefill", true);
            Case c512_up = make_custom_case(40, 128, 256, l512, 3, 4, {255, 511}, 0, true, true, 0.0, nullptr);
            check_modes_indep("R ne512 sparse up dec", c512_up, "decode", true);
        }

        // 3. r4dchain ceiling M = 64 vs M = 65 with top_k = 2 and chain = true.
        check_modes_indep("R M64 k2 chain", make_case(64, 128, 256, 8, 2, 64, 0, 1, 2, 16, 2), nullptr, true);
        check_modes_indep("R M65 k2 chain", make_case(48, 128, 256, 8, 2, 65, 0, 1, 2, 16, 2), nullptr, true);

        // 4. Extended nrows boundaries: 15, 64, 65 (down/up prefill rw = 64 full tile and 64 + 1 dot_run tail).
        {
            const std::vector<int> lens = {15, 64, 65, 2, 0};
            Case c_gu = make_custom_case(56, 128, 256, lens, 2, 3, {1, 2}, 0, true, false, 2.0, nullptr);
            check_modes_indep("R nrows 15,64,65 gu dec", c_gu, "decode", false);
            check_modes_indep("R nrows 15,64,65 gu pre", c_gu, "prefill", false);
            Case c_up = make_custom_case(64, 256, 256, lens, 2, 3, {1, 2}, 0, false, true, 0.0, nullptr);
            check_modes_indep("R nrows 15,64,65 up dec", c_up, "decode", false);
            check_modes_indep("R nrows 15,64,65 up pre", c_up, "prefill", false);
        }

        // 5a. Duplicate expert slots and out-of-range sorted[r] >= M * top_k clamping.
        {
            Case cd = make_custom_case(64, 128, 256, {4, 2}, 1, 1, {}, 0, true, false, 0.0, nullptr);
            cd.rt.n_tok = 4;
            cd.rt.top_k = 2;
            cd.a.resize((size_t)(cd.rt.n_tok * cd.D));
            for (auto& x : cd.a) x = f2bf(rndn());
            cd.rt.sorted = {0, 0, 0, 2, 2, 5, 5, 7};
            check_modes_indep("R duplicate slots", cd, nullptr, true);

            Case co_dev = make_case(64, 128, 256, 2, 2, 3, 0, 1, 0, 0, 0);
            co_dev.rt.off = {0, 4, 6};
            co_dev.rt.sorted = {6, 100, 0x7FFFFFFF, 2, 7, 1};
            Case co_ref = co_dev;
            const int32_t clamped_slot = (int32_t)((co_ref.rt.n_tok - 1) * co_ref.rt.top_k);
            for (int32_t& s : co_ref.rt.sorted)
                if (s >= co_ref.rt.n_tok * co_ref.rt.top_k) s = clamped_slot;
            std::vector<uint16_t> h0, y0, h1, y1;
            co_ref.h_rot = 0;
            if (ref_pair(co_ref, false, false, &h0, &y0) != RAD_OK) { fail("R oob sorted ref0"); }
            else {
                co_ref.h_rot = 1;
                if (ref_pair(co_ref, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail("R oob sorted ref1"); }
                else {
                    for (int mi = 0; mi < 3; ++mi) {
                        set_env_opt("KTQI_MOE_MODE", mode_envs[mi]);
                        co_dev.h_rot = 0;
                        const DevRun da = run_dev(co_dev, false, false, &h0, true);
                        co_dev.h_rot = 1;
                        const DevRun db = run_dev(co_dev, false, false, nullptr, true);
                        ++rs[mi].n_cases;
                        rs[mi].n_rows += co_ref.rt.T;
                        if (da.rc != RAD_OK || db.rc != RAD_OK) {
                            fail(std::string("R oob sorted launch [") + mode_names[mi] + "]");
                        } else {
                            char tag[64];
                            std::snprintf(tag, sizeof tag, "R oob sorted [%s]", mode_names[mi]);
                            check_rel_rms(tag, co_ref, da, db, h0, y0, h1, nullptr, nullptr, &rs[mi]);
                        }
                    }
                    set_env_opt("KTQI_MOE_MODE", nullptr);
                }
            }
        }

        // 5b. Invalid and case-mismatched KTQI_MOE_MODE fallback to auto.
        {
            Stats fb;
            Case cf = make_case(64, 128, 256, 4, 2, 4, 0, 1, 1, 16, 1);
            set_env_opt("KTQI_MOE_MODE", "bogus");
            run_case("R mode bogus fallback", cf, false, "bogus->auto", &fb, nullptr, true);
            set_env_opt("KTQI_MOE_MODE", "F16");
            run_case("R mode F16 case-mismatch fallback", cf, false, "F16->auto", &fb, nullptr, true);
            set_env_opt("KTQI_MOE_MODE", nullptr);
        }

        for (int mi = 0; mi < 3; ++mi) {
            std::printf("R regression [%s]: %ld cases, %ld rows; worst rel_rms h %.3g y %.3g pair %.3g\n",
                        mode_names[mi], rs[mi].n_cases, rs[mi].n_rows,
                        rs[mi].worst_h_rms, rs[mi].worst_y_rms, rs[mi].worst_p_rms);
        }
    }
    set_env_opt("KTQI_MOE_MODE", nullptr);
}

// Qwen4-35B-A3B shape verification: W_moe in {512, 256, 128}, K = 2048, n_exp = 256, top_k = 8,
// fractional rates 4.5 (72), 5.25 (84), 5.75 (92), rows in {1, 8, 24, 64}, K-split, chain=0 vs chain=1
// bit-exact parity, and opt-in KTQI_MOE_H_A8=1 fused epilogue bit-exact parity.
static void test_qwen4_suite() {
    Stats st;
    long n_chain = 0, n_ks = 0, n_ha8 = 0;

    auto check_q4 = [&](const char* name, int m, int64_t W, int64_t D, int64_t ne, int64_t k, int64_t ntok,
                        bool check_ref, bool check_ks) {
        RNG = 0x44040000ull ^ (uint64_t)(m * 131 + W * 17 + ntok * 31 + ne);
        Case c = make_case(m, W, D, ne, k, ntok, 1, 1, 2, 16, 2);

        set_env_opt("KTQI_MOE_MODE", nullptr);
        set_env_opt("KTQI_MOE_FORM", nullptr);
        set_env_opt("KTQI_MOE_KSN", nullptr);
        set_env_opt("KTQI_MOE_H_A8", nullptr);

        const DevRun c0 = run_dev(c, false, false, nullptr, false);
        const DevRun c1 = run_dev(c, false, false, nullptr, true);
        if (c0.rc != RAD_OK || c1.rc != RAD_OK) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: auto launch rc=%d/%d", name, c0.rc, c1.rc);
            fail(s);
            return;
        }
        ++n_chain;
        if (c0.h != c1.h || c0.y != c1.y) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: chain=0 vs chain=1 mismatch", name);
            fail(s);
        }
        ++st.n_cases;
        st.n_rows += c.rt.T;

        if (check_ks) {
            const DevRun rep = run_dev(c, false, false, nullptr, true);
            set_env_opt("KTQI_MOE_KSN", "1");
            const DevRun k1 = run_dev(c, false, false, nullptr, true);
            set_env_opt("KTQI_MOE_KSN", nullptr);
            ++n_ks;
            if (rep.rc != RAD_OK || k1.rc != RAD_OK) {
                char s[192];
                std::snprintf(s, sizeof s, "%s: KS check launch rc=%d/%d", name, rep.rc, k1.rc);
                fail(s);
            } else {
                if (rep.h != c1.h || rep.y != c1.y) {
                    char s[192];
                    std::snprintf(s, sizeof s, "%s: KS repeated launch non-deterministic", name);
                    fail(s);
                }
                const Err kh = cmp(c1.h, k1.h, c, c.W, false);
                const Err ky = cmp(c1.y, k1.y, c, c.D, true);
                if (kh.nbad || ky.nbad || kh.zbad || ky.zbad || kh.rel_rms() >= 1.5e-3 || ky.rel_rms() >= 4.0e-3) {
                    char s[224];
                    std::snprintf(s, sizeof s, "%s: KS vs ksn=1 rel_rms h %.3g y %.3g", name, kh.rel_rms(), ky.rel_rms());
                    fail(s);
                }
            }
        }

        if (check_ref) {
            std::vector<uint16_t> h0, y0, h1, y1;
            Case cr = c;
            cr.h_rot = 0;
            if (ref_pair(cr, false, false, &h0, &y0) != RAD_OK) { fail(std::string(name) + ": ref0 failed"); return; }
            cr.h_rot = 1;
            if (ref_pair(cr, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail(std::string(name) + ": ref1 failed"); return; }
            c.h_rot = 0;
            const DevRun a0 = run_dev(c, false, false, &h0, true);
            if (a0.rc != RAD_OK) { fail(std::string(name) + ": h_rot=0 launch failed"); return; }
            check_rel_rms(name, c, a0, c1, h0, y0, h1, nullptr, nullptr, &st);
        } else {
            set_env_opt("KTQI_MOE_MODE", "f16");
            const DevRun f1 = run_dev(c, false, false, nullptr, true);
            set_env_opt("KTQI_MOE_MODE", nullptr);
            if (f1.rc != RAD_OK) { fail(std::string(name) + ": f16 baseline failed"); return; }
            const Err fh = cmp(c1.h, f1.h, c, c.W, false);
            const Err fy = cmp(c1.y, f1.y, c, c.D, true);
            st.worst_h_rms = std::max(st.worst_h_rms, fh.rel_rms());
            st.worst_p_rms = std::max(st.worst_p_rms, fy.rel_rms());
            if (fh.nbad || fy.nbad || fh.zbad || fy.zbad || fh.rel_rms() >= 3.5e-2 || fy.rel_rms() >= 3.5e-2) {
                char s[224];
                std::snprintf(s, sizeof s, "%s [auto vs f16]: rel_rms h %.3g pair y %.3g", name, fh.rel_rms(), fy.rel_rms());
                fail(s);
            }
        }
    };

    // Qwen4 TP1 (W=512), TP2 (W=256), TP4 (W=128), K=2048, 256e/top8 across fractional rates & rows 1,8,24,64.
    check_q4("Q4 TP1 W512 m72(4.5) tok1",  72, 512, 2048, 256, 8,  1, true,  true);
    check_q4("Q4 TP2 W256 m84(5.25) tok1", 84, 256, 2048, 256, 8,  1, true,  true);
    check_q4("Q4 TP4 W128 m92(5.75) tok1", 92, 128, 2048, 256, 8,  1, true,  true);
    check_q4("Q4 TP2 W256 m72(4.5) tok8",  72, 256, 2048, 256, 8,  8, true,  false);
    check_q4("Q4 TP4 W128 m84(5.25) tok24",84, 128, 2048, 256, 8, 24, true,  false);
    check_q4("Q4 TP4 W128 m92(5.75) tok64",92, 128, 2048, 256, 8, 64, true,  false);
    check_q4("Q4 TP1 W512 m84(5.25) tok24",84, 512, 2048, 256, 8, 24, false, false);
    check_q4("Q4 TP2 W256 m92(5.75) tok64",92, 256, 2048, 256, 8, 64, false, false);
    check_q4("Q4 TP1 W512 m72(4.5) tok64", 72, 512, 2048, 256, 8, 64, false, false);

    // Fused gate_up/up h_rot=1 -> INT8 epilogue (KTQI_MOE_H_A8=1) bit-exact pair y parity vs unfused I8.
    auto check_ha8 = [&](const char* name, Case c, const char* mode_str, const char* form_str, bool chain) {
        c.h_rot = 1;
        set_env_opt("KTQI_MOE_MODE", mode_str);
        set_env_opt("KTQI_MOE_FORM", form_str);
        set_env_opt("KTQI_MOE_H_A8", "0");
        const DevRun ref_i8 = run_dev(c, false, false, nullptr, chain);
        set_env_opt("KTQI_MOE_H_A8", "1");
        const DevRun fused = run_dev(c, false, false, nullptr, chain);
        const DevRun fused_c0 = chain ? run_dev(c, false, false, nullptr, false) : fused;
        set_env_opt("KTQI_MOE_H_A8", nullptr);
        set_env_opt("KTQI_MOE_FORM", nullptr);
        set_env_opt("KTQI_MOE_MODE", nullptr);
        ++n_ha8;
        if (ref_i8.rc != RAD_OK || fused.rc != RAD_OK || fused_c0.rc != RAD_OK) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: h_a8 launch rc=%d/%d/%d", name, ref_i8.rc, fused.rc, fused_c0.rc);
            fail(s);
            return;
        }
        if (fused.y != ref_i8.y) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: KTQI_MOE_H_A8=1 pair y != unfused I8 pair y", name);
            fail(s);
        }
        if (chain && fused.y != fused_c0.y) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: KTQI_MOE_H_A8=1 chain=0 vs chain=1 mismatch", name);
            fail(s);
        }
    };
    check_ha8("Q4 h_a8 gu W512 K2048 m72 dec", make_case(72, 512, 2048, 16, 4,  4, 1, 1, 2, 16, 2), "i8", "decode", true);
    check_ha8("Q4 h_a8 gu W256 K2048 m84 pre", make_case(84, 256, 2048, 16, 4, 20, 1, 1, 2, 16, 2), "i8", "prefill", true);
    check_ha8("Q4 h_a8 gu W128 K2048 m92 pre", make_case(92, 128, 2048, 16, 4, 20, 1, 1, 2, 16, 2), "i8", "prefill", false);
    check_ha8("Q4 h_a8 up W384 K256 m64 pre",  make_case(64, 384,  256,  8, 4, 20, 1, 1, 2, 16, 2, true, true), "i8", "prefill", true);
    check_ha8("Q4 h_a8 auto->i8 W256 m72 T128",make_case(72, 256,  256,  8, 4, 32, 1, 1, 2, 16, 2), nullptr, "prefill", true);

    std::printf("Q Qwen4 suite: %ld cases (%ld rows), %ld chain=0==chain=1, %ld KS checks, %ld h_a8 bit-exact checks; "
                "worst rel_rms h %.3g pair %.3g\n",
                st.n_cases, st.n_rows, n_chain, n_ks, n_ha8, st.worst_h_rms, st.worst_p_rms);
}

static void test_refusals() {
    Case c = make_case(64, 128, 128, 4, 2, 3, 1);
    Arena ar;
    const int64_t T = c.rt.T;
    void* dx = ar.get(c.a.size() * 2);
    void* dh = ar.get((size_t)(T * c.W) * 2);
    HostOp hg;
    const RadTensor tx = mat_t(dx, RAD_BF16, c.rt.n_tok, c.D), th = mat_t(dh, RAD_F16, T, c.W);
    build_op(c, KTQI_MOE_GATE_UP, false, false, tx, th, &hg);
    DevOp g;
    if (build_dev(c, KTQI_MOE_GATE_UP, false, false, tx, th, ar, &g, hg) != RAD_OK || launch(PI.gu, g) != RAD_OK) {
        fail("C: the base case");
        return;
    }
    int n = 0;
    auto expect = [&](const char* what, DevOp q, int want) {
        ++n;
        const int rc = launch(PI.gu, q);
        if (rc != want) {
            char s[160];
            std::snprintf(s, sizeof s, "C: %s: rc %d, want %d", what, rc, want);
            fail(s);
        }
    };
    { DevOp q = g; q.p[7] = RAD_INT("h_rot", 3); expect("h_rot 3", q, RAD_E_INVAL); }
    { DevOp q = g; q.p[6] = RAD_STR("codebook", "mul1"); expect("codebook mul1", q, RAD_E_DTYPE); }
    { DevOp q = g; q.p[5] = RAD_STR("dtype", "ktqk4"); expect("dtype ktqk4", q, RAD_E_DTYPE); }
    { DevOp q = g; q.p[8] = RAD_INT("a_rot", 1); expect("a_rot 1", q, RAD_E_INVAL); }
    { DevOp q = g; q.t[KTQI_GU_DN_SUH].data = nullptr; expect("h_rot without dn_suh", q, RAD_E_INVAL); }
    { DevOp q = g; q.t[KTQI_GU_SVH_ODD].data = nullptr; expect("odd tables partly absent", q, RAD_E_INVAL); }
    { DevOp q = g; q.t[KTQI_GU_RECORD].dtype = RAD_U32; expect("a record not in the stored form", q, RAD_E_DTYPE); }
    { DevOp q = g; q.t[KTQI_GU_H].shape[1] = 256; expect("h width", q, RAD_E_SHAPE); }
    { DevOp q = g; q.scratch_bytes = 64; expect("scratch too small", q, RAD_E_SCRATCH); }
    { DevOp q = g; q.t[KTQI_GU_A].dtype = RAD_F32; expect("a f32", q, RAD_E_DTYPE); }
    { DevOp q = g; q.p.push_back(RAD_STR("glu", "gelu")); expect("glu gelu", q, RAD_E_DTYPE); }
    {
        void* dy = ar.get((size_t)(T * c.D) * 2);
        HostOp hd;
        const RadTensor ty = mat_t(dy, RAD_BF16, T, c.D);
        build_op(c, KTQI_MOE_DOWN, false, false, th, ty, &hd);
        DevOp d;
        if (build_dev(c, KTQI_MOE_DOWN, false, false, th, ty, ar, &d, hd) != RAD_OK) {
            fail("C: down base build");
        } else {
            DevOp q = d;
            q.p.push_back(RAD_STR("glu", "silu"));
            ++n;
            const int rc = launch(PI.dn, q);
            if (rc != RAD_E_INVAL) {
                char s[160];
                std::snprintf(s, sizeof s, "C: down glu: rc %d, want %d", rc, RAD_E_INVAL);
                fail(s);
            }
        }
    }
    {
        Case cu = make_case(64, 384, 256, 4, 2, 3, 1, 1, 0, 0, 0, true, true);
        void* dux = ar.get(cu.a.size() * 2);
        void* duh = ar.get((size_t)(cu.rt.T * cu.W) * 2);
        HostOp hu;
        const RadTensor tux = mat_t(dux, RAD_BF16, cu.rt.n_tok, cu.D), tuh = mat_t(duh, RAD_F16, cu.rt.T, cu.W);
        build_op(cu, KTQI_MOE_UP, false, false, tux, tuh, &hu);
        DevOp u;
        if (build_dev(cu, KTQI_MOE_UP, false, false, tux, tuh, ar, &u, hu) != RAD_OK || launch(PI.up, u) != RAD_OK) {
            fail("C: up base build/launch");
        } else {
            auto expect_up = [&](const char* what, DevOp q, int want) {
                ++n;
                const int rc = launch(PI.up, q);
                if (rc != want) {
                    char s[160];
                    std::snprintf(s, sizeof s, "C up %s: rc %d, want %d", what, rc, want);
                    fail(s);
                }
            };
            { DevOp q = u; q.p.back() = RAD_STR("act", "silu"); expect_up("act silu", q, RAD_E_DTYPE); }
            { DevOp q = u; q.t[KTQI_UP_DN_SUH].data = nullptr; expect_up("h_rot without dn_suh", q, RAD_E_INVAL); }
            { DevOp q = u; q.t[KTQI_UP_H].shape[1] = 256; expect_up("h width", q, RAD_E_SHAPE); }
        }
    }
    {   // Scratch-mismatch refusal: f16 h_rot=1 down scratch (0 region bytes) launched under i8.
        const char* prev_mode = std::getenv("KTQI_MOE_MODE");
        const std::string saved_mode = prev_mode ? prev_mode : "";
        set_env_opt("KTQI_MOE_MODE", "f16");
        void* dy = ar.get((size_t)(T * c.D) * 2);
        HostOp hd;
        const RadTensor ty = mat_t(dy, RAD_BF16, T, c.D);
        build_op(c, KTQI_MOE_DOWN, false, false, th, ty, &hd);
        DevOp d_f16;
        if (build_dev(c, KTQI_MOE_DOWN, false, false, th, ty, ar, &d_f16, hd) != RAD_OK) {
            fail("C: down scratch-mismatch build");
        } else {
            set_env_opt("KTQI_MOE_MODE", "i8");
            ++n;
            const int rc = launch(PI.dn, d_f16);
            if (rc != RAD_E_SCRATCH) {
                char s[160];
                std::snprintf(s, sizeof s, "C: f16 h_rot=1 scratch under i8: rc %d, want %d", rc, RAD_E_SCRATCH);
                fail(s);
            }
        }
        set_env_opt("KTQI_MOE_MODE", saved_mode.empty() ? nullptr : saved_mode.c_str());
    }
    {   // max_units > 65535 refusal -> RAD_E_UNSUPPORTED.
        Arena big_ar;
        const int64_t big_T = 65536, big_N = 128, big_K = 128, big_ne = 65536;
        const char rate4[] = "4", cbmad[] = "mad";
        DevOp big;
        big.p = {
            RAD_INT("M", big_T), RAD_INT("N", big_N), RAD_INT("K", big_K),
            RAD_INT("n_expert", big_ne), RAD_INT("top_k", 1),
            RAD_STR("dtype", rate4), RAD_STR("codebook", cbmad), RAD_INT("h_rot", 0),
        };
        RadEncoding enc_big{};
        RadLayout Lrec{};
        const int64_t rwords = ktqi_row_words(big_K, 64);
        std::vector<uint32_t> dummy_rec((size_t)((big_N / 16) * rwords), 0);
        RadTensor pl_rec = mat_t(dummy_rec.data(), RAD_U32, big_N / 16, rwords);
        int sel = KTQI_PLANE_RECORD;
        if (ktqi_encoding_make(64, KTQI_CB_MAD, 0, big_N, big_K, &enc_big) != RAD_OK ||
            PI.dn->layout(big.p.data(), (int)big.p.size(), KTQI_DN_RECORD, &enc_big, &sel, &pl_rec, 1, &Lrec) != RAD_OK) {
            fail("C: max_units>65535 layout");
        } else {
            void* ptrs = big_ar.get((size_t)big_ne * sizeof(void*));
            big.t.assign(KTQI_DN_N_OPD, RadTensor{});
            big.t[KTQI_DN_H] = mat_t(big_ar.get((size_t)(big_T * big_K) * 2), RAD_F16, big_T, big_K);
            big.t[KTQI_DN_Y] = mat_t(big_ar.get((size_t)(big_T * big_N) * 2), RAD_BF16, big_T, big_N);
            big.t[KTQI_DN_SORTED] = vec_t(big_ar.get((size_t)big_T * 4), RAD_I32, big_T);
            big.t[KTQI_DN_OFFSET] = vec_t(big_ar.get((size_t)(big_ne + 1) * 4), RAD_I32, big_ne + 1);

            RadTensor trec{};
            trec.dtype = Lrec.dtype; trec.rank = 3;
            trec.shape[0] = big_ne; trec.shape[1] = big_N / 16; trec.shape[2] = rwords;
            trec.stride[0] = 0; trec.stride[1] = rwords; trec.stride[2] = 1;
            trec.data = ptrs;
            big.t[KTQI_DN_RECORD] = trec;

            RadTensor tvec{};
            tvec.dtype = RAD_F16; tvec.rank = 2;
            tvec.shape[0] = big_ne; tvec.shape[1] = big_K;
            tvec.stride[0] = 0; tvec.stride[1] = 1;
            tvec.data = ptrs;
            big.t[KTQI_DN_SUH] = tvec;
            big.t[KTQI_DN_SVH] = tvec;

            RadArgs ba{};
            ba.p = big.p.data();
            ba.n_p = (int)big.p.size();
            big.scratch_bytes = PI.dn->scratch(&ba);
            if (big.scratch_bytes < 0) {
                fail("C: max_units>65535 scratch");
            } else {
                big.scratch = big_ar.get((size_t)big.scratch_bytes);
                ++n;
                const int rc = launch(PI.dn, big);
                if (rc != RAD_E_UNSUPPORTED) {
                    char s[160];
                    std::snprintf(s, sizeof s, "C: max_units>65535: rc %d, want %d", rc, RAD_E_UNSUPPORTED);
                    fail(s);
                }
            }
        }
    }
    // Width-sharded container encodings (W_all = 1536, D = 512) launched at TP2 (W = 768) and TP4 (W = 384)
    // plus layout/unrelayout checks and width-sharded refusals.
    {
        for (int64_t wrank : {768, 384}) {
            Case cw = make_case(48, wrank, 512, 8, 4, 3, 0, 1, 0, 0, 0);
            std::vector<uint16_t> h0, y0, h1, y1;
            cw.h_rot = 0;
            if (ref_pair(cw, false, false, &h0, &y0) != RAD_OK) { fail("C width-shard ref0"); continue; }
            cw.h_rot = 1;
            if (ref_pair(cw, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail("C width-shard ref1"); continue; }
            cw.h_rot = 0;
            const DevRun da = run_dev(cw, false, false, &h0, true, 1536);
            cw.h_rot = 1;
            const DevRun db = run_dev(cw, false, false, nullptr, true, 1536);
            if (da.rc != RAD_OK || db.rc != RAD_OK) {
                char s[160];
                std::snprintf(s, sizeof s, "C width-shard W%lld launch: rc=%d/%d", (long long)wrank, da.rc, db.rc);
                fail(s);
            } else {
                Stats ws;
                char tag[64];
                std::snprintf(tag, sizeof tag, "C width-shard W%lld (W_all=1536)", (long long)wrank);
                check_rel_rms(tag, cw, da, db, h0, y0, h1, nullptr, nullptr, &ws);
            }
        }
        RadEncoding enc_gu_all{}, enc_dn_all{}, enc_bad_er{};
        if (ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * 1536, 512, &enc_gu_all) == RAD_OK &&
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 512, 1536, &enc_dn_all) == RAD_OK &&
            ktqi_encoding_make(48, KTQI_CB_MAD, 1, 2 * 1568, 512, &enc_bad_er) == RAD_OK) {
            const char r3[] = "3", r4[] = "4", cbm[] = "mad";
            std::vector<RadParam> pgu = {
                RAD_INT("M", 2), RAD_INT("N", 2 * 768), RAD_INT("K", 512),
                RAD_INT("n_expert", 8), RAD_INT("top_k", 4), RAD_STR("dtype", r3),
                RAD_STR("codebook", cbm), RAD_INT("h_rot", 1), RAD_INT("a_rot", 0),
            };
            std::vector<RadParam> pdn = {
                RAD_INT("M", 2), RAD_INT("N", 512), RAD_INT("K", 768),
                RAD_INT("n_expert", 8), RAD_INT("top_k", 4), RAD_STR("dtype", r4),
                RAD_STR("codebook", cbm), RAD_INT("h_rot", 1),
            };
            RadLayout L{};
            int sel = KTQI_PLANE_RECORD;
            RadTensor pl_bad = mat_t(nullptr, RAD_U32, (2 * 768) / 16, ktqi_row_words(512, 48));
            ++n;
            if (PI.gu->layout(pgu.data(), (int)pgu.size(), KTQI_GU_RECORD, &enc_bad_er, &sel, &pl_bad, 1, &L) != RAD_E_SHAPE)
                fail("C width-shard: er % 128 != 0 not refused");
            RadTensor pl_unsharded_suh = mat_t(nullptr, RAD_F16, 1, 1536);
            sel = KTQI_PLANE_SUH;
            ++n;
            if (PI.dn->layout(pdn.data(), (int)pdn.size(), KTQI_DN_SUH, &enc_dn_all, &sel, &pl_unsharded_suh, 1, &L) != RAD_E_SHAPE)
                fail("C width-shard: unsharded dn suh shape not refused");
            ++n;
            if (PI.gu->layout(pgu.data(), (int)pgu.size(), KTQI_GU_DN_SUH, &enc_dn_all, &sel, &pl_unsharded_suh, 1, &L) != RAD_E_SHAPE)
                fail("C width-shard: unsharded dn_suh shape not refused");
            pgu[1] = RAD_INT("N", 2 * 1664);
            RadTensor pl_big_y = mat_t(nullptr, RAD_F16, 1, 1664);
            ++n;
            if (PI.gu->layout(pgu.data(), (int)pgu.size(), KTQI_GU_DN_SUH, &enc_dn_all, &sel, &pl_big_y, 1, &L) != RAD_E_SHAPE)
                fail("C width-shard: g.y_cols > ec not refused");
        }
    }
    HIPCHECK(hipDeviceSynchronize());
    std::printf("C refusals: %d\n", n);
}

// ============================================================================= --bench (bench_moe)
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
static double time_us(F&& f, int iters) {
    {   // Warm up for 30 ms so device clocks stabilize.
        const double t0 = now_us();
        do {
            for (int i = 0; i < 4; ++i) f();
            HIPCHECK(hipDeviceSynchronize());
        } while (now_us() - t0 < 30000.0);
    }
    double best = 1e30;
    for (int rep = 0; rep < 7; ++rep) {
        const double t0 = now_us();
        for (int i = 0; i < iters; ++i) f();
        HIPCHECK(hipDeviceSynchronize());
        best = std::min(best, (now_us() - t0) / iters);
    }
    return best;
}

struct BenchShape {
    const char* name;
    int m_gu, m_dn;
    int64_t W, D, ne, k;
    int h_rot;
    double limit;
};

struct BenchWeights {
    std::vector<RadTensor> gu_tabs;
    std::vector<RadTensor> dn_tabs;
    std::vector<RadParam> gu_p;
    std::vector<RadParam> dn_p;
    char rate_gu[16]{};
    char rate_dn[16]{};
    char cbn[8]{"mad"};
};

static bool build_bench_weights(const BenchShape& sh, Arena& war, BenchWeights* bw) {
    ktqi_rate_str(sh.m_gu, bw->rate_gu);
    ktqi_rate_str(sh.m_dn, bw->rate_dn);
    const int n_class = 2;

    bw->gu_p = {
        RAD_INT("M", 1), RAD_INT("N", 2 * sh.W), RAD_INT("K", sh.D), RAD_INT("n_expert", sh.ne),
        RAD_INT("top_k", sh.k), RAD_STR("dtype", bw->rate_gu), RAD_STR("codebook", bw->cbn),
        RAD_INT("h_rot", sh.h_rot), RAD_INT("a_rot", 0),
    };
    if (sh.limit > 0.0) bw->gu_p.push_back(RAD_F64("limit", sh.limit));

    bw->dn_p = {
        RAD_INT("M", 1), RAD_INT("N", sh.D), RAD_INT("K", sh.W), RAD_INT("n_expert", sh.ne),
        RAD_INT("top_k", sh.k), RAD_STR("dtype", bw->rate_dn), RAD_STR("codebook", bw->cbn),
        RAD_INT("h_rot", sh.h_rot),
    };

    RadEncoding enc_gu, enc_dn;
    if (ktqi_encoding_make(sh.m_gu, KTQI_CB_MAD, 1, 2 * sh.W, sh.D, &enc_gu) != RAD_OK ||
        ktqi_encoding_make(sh.m_dn, KTQI_CB_MAD, 0, sh.D, sh.W, &enc_dn) != RAD_OK)
        return false;

    const float gs = 12.f / std::sqrt((float)sh.D), ds = 12.f / std::sqrt((float)sh.W);
    std::vector<Expert> gu((size_t)sh.ne), dn((size_t)sh.ne);
    for (int64_t e = 0; e < sh.ne; ++e) {
        gu[(size_t)e] = make_expert(sh.m_gu, 2 * sh.W, sh.D, true, gs);
        dn[(size_t)e] = make_expert(sh.m_dn, sh.D, sh.W, false, ds);
    }

    auto upload_op_tabs = [&](int op, const std::vector<RadParam>& pa, std::vector<RadTensor>* out_tabs) -> bool {
        const bool gate_up = op == KTQI_MOE_GATE_UP;
        const RadKernelInfo* row = gate_up ? PI.gu : PI.dn;
        const KtqiMoePos* at = ktqi_moe_positions(op);
        const int64_t N = gate_up ? 2 * sh.W : sh.D, K = gate_up ? sh.D : sh.W;
        const int m = gate_up ? sh.m_gu : sh.m_dn;
        out_tabs->assign((size_t)at->n_opd, RadTensor{});
        for (int cl = 0; cl < n_class; ++cl) {
            for (int p = 0; p < KTQI_MP_N; ++p) {
                const int opd = at->plane[cl][p];
                if (opd < 0 || (p == KTQI_MP_DN_SUH && !sh.h_rot)) continue;
                const int64_t ent = ktqi_moe_class_entries(sh.ne, n_class, cl);
                const bool rec = p == KTQI_MP_RECORD;
                const RadEncoding* enc = (gate_up && p != KTQI_MP_DN_SUH) ? &enc_gu : &enc_dn;
                const int plane = rec ? KTQI_PLANE_RECORD : p == KTQI_MP_SVH ? KTQI_PLANE_SVH
                                  : p == KTQI_MP_SUH1 ? KTQI_PLANE_SUH1 : KTQI_PLANE_SUH;
                std::vector<void*> ptrs((size_t)ent);
                RadLayout L{};
                for (int64_t j = 0; j < ent; ++j) {
                    const int64_t e = j * n_class + cl;
                    const Expert& ex = (gate_up && p != KTQI_MP_DN_SUH) ? gu[(size_t)e] : dn[(size_t)e];
                    const void* src = rec ? (const void*)ex.rec.data()
                                          : p == KTQI_MP_SVH ? (const void*)ex.svh.data()
                                          : p == KTQI_MP_SUH1 ? (const void*)ex.suh1.data()
                                                               : (const void*)ex.suh.data();
                    const int64_t numel = rec ? 0
                                              : (int64_t)(p == KTQI_MP_SVH ? ex.svh.size()
                                                          : p == KTQI_MP_SUH1 ? ex.suh1.size() : ex.suh.size());
                    RadTensor pl = rec ? mat_t((void*)src, RAD_U32, N / 16, ktqi_row_words(K, m))
                                       : p == KTQI_MP_SVH ? mat_t((void*)src, RAD_F16, numel, 1)
                                                           : mat_t((void*)src, RAD_F16, 1, numel);
                    int sel = plane;
                    if (row->layout(pa.data(), (int)pa.size(), opd, enc, &sel, &pl, 1, &L) != RAD_OK) return false;
                    std::vector<char> buf((size_t)L.bytes);
                    if (row->relayout(pa.data(), (int)pa.size(), opd, enc, &sel, &pl, 1, buf.data(), L.bytes) != RAD_OK)
                        return false;
                    ptrs[(size_t)j] = war.up(buf.data(), buf.size());
                }
                RadTensor t{};
                t.dtype = L.dtype;
                t.rank = 1 + L.rank;
                t.shape[0] = ent;
                for (uint32_t r = 0; r < L.rank; ++r) t.shape[1 + r] = L.shape[r];
                for (int r = (int)L.rank, acc = 1; r >= 1; --r) { t.stride[r] = acc; acc *= (int)t.shape[r]; }
                t.data = war.up(ptrs.data(), ptrs.size() * sizeof(void*));
                t.stride[0] = 0;
                (*out_tabs)[(size_t)opd] = t;
            }
        }
        return true;
    };

    return upload_op_tabs(KTQI_MOE_GATE_UP, bw->gu_p, &bw->gu_tabs) &&
           upload_op_tabs(KTQI_MOE_DOWN, bw->dn_p, &bw->dn_tabs);
}

static std::vector<std::string> BENCH_SHAPES;   // --shapes: name substrings (empty: every shape)
static std::vector<int64_t> BENCH_TOKENS;       // --tokens (empty: the default lengths)
static int BENCH_RATE = 0;                       // --rate: m (16 K) for both projections (0: the shape's own)
static int BENCH_COLD = 1;                       // --cold: routings a timed loop cycles through (1: the same experts every launch)

static void bench_shape(const BenchShape& sh) {
    Arena war;
    BenchWeights bw;
    RNG = 0x5A17FACE00000001ull ^ (uint64_t)(sh.W * 131 + sh.D * 17 + sh.ne + sh.m_gu * 7 + sh.m_dn);
    if (!build_bench_weights(sh, war, &bw)) {
        std::printf("\n%s: weight layout/relayout failed\n", sh.name);
        return;
    }
    std::printf("\n%s | gu K%s dn K%s | E=%lld k=%lld [gu %lldx%lld, dn %lldx%lld] h_rot=%d limit=%.1f\n",
                sh.name, bw.rate_gu, bw.rate_dn, (long long)sh.ne, (long long)sh.k,
                (long long)(2 * sh.W), (long long)sh.D, (long long)sh.D, (long long)sh.W, sh.h_rot, sh.limit);
    std::printf("%4s %5s %4s | %8s %8s %8s %9s | %8s %8s %8s %9s\n",
                "M", "rows", "live",
                "ch0_gu", "ch0_dn", "ch0_pair", "ch0_tok/s",
                "ch1_gu", "ch1_dn", "ch1_pair", "ch1_tok/s");
    std::fflush(stdout);

    const KtqiMoePos* at_gu = ktqi_moe_positions(KTQI_MOE_GATE_UP);
    const KtqiMoePos* at_dn = ktqi_moe_positions(KTQI_MOE_DOWN);
    const std::vector<int64_t> toks = BENCH_TOKENS.empty() ? std::vector<int64_t>{1, 2, 4, 6, 8, 16, 64, 256, 2048} : BENCH_TOKENS;
    for (int64_t ntok : toks) {   // 2048: a prefill chunk (~128 rows an expert at top_k 8 of 128)
        RNG = 0x1234567ull + (uint64_t)ntok;
        const Routing rt = make_routing(ntok, sh.k, sh.ne, 1, 0, 0, 0);
        const int64_t T = rt.T;
        std::vector<Routing> rts;   // --cold: the other routings (same T: every token routes top_k rows)
        for (int c = 1; c < BENCH_COLD; ++c) rts.push_back(make_routing(ntok, sh.k, sh.ne, 1, 0, 0, 0));
        std::vector<uint16_t> a((size_t)(ntok * sh.D));
        for (auto& x : a) x = f2bf(rndn());

        Arena ar;
        void* dx = ar.up(a.data(), a.size() * 2);
        void* dh = ar.get((size_t)(T * sh.W) * 2);
        void* dy = ar.get((size_t)(T * sh.D) * 2);
        void* d_sorted = ar.up(rt.sorted.data(), (size_t)T * 4);
        void* d_off = ar.up(rt.off.data(), (size_t)(sh.ne + 1) * 4);
        const RadTensor tx = mat_t(dx, RAD_BF16, ntok, sh.D);
        const RadTensor th = mat_t(dh, RAD_F16, T, sh.W);
        const RadTensor ty = mat_t(dy, RAD_BF16, T, sh.D);
        const RadTensor ts = vec_t(d_sorted, RAD_I32, T);
        const RadTensor to = vec_t(d_off, RAD_I32, sh.ne + 1);

        DevOp g, d;
        g.t = bw.gu_tabs;
        g.p = bw.gu_p;
        g.p[0] = RAD_INT("M", ntok);
        g.t[(size_t)at_gu->x] = tx;
        g.t[(size_t)at_gu->y] = th;
        g.t[(size_t)at_gu->sorted] = ts;
        g.t[(size_t)at_gu->offset] = to;

        d.t = bw.dn_tabs;
        d.p = bw.dn_p;
        d.p[0] = RAD_INT("M", ntok);
        d.t[(size_t)at_dn->x] = th;
        d.t[(size_t)at_dn->y] = ty;
        d.t[(size_t)at_dn->sorted] = ts;
        d.t[(size_t)at_dn->offset] = to;

        RadArgs ag{}, ad{};
        ag.p = g.p.data(); ag.n_p = (int)g.p.size();
        ad.p = d.p.data(); ad.n_p = (int)d.p.size();
        g.scratch_bytes = PI.gu->scratch(&ag);
        d.scratch_bytes = PI.dn->scratch(&ad);
        if (g.scratch_bytes < 0 || d.scratch_bytes < 0) {
            std::printf("%4lld scratch failed\n", (long long)ntok);
            return;
        }
        g.scratch = ar.get((size_t)g.scratch_bytes);
        d.scratch = ar.get((size_t)d.scratch_bytes);

        int live = 0;
        for (int64_t e = 0; e < sh.ne; ++e) live += rt.off[(size_t)e + 1] > rt.off[(size_t)e];
        const int it = ntok <= 16 ? 200 : ntok <= 64 ? 60 : ntok <= 256 ? 30 : 6;

        std::vector<DevOp> gs{g}, ds{d};   // one op pair a routing; the timed loops cycle through them
        for (const Routing& r2 : rts) {
            DevOp g2 = g, d2 = d;
            const RadTensor ts2 = vec_t(ar.up(r2.sorted.data(), (size_t)T * 4), RAD_I32, T);
            const RadTensor to2 = vec_t(ar.up(r2.off.data(), (size_t)(sh.ne + 1) * 4), RAD_I32, sh.ne + 1);
            g2.t[(size_t)at_gu->sorted] = ts2; g2.t[(size_t)at_gu->offset] = to2;
            d2.t[(size_t)at_dn->sorted] = ts2; d2.t[(size_t)at_dn->offset] = to2;
            gs.push_back(g2); ds.push_back(d2);
        }
        size_t ci = 0;
        auto nxt = [&] { const size_t c = ci; ci = (ci + 1) % gs.size(); return c; };
        const double tg0 = time_us([&] { if (launch(PI.gu, gs[nxt()]) != RAD_OK) std::exit(3); }, it);
        const double td0 = time_us([&] { if (launch(PI.dn, ds[nxt()]) != RAD_OK) std::exit(3); }, it);
        const double tp0 = time_us([&] { const size_t c = nxt(); if (launch(PI.gu, gs[c]) != RAD_OK || launch(PI.dn, ds[c]) != RAD_OK) std::exit(3); }, it);

        if (ntok <= 64 && BENCH_COLD == 1) {
            DevOp g1 = g, d1 = d;
            g1.p.push_back(RAD_INT("chain", 1));
            d1.p.push_back(RAD_INT("chain", 1));
            const double tg1 = time_us([&] { if (launch(PI.gu, g1) != RAD_OK) std::exit(3); }, it);
            const double td1 = time_us([&] { if (launch(PI.dn, d1) != RAD_OK) std::exit(3); }, it);
            const double tp1 = time_us([&] { if (launch(PI.gu, g1) != RAD_OK || launch(PI.dn, d1) != RAD_OK) std::exit(3); }, it);
            char c1g[16], c1d[16], c1p[16], c1t[16];
            std::snprintf(c1g, sizeof c1g, "%.1f", tg1);
            std::snprintf(c1d, sizeof c1d, "%.1f", td1);
            std::snprintf(c1p, sizeof c1p, "%.1f", tp1);
            std::snprintf(c1t, sizeof c1t, "%.0f", ntok * 1e6 / tp1);
            std::printf("%4lld %5lld %4d | %8.1f %8.1f %8.1f %9.0f | %8s %8s %8s %9s\n",
                        (long long)ntok, (long long)T, live, tg0, td0, tp0, ntok * 1e6 / tp0, c1g, c1d, c1p, c1t);
        } else {   // chained timings: hot routing only (n/a with --cold)
            std::printf("%4lld %5lld %4d | %8.1f %8.1f %8.1f %9.0f | %8s %8s %8s %9s\n",
                        (long long)ntok, (long long)T, live, tg0, td0, tp0, ntok * 1e6 / tp0, "n/a", "n/a", "n/a", "n/a");
        }
        std::fflush(stdout);
    }
}

static void run_bench() {
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    const char* mode_env = std::getenv("KTQI_MOE_MODE");
    std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
    std::printf("KTQI_MOE_MODE: %s\n", (mode_env && *mode_env) ? mode_env : "<unset (plugin default)>");
    std::printf("r4dchain: ch0 = chain=0 (unchained), ch1 = chain=1 (r4dchain for M <= 64, n/a above 64)\n");
    std::printf("timing: warmup >= 30 ms, 7 reps x iters (M<=16: 200, M=64: 60, M=256: 30, M=2048: 6), min rep (us)\n");
    std::printf("routings cycled a timed loop: %d%s\n", BENCH_COLD, BENCH_COLD > 1 ? " (--cold)" : "");
    std::fflush(stdout);

    const BenchShape shapes[] = {
        { "Hy4-flash TP2 width-shard (gu K3.0 / dn K4.0)", 48, 64,  768,  512, 512, 16, 1, 10.0 },
        { "Hy4-flash TP4 width-shard (gu K3.0 / dn K4.0)", 48, 64,  384,  512, 512, 16, 1, 10.0 },
        { "Hy4-flash TP2 EP (gu K3.0 / dn K4.0)",          48, 64, 1536, 1536, 256, 16, 1, 10.0 },
        { "Hy4-flash TP2 (K3.5)",              56, 56, 1536, 1536, 256, 16, 1, 10.0 },
        { "Hy4-flash TP2 (K4.0)",              64, 64, 1536, 1536, 256, 16, 1, 10.0 },
        { "Ling 3.0/3.1 TP2 (K4.0, lim=0)",    64, 64,  768, 2560, 256,  8, 1,  0.0 },
        { "Ling 3.0/3.1 TP2 (K3.5, lim=0)",    56, 56,  768, 2560, 256,  8, 1,  0.0 },
        { "Ling 3.0/3.1 TP2 (K4.0, lim=4)",    64, 64,  768, 2560, 256,  8, 1,  4.0 },
        { "Qwen3.5/Ornith TP1 (K4.5)",         72, 72,  512, 2048, 256,  8, 1,  0.0 },
        { "Qwen3.5/Ornith TP1 (K4.0)",         64, 64,  512, 2048, 256,  8, 1,  0.0 },
        { "Qwen3.5/Ornith TP2 (K4.5)",         72, 72,  512, 2048, 128,  8, 1,  0.0 },
        { "Qwen3.5/Ornith TP2 (K4.0)",         64, 64,  512, 2048, 128,  8, 1,  0.0 },
        { "Qwen4-35B-A3B TP1 (K4.5)",          72, 72,  512, 2048, 256,  8, 1,  0.0 },
        { "Qwen4-35B-A3B TP2 (K4.5)",          72, 72,  256, 2048, 256,  8, 1,  0.0 },
        { "Qwen4-35B-A3B TP2 (K5.25)",         84, 84,  256, 2048, 256,  8, 1,  0.0 },
        { "Qwen4-35B-A3B TP4 (K4.5)",          72, 72,  128, 2048, 256,  8, 1,  0.0 },
        { "Qwen4-35B-A3B TP4 (K5.25)",         84, 84,  128, 2048, 256,  8, 1,  0.0 },
        // Gemma-4-26B-A4B (hidden 2816, moe_intermediate 768, 128 experts, top_k 8): the m300 .. m475 containers' expert rates
        { "Gemma-4 26B-A4B TP1 (K3.0)",        48, 48,  768, 2816, 128,  8, 1,  0.0 },
        { "Gemma-4 26B-A4B TP1 (K4.0)",        64, 64,  768, 2816, 128,  8, 1,  0.0 },
        { "Gemma-4 26B-A4B TP1 (K5.0)",        80, 80,  768, 2816, 128,  8, 1,  0.0 },
        { "Gemma-4 26B-A4B TP2 (K3.0)",        48, 48,  768, 2816,  64,  8, 1,  0.0 },
        { "Gemma-4 26B-A4B TP2 (K4.0)",        64, 64,  768, 2816,  64,  8, 1,  0.0 },
        { "Gemma-4 26B-A4B TP2 (K5.0)",        80, 80,  768, 2816,  64,  8, 1,  0.0 },
    };
    for (const BenchShape& sh : shapes) {
        bool take = BENCH_SHAPES.empty();
        for (const std::string& f : BENCH_SHAPES) take = take || std::strstr(sh.name, f.c_str()) != nullptr;
        if (!take) continue;
        BenchShape s2 = sh;
        if (BENCH_RATE) s2.m_gu = s2.m_dn = BENCH_RATE;
        bench_shape(s2);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_moe KTQI.so [--bench [--shapes SUBSTR,..] [--tokens N,..] [--rate K] [--cold N]] [--mode <f16|auto|dot|i8>]\n");
        return 2;
    }
    bool bench_mode = false;
    std::string cli_mode;
    auto split = [](const char* v) {
        std::vector<std::string> out;
        for (const char* p = v; *p;) {
            const char* e = std::strchr(p, ',');
            out.emplace_back(p, e ? (size_t)(e - p) : std::strlen(p));
            p = e ? e + 1 : p + std::strlen(p);
        }
        return out;
    };
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) {
            bench_mode = true;
        } else if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) {
            cli_mode = argv[++i];
        } else if (!std::strcmp(argv[i], "--shapes") && i + 1 < argc) {
            BENCH_SHAPES = split(argv[++i]);
        } else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) {
            for (const std::string& t : split(argv[++i])) BENCH_TOKENS.push_back(std::atoll(t.c_str()));
        } else if (!std::strcmp(argv[i], "--rate") && i + 1 < argc) {
            BENCH_RATE = ktqi_rate_parse(argv[++i]);
            if (BENCH_RATE < 0) { std::fprintf(stderr, "--rate %s: not a ktqi rate\n", argv[i]); return 2; }
        } else if (!std::strcmp(argv[i], "--cold") && i + 1 < argc) {
            BENCH_COLD = std::atoi(argv[++i]);
            if (BENCH_COLD < 1) { std::fprintf(stderr, "--cold %s: want N >= 1\n", argv[i]); return 2; }
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    const char* env_mode_raw = std::getenv("KTQI_MOE_MODE");
    const std::string orig_mode = env_mode_raw ? env_mode_raw : "";
    const char* env_form_raw = std::getenv("KTQI_MOE_FORM");
    const std::string orig_form = env_form_raw ? env_form_raw : "";

    open_plugin(argv[1], bench_mode);
    std::printf("plugin: %s %s -- %s\n", PI.info->name, PI.info->version, PI.info->description);

    if (!cli_mode.empty()) set_env_opt("KTQI_MOE_MODE", cli_mode.c_str());

    if (bench_mode) {
        run_bench();
        set_env_opt("KTQI_MOE_MODE", orig_mode.empty() ? nullptr : orig_mode.c_str());
        set_env_opt("KTQI_MOE_FORM", orig_form.empty() ? nullptr : orig_form.c_str());
        return 0;
    }

    const std::string active_mode = !cli_mode.empty() ? cli_mode : orig_mode;
    if (!active_mode.empty()) {
        const bool strict = active_mode == "f16";
        std::printf("mode: %s (%s)\n", active_mode.c_str(), strict ? "strict f16" : "rel_rms");
        test_values_suite(strict, active_mode.c_str());
        test_edge_cases_suite(strict, active_mode.c_str());
        test_invariants_suite(strict, active_mode.c_str());
        test_refusals();
        if (active_mode == "i8") test_i8_wide_units();
    } else {
        std::printf("mode: default multi-mode (f16 strict + auto/dot/i8 rel_rms)\n");
        set_env_opt("KTQI_MOE_MODE", "f16");
        test_values_suite(true, "f16");
        test_edge_cases_suite(true, "f16");
        test_invariants_suite(true, "f16");
        test_refusals();
        set_env_opt("KTQI_MOE_MODE", nullptr);
        test_multimode_suite();
        test_qwen4_suite();
        test_i8_wide_units();
    }

    set_env_opt("KTQI_MOE_MODE", orig_mode.empty() ? nullptr : orig_mode.c_str());
    set_env_opt("KTQI_MOE_FORM", orig_form.empty() ? nullptr : orig_form.c_str());
    std::printf(FAILS ? "FAIL (%d)\n" : "PASS\n", FAILS);
    return FAILS ? 1 : 0;
}
