// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
// Modified for Brilliance on Windows (the ragged-blob buffers use _aligned_malloc).
// test_moe.hip -- Device verification and microbenchmark for routed-expert ops
// (moe_ktq_gate_up, moe_ktq_down, moe_ktq_up, moe_ktq_up_mod4, moe_ktq_down_gather,
//  moe_ktq_up_ragged, moe_ktq_down_ragged, moe_ktq_down_ragged_gather) against moe_ref.c through the plugin ABI.
//
// Usage:
//   test_moe KTQI.so [--mode <f16|auto|dot|i8>]
//   test_moe KTQI.so --bench [--mode <f16|auto|dot|i8>] [--shapes SUBSTR[,SUBSTR..]] [--tokens N[,N..]] [--rate K] [--cold N] [--shared-suh]
//     (--shapes: only the bench shapes whose name contains one of the substrings; --tokens: those pass lengths;
//      --rate: both projections of every bench shape at rate K instead of the shape's own;
//      --cold N: consecutive launches cycle through N routings, so short passes read experts the cache does not hold;
//      --shared-suh: share suh (and suh1) across all experts in bench shapes)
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
#include "ktqi_ragged_abi.h"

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
    const RadKernelInfo *gu = nullptr, *dn = nullptr, *up = nullptr, *up4 = nullptr, *dng = nullptr,
                        *up_rk = nullptr, *dn_rk = nullptr, *dn_rkg = nullptr, *dense = nullptr;
    const RadPluginInfo* info = nullptr;
    void (*env_reload)() = nullptr;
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
    PI.env_reload = (void (*)())dlsym(PI.h, "ktqi_moe_env_reload");
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* r = at(i);
        if (r->domain != RAD_DOMAIN_DEVICE) continue;
        if (!std::strcmp(r->op, KTQI_OP_MOE_GU) && !PI.gu) PI.gu = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_DN) && !PI.dn) PI.dn = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_UP) && !PI.up) PI.up = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_UP4) && !PI.up4) PI.up4 = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_DNG) && !PI.dng) PI.dng = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_UP_RK) && !PI.up_rk) PI.up_rk = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_DN_RK) && !PI.dn_rk) PI.dn_rk = r;
        if (!std::strcmp(r->op, KTQI_OP_MOE_DN_RKG) && !PI.dn_rkg) PI.dn_rkg = r;
        if (!std::strcmp(r->op, KTQI_OP_NT) && !PI.dense) PI.dense = r;
    }
    if (!PI.gu || !PI.dn ||
        (!bench_mode && (!PI.up || !PI.up4 || !PI.dng || !PI.up_rk || !PI.dn_rk || !PI.dn_rkg || !PI.dense))) {
        std::fprintf(stderr, "%s: the routed-expert rows are missing\n", path);
        std::exit(2);
    }
}

static void set_env_opt(const char* name, const char* val) {
    if (val && *val) setenv(name, val, 1);
    else unsetenv(name);
    if (PI.env_reload) PI.env_reload();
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
    if (ktqi_encoding_make(c.m, c.cb, gate_up ? 1 : 0, gate_up ? 2 * enc_W : enc_W, c.D, &enc_gu) != RAD_OK ||
        ktqi_encoding_make(c.m, c.cb, 0, c.D, enc_W, &enc_dn) != RAD_OK)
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
                      bool chain = false, int64_t container_W = 0, int repeats = 1) {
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
    for (int rep = 0; rep < repeats; ++rep) {
        if (rep > 0) HIPCHECK(hipMemcpy(dh, r.h.data(), r.h.size() * 2, hipMemcpyHostToDevice));
        if ((r.rc = launch(first_row, g)) != RAD_OK) return r;
        HIPCHECK(hipDeviceSynchronize());
    }
    HIPCHECK(hipMemcpy(r.h.data(), dh, r.h.size() * 2, hipMemcpyDeviceToHost));
    if (h_in) HIPCHECK(hipMemcpy(dh, h_in->data(), h_in->size() * 2, hipMemcpyHostToDevice));
    for (int rep = 0; rep < repeats; ++rep) {
        if (rep > 0) HIPCHECK(hipMemcpy(dy, r.y.data(), r.y.size() * 2, hipMemcpyHostToDevice));
        if ((r.rc = launch(PI.dn, d)) != RAD_OK) return r;
        HIPCHECK(hipDeviceSynchronize());
    }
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
        if (i < c.rt.off[0]) {
            for (int64_t n = 0; n < width; ++n)
                r.zbad += got[(size_t)(i * width + n)] != ref[(size_t)(i * width + n)];
            continue;
        }
        const bool zero = i >= c.rt.off[(size_t)ne] || c.rt.sorted[(size_t)i] < 0;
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

static bool case_uses_h_a8(const Case& c, const char* mode_label, const char* form_override = nullptr) {
    const char* ha = std::getenv("KTQI_MOE_H_A8");
    if (ha && ha[0] == '0' && !ha[1]) return false;
    const char* fm = form_override ? form_override : std::getenv("KTQI_MOE_FORM");
    const bool prefill = (fm && !std::strcmp(fm, "prefill"))
        ? true
        : (fm && !std::strcmp(fm, "decode"))
              ? false
              : (ktqi_moe_rw_for_exp(c.rt.T, c.rt.top_k, c.rt.n_expert, !c.ungated) != 16);
    if (!prefill) return false;
    if (mode_label && (!std::strcmp(mode_label, "f16") || !std::strcmp(mode_label, "dot"))) return false;
    if (mode_label && !std::strcmp(mode_label, "i8")) return true;
    if (c.W <= 512 && c.D >= 2560) return c.rt.T >= 96;
    return c.W >= 1024 ? (c.rt.T >= 512) : (c.rt.T >= 128);
}

static bool check_rel_rms(const char* tag, const Case& c, const DevRun& a, const DevRun& b, const std::vector<uint16_t>& h0,
                          const std::vector<uint16_t>& y0, const std::vector<uint16_t>& h1,
                          const DevRun* f16_a, const DevRun* f16_b, Stats* st, bool check_rot_h = true) {
    const Err eh = cmp(a.h, h0, c, c.W, false), ey = cmp(a.y, y0, c, c.D, true);
    const Err ep = cmp(b.y, y0, c, c.D, true);
    const Err er = check_rot_h ? cmp(b.h, h1, c, c.W, false) : Err{};
    const double tol_dn = 2.5e-2, tol_gu = 3.5e-2;
    bool ok = !eh.nbad && !ey.nbad && !ep.nbad && (!check_rot_h || !er.nbad) &&
              !eh.zbad && !ey.zbad && !ep.zbad && (!check_rot_h || !er.zbad) &&
              eh.rel_rms() < tol_gu && ey.rel_rms() < tol_dn && ep.rel_rms() < tol_gu &&
              (!check_rot_h || er.rel_rms() < tol_gu);
    double fh_rms = 0, fy_rms = 0, fp_rms = 0;
    if (f16_a && f16_b) {
        const Err fh = cmp(a.h, f16_a->h, c, c.W, false);
        const Err fy = cmp(a.y, f16_a->y, c, c.D, true);
        const Err fp = cmp(b.y, f16_b->y, c, c.D, true);
        const Err fr = check_rot_h ? cmp(b.h, f16_b->h, c, c.W, false) : Err{};
        fh_rms = fh.rel_rms();
        fy_rms = fy.rel_rms();
        fp_rms = fp.rel_rms();
        ok &= !fh.nbad && !fy.nbad && !fp.nbad && (!check_rot_h || !fr.nbad) &&
              fh_rms < tol_gu && fy_rms < tol_dn && fp_rms < tol_gu &&
              (!check_rot_h || fr.rel_rms() < tol_gu);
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
    else check_rel_rms(s, c, a, b, h0, y0, h1, nullptr, nullptr, st, !case_uses_h_a8(c, mode_label, form_override));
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
    // r4dchain ceiling: M = 64 (<= KTQI_MOE_CHAIN_MAX_M) vs M = 65 (> KTQI_MOE_CHAIN_MAX_M) with top_k = 2 and chain = true.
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
                    else check_rel_rms(tag, co_ref, da, db, h0, y0, h1, nullptr, nullptr, &st, !case_uses_h_a8(co_ref, mode_label));
                    ++st.n_cases;
                    st.n_rows += co_ref.rt.T;
                }
            }
        }
    }
    // Two-cohort sequential multi-rate launches (m=64 + m=40) sharing h and y buffers (off[0] > 0 on cohort 1).
    for (int ntok : {5, 24}) {
        RNG = 0xC0408700ull + (uint64_t)ntok;
        const int64_t W = 128, D = 256, ne0 = 4, ne1 = 4, ne = ne0 + ne1, k = 2;
        const int m0 = 64, m1 = 40;
        const Routing rt = make_routing(ntok, k, ne, 1, 0, 24, 3);
        Case c0{}, c1{}, c_all{};
        c0.m = m0; c0.W = W; c0.D = D; c0.a_bf16 = true; c0.h_rot = 1; ktqi_rate_str(m0, c0.rate);
        c1.m = m1; c1.W = W; c1.D = D; c1.a_bf16 = true; c1.h_rot = 1; ktqi_rate_str(m1, c1.rate);
        c0.rt = rt; c0.rt.n_expert = ne0; c0.rt.off.assign(rt.off.begin(), rt.off.begin() + ne0 + 1);
        c1.rt = rt; c1.rt.n_expert = ne1; c1.rt.off.assign(rt.off.begin() + ne0, rt.off.begin() + ne + 1);
        c0.a.resize((size_t)(ntok * D));
        for (uint16_t& x : c0.a) x = f2bf(rndn());
        c1.a = c0.a;
        const float gs = 12.f / std::sqrt((float)D), ds = 12.f / std::sqrt((float)W);
        for (int64_t e = 0; e < ne0; ++e) {
            c0.gu.push_back(make_expert(m0, 2 * W, D, true, gs));
            c0.dn.push_back(make_expert(m0, D, W, false, ds));
        }
        for (int64_t e = 0; e < ne1; ++e) {
            c1.gu.push_back(make_expert(m1, 2 * W, D, true, gs));
            c1.dn.push_back(make_expert(m1, D, W, false, ds));
        }
        c_all = c0;
        c_all.rt = rt;
        std::vector<uint16_t> href((size_t)(rt.T * W), 0x7E00), yref((size_t)(rt.T * D), 0x7FC0);
        {
            const RadTensor tx = mat_t((void*)c0.a.data(), RAD_BF16, ntok, D);
            const RadTensor th = mat_t(href.data(), RAD_F16, rt.T, W);
            const RadTensor ty = mat_t(yref.data(), RAD_BF16, rt.T, D);
            HostOp gu0, gu1, dn0, dn1;
            build_op(c0, KTQI_MOE_GATE_UP, false, false, tx, th, &gu0);
            build_op(c1, KTQI_MOE_GATE_UP, false, false, tx, th, &gu1);
            build_op(c0, KTQI_MOE_DOWN, false, false, th, ty, &dn0);
            build_op(c1, KTQI_MOE_DOWN, false, false, th, ty, &dn1);
            RadArgs a0 = args_of(gu0), a1 = args_of(gu1), a2 = args_of(dn0), a3 = args_of(dn1);
            if (ktqi_moe_ref_launch(&a0, KTQI_MOE_GATE_UP) != RAD_OK ||
                ktqi_moe_ref_launch(&a1, KTQI_MOE_GATE_UP) != RAD_OK ||
                ktqi_moe_ref_launch(&a2, KTQI_MOE_DOWN) != RAD_OK ||
                ktqi_moe_ref_launch(&a3, KTQI_MOE_DOWN) != RAD_OK) {
                fail("E two-cohort host ref failed");
                continue;
            }
        }
        for (bool chain : {false, true}) {
            Arena ar;
            std::vector<uint16_t> hgot((size_t)(rt.T * W), 0x7E00), ygot((size_t)(rt.T * D), 0x7FC0);
            void* dx = ar.up(c0.a.data(), c0.a.size() * 2);
            void* dh = ar.up(hgot.data(), hgot.size() * 2);
            void* dy = ar.up(ygot.data(), ygot.size() * 2);
            const RadTensor tx = mat_t(dx, RAD_BF16, ntok, D);
            const RadTensor th = mat_t(dh, RAD_F16, rt.T, W);
            const RadTensor ty = mat_t(dy, RAD_BF16, rt.T, D);
            HostOp hgu0, hgu1, hdn0, hdn1;
            build_op(c0, KTQI_MOE_GATE_UP, false, false, tx, th, &hgu0);
            build_op(c1, KTQI_MOE_GATE_UP, false, false, tx, th, &hgu1);
            build_op(c0, KTQI_MOE_DOWN, false, false, th, ty, &hdn0);
            build_op(c1, KTQI_MOE_DOWN, false, false, th, ty, &hdn1);
            DevOp dgu0, dgu1, ddn0, ddn1;
            if (build_dev(c0, KTQI_MOE_GATE_UP, false, false, tx, th, ar, &dgu0, hgu0, true, chain) != RAD_OK ||
                build_dev(c1, KTQI_MOE_GATE_UP, false, false, tx, th, ar, &dgu1, hgu1, true, chain) != RAD_OK ||
                build_dev(c0, KTQI_MOE_DOWN, false, false, th, ty, ar, &ddn0, hdn0, true, chain) != RAD_OK ||
                build_dev(c1, KTQI_MOE_DOWN, false, false, th, ty, ar, &ddn1, hdn1, true, chain) != RAD_OK ||
                launch(PI.gu, dgu0) != RAD_OK || launch(PI.gu, dgu1) != RAD_OK ||
                launch(PI.dn, ddn0) != RAD_OK || launch(PI.dn, ddn1) != RAD_OK) {
                fail("E two-cohort device launch failed");
                continue;
            }
            HIPCHECK(hipDeviceSynchronize());
            HIPCHECK(hipMemcpy(hgot.data(), dh, hgot.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(ygot.data(), dy, ygot.size() * 2, hipMemcpyDeviceToHost));
            const bool check_rot_h = strict || !case_uses_h_a8(c0, mode_label);
            const Err eh = check_rot_h ? cmp(hgot, href, c_all, W, false) : Err{};
            const Err ey = cmp(ygot, yref, c_all, D, true);
            const bool ok = strict
                ? (!eh.nbad && !ey.nbad && !eh.zbad && !ey.zbad &&
                   eh.e <= eh.m * (1.0 / 256.0) && ey.e <= ey.m * (1.0 / 128.0))
                : ((!check_rot_h || (!eh.nbad && !eh.zbad && eh.rel_rms() < 3.5e-2)) &&
                   !ey.nbad && !ey.zbad && ey.rel_rms() < 3.5e-2);
            if (!ok) {
                char tag[128];
                std::snprintf(tag, sizeof tag, "E two-cohort tok%d chain=%d [%s]", ntok, (int)chain, mode_label);
                fail(tag);
            }
            ++st.n_cases;
            st.n_rows += rt.T;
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

// Brilliance: `fast_one_row` picks the sum of a one-row unit of down (BRILLIANCE_KTQI_FAST_ONE_ROW, moe.c). Off, the
// default, decode and prefill agree bit for bit in f16 mode, as r0.7.4's test asked. On, upstream's 2e-3 bound.
struct OneRowEnv {
    std::string keep;
    explicit OneRowEnv(bool fast) {
        const char* e = std::getenv("BRILLIANCE_KTQI_FAST_ONE_ROW");
        keep = e ? e : "";
        set_env_opt("BRILLIANCE_KTQI_FAST_ONE_ROW", fast ? "1" : "0");
    }
    ~OneRowEnv() { set_env_opt("BRILLIANCE_KTQI_FAST_ONE_ROW", keep.c_str()); }
};

static void test_invariants_suite(bool strict, const char* mode_label, bool fast_one_row = false) {
    const OneRowEnv one_row(fast_one_row);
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
                    /* h is bit-exact across decode/prefill. So is down's y with the default one-row sum; with
                     * upstream's (fast_one_row) singleton decode units are within 2e-3 rel_rms of prefill WMMA. */
                    const Err fy = cmp(of.y, base.y, c, c.D, true);
                    form_ok &= of.h == base.h &&
                               (of.y == base.y || (fast_one_row && !fy.nbad && !fy.zbad && fy.rel_rms() < 2e-3));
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
        std::printf("B invariants [%s] (%s): %ld checks over 4 rates x {3, 40} tokens x {gu, up}\n", mode_label,
                    fast_one_row ? "fast one-row sum, decode y within 2e-3" : "bit-exact", n);
    } else {
        std::printf("B invariants [%s]: %ld checks (per-mode bit-exact; decode vs prefill worst rel_rms h %.3g, y %.3g)\n",
                    mode_label, n, worst_form_h, worst_form_y);
    }
}

// Brilliance: Hy4 m410's shapes on one of four cards (512 experts, top 16, a 384-column share, latent 1536). A token
// alone and the same token as the first of a six-token pass (five drafts verified): with the default one-row sum its
// expert rows are the same bits, which BRILLIANCE_EXACT_VERIFY's promise for hy4-4card-m410 rests on. With upstream's
// sum they are only close; the rows that differ are counted, not failed.
static void test_one_row_sum() {
    const char* mode_raw = std::getenv("KTQI_MOE_MODE");
    const std::string keep_mode = mode_raw ? mode_raw : "";
    set_env_opt("KTQI_MOE_MODE", nullptr);   // auto, as served
    set_env_opt("KTQI_MOE_FORM", nullptr);
    for (int m : {64, 72}) {
        RNG = 0x1E0410ull + (uint64_t)m;
        const Case six = make_case(m, 384, 1536, 512, 16, 6, 1);
        Case one = six;   // token 0's rows alone, by expert as the scatter sorts them
        one.rt.n_tok = 1;
        one.rt.sorted.clear();
        std::vector<int64_t> at;
        for (int64_t e = 0; e < six.rt.n_expert; ++e) {
            one.rt.off[(size_t)e] = (int32_t)one.rt.sorted.size();
            for (int32_t i = six.rt.off[(size_t)e]; i < six.rt.off[(size_t)e + 1]; ++i) {
                const int32_t s = six.rt.sorted[(size_t)i];
                if (s < 0 || s >= six.rt.top_k) continue;
                one.rt.sorted.push_back(s);
                at.push_back(i);
            }
        }
        one.rt.off[(size_t)six.rt.n_expert] = (int32_t)one.rt.sorted.size();
        one.rt.T = (int64_t)one.rt.sorted.size();
        one.a.resize((size_t)one.D);
        long shared = 0;
        for (int64_t i : at)
            for (int64_t e = 0; e < six.rt.n_expert; ++e)
                if (i >= six.rt.off[(size_t)e] && i < six.rt.off[(size_t)e + 1])
                    shared += six.rt.off[(size_t)e + 1] - six.rt.off[(size_t)e] > 1;
        if (one.rt.T != six.rt.top_k || !shared) { fail("O one-row sum: the case shares no expert between tokens"); continue; }
        DevRun r1[2], r6[2];
        long rows_off[2] = {0, 0};
        bool ran = true;
        for (int fast = 0; fast < 2; ++fast) {
            const OneRowEnv one_row(fast != 0);
            r1[fast] = run_dev(one, false, false, nullptr, true);
            r6[fast] = run_dev(six, false, false, nullptr, true);
            ran &= r1[fast].rc == RAD_OK && r6[fast].rc == RAD_OK;
            if (!ran) break;
            for (size_t i = 0; i < at.size(); ++i) {
                const size_t W = (size_t)six.W, D = (size_t)six.D, j = (size_t)at[i];
                if (std::memcmp(&r1[fast].h[i * W], &r6[fast].h[j * W], W * 2) != 0)
                    fail("O one-row sum: gate_up's row depends on its pass");
                rows_off[fast] += std::memcmp(&r1[fast].y[i * D], &r6[fast].y[j * D], D * 2) != 0;
            }
        }
        if (!ran) { fail("O one-row sum: launch"); continue; }
        if (rows_off[0]) fail("O one-row sum: down's row depends on its pass with the default sum");
        const Err e = cmp(r6[1].y, r6[0].y, six, six.D, true);
        if (e.nbad || e.zbad || e.rel_rms() >= 2e-3) fail("O one-row sum: the fast sum is off by 2e-3 or more");
        long vals = 0;
        for (size_t i = 0; i < r6[0].y.size(); ++i) vals += r6[0].y[i] != r6[1].y[i];
        std::printf("O one-row sum m%d: token alone vs in a pass of six, %ld of its %zu rows on a shared expert: default "
                    "%ld rows differ, fast %ld; fast vs default: %ld of %zu values differ, rel_rms %.3g%s\n", m, shared,
                    at.size(), rows_off[0], rows_off[1], vals, r6[0].y.size(), e.rel_rms(),
                    vals ? "" : " (THE SWITCH SHOWED NO EFFECT)");
    }
    set_env_opt("KTQI_MOE_MODE", keep_mode.c_str());
}

// The int8 prefill form's wider units (ktqi_moe_rw_i8: gate_up 4 tiles a unit from a pass of 32 rows an expert on average)
// against ktqi_moe_rw_for's (KTQI_MOE_I8_WIDE=0): bit for bit -- a row's sums do not depend on the unit it lands in.
static void test_i8_wide_units() {
    const char* env_mode_raw = std::getenv("KTQI_MOE_MODE");
    const std::string keep = env_mode_raw ? env_mode_raw : "";
    set_env_opt("KTQI_MOE_MODE", "i8");
    long n = 0;
    auto check_case = [&](const char* tag, int m, const Case& c) {
        set_env_opt("KTQI_MOE_FORM", "prefill");
        const DevRun wide = run_dev(c, false, false);
        set_env_opt("KTQI_MOE_BM128_MULT", "0");
        const DevRun rw64 = run_dev(c, false, false);
        set_env_opt("KTQI_MOE_BM128_MULT", nullptr);
        set_env_opt("KTQI_MOE_I8_WIDE", "0");
        const DevRun narrow = run_dev(c, false, false);
        set_env_opt("KTQI_MOE_I8_WIDE", nullptr);
        set_env_opt("KTQI_MOE_FORM", nullptr);
        ++n;
        if (wide.rc != RAD_OK || rw64.rc != RAD_OK || narrow.rc != RAD_OK ||
            wide.h != narrow.h || wide.y != narrow.y ||
            wide.h != rw64.h || wide.y != rw64.y) {
            char s[160];
            std::snprintf(s, sizeof s, "W [i8] %s m%d: bm128/rw64 units != narrow units", tag, m);
            fail(s);
        }
    };
    for (int m : {48, 64, 80, 40, 104}) {
        for (bool ungated : {false, true}) {
            for (int ntok : {120, 301}) {   // 480 / 1204 rows over 9 experts: runs of ~50 / ~130 rows
                const Case c = make_case(m, ungated ? 384 : 256, 256, 9, 4, ntok, 1, 1, 2, 24, 2, true, ungated);
                char tag[32];
                std::snprintf(tag, sizeof tag, "%s tok%d", ungated ? "up" : "gu", ntok);
                check_case(tag, m, c);
            }
        }
        // down K=1024, T=576 == 64*9: exercises BM=128 down vs BM=64 and narrow bit-exact parity.
        const Case c1024 = make_case(m, 1024, 256, 9, 4, 144, 1, 1, 2, 24, 2, true, false);
        check_case("gu+dn K1024 tok144", m, c1024);
    }
    set_env_opt("KTQI_MOE_MODE", keep.empty() ? nullptr : keep.c_str());
    std::printf("W int8 prefill units [i8] (bit-exact): %ld checks over 5 rates x ({120, 301}x{gu, up} + K1024 BM128)\n", n);
}

// Shared-suh fast path verification: bit-exact parity (KTQI_MOE_SHARED_SUH=0 vs 1) on
// gate_up and up across integer/fractional rates, regular (MT=2) and wide (MT=4) I8 prefill,
// dropped slots, and 1-bit mismatch fallback on the last expert.
static void test_shared_suh_suite() {
    const char* env_mode_raw = std::getenv("KTQI_MOE_MODE");
    const std::string keep_mode = env_mode_raw ? env_mode_raw : "";
    const char* env_ssuh_raw = std::getenv("KTQI_MOE_SHARED_SUH");
    const std::string keep_ssuh = env_ssuh_raw ? env_ssuh_raw : "";
    set_env_opt("KTQI_MOE_MODE", "i8");
    long n = 0;
    for (int m : {48, 56, 64, 72, 96, 104}) {
        for (bool ungated : {false, true}) {
            for (int ntok : {120, 301}) {
                for (int mismatch : {0, 1}) {
                    if (mismatch && ntok != 120) continue;
                    Case c = make_case(m, ungated ? 384 : 256, 512, 9, 4, ntok, 1, 1, 2, 24, 2, true, ungated);
                    for (size_t e = 0; e < c.gu.size(); ++e) {
                        c.gu[e].suh = c.gu[0].suh;
                        if (!ungated) c.gu[e].suh1 = c.gu[0].suh;
                    }
                    if (mismatch) {
                        if (!ungated) c.gu.back().suh1.back() ^= 1u;
                        else c.gu.back().suh.back() ^= 1u;
                    }
                    set_env_opt("KTQI_MOE_FORM", "prefill");
                    set_env_opt("KTQI_MOE_SHARED_SUH", "0");
                    const DevRun ref_r = run_dev(c, false, false);
                    set_env_opt("KTQI_MOE_SHARED_SUH", "1");
                    // repeats=2: call 1 populates the host seqlock; call 2 runs the single-launch path.
                    const DevRun ssuh_r = run_dev(c, false, false, nullptr, false, 0, 2);
                    set_env_opt("KTQI_MOE_FORM", nullptr);
                    ++n;
                    if (ref_r.rc != RAD_OK || ssuh_r.rc != RAD_OK || ref_r.h != ssuh_r.h || ref_r.y != ssuh_r.y) {
                        char s[160];
                        std::snprintf(s, sizeof s, "S [i8] %s m%d tok%d mis%d: shared_suh != per-expert",
                                      ungated ? "up" : "gu", m, ntok, mismatch);
                        fail(s);
                    }
                }
            }
        }
    }
    set_env_opt("KTQI_MOE_SHARED_SUH", keep_ssuh.empty() ? nullptr : keep_ssuh.c_str());
    set_env_opt("KTQI_MOE_MODE", keep_mode.empty() ? nullptr : keep_mode.c_str());
    std::printf("S shared-suh [i8] (bit-exact): %ld checks over 6 rates x {MT=2, MT=4, mismatch} x {gu, up}\n", n);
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
            check_rel_rms(s, c, m_a[mi], m_b[mi], h0, y0, h1, &f16_a, &f16_b, &st[mi],
                          !case_uses_h_a8(c, mode_names[mi], form_override));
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
        // Cross-check auto vs i8/dot when auto uses a8 (sparse W > 512 or dense I8), else auto vs f16.
        const bool sparse_wide_auto = (c.rt.T <= (int64_t)KTQI_MOE_DOT_ROWS * c.rt.n_expert) && (c.W > 512);
        const bool auto_uses_a8 = sparse_wide_auto ||
                                  ((c.rt.T > (int64_t)KTQI_MOE_DOT_ROWS * c.rt.n_expert) &&
                                   (c.W >= 1024 ? c.rt.T >= 512 : c.rt.T >= 128));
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
        } else if (!auto_uses_a8 && m_a[0].rc == RAD_OK && f16_a.rc == RAD_OK &&
                   m_b[0].rc == RAD_OK && f16_b.rc == RAD_OK) {
            const Err ah = cmp(m_a[0].h, f16_a.h, c, c.W, false);
            const Err ay = cmp(m_a[0].y, f16_a.y, c, c.D, true);
            const Err ap = cmp(m_b[0].y, f16_b.y, c, c.D, true);
            if (ah.nbad || ay.nbad || ap.nbad || ah.rel_rms() >= 1.5e-3 ||
                ay.rel_rms() >= 4.0e-3 || ap.rel_rms() >= 4.0e-3) {
                char s[256];
                std::snprintf(s, sizeof s, "%s [auto vs f16]: rel_rms h %.3g, y %.3g, pair %.3g",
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
            check_rel_rms(nm, c, da, db, h0, y0, h1, nullptr, nullptr, &sweep[mi], !case_uses_h_a8(c, mode_names[mi]));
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
                check_rel_rms(s, c, da, db, h0, y0, h1, nullptr, nullptr, &rs[mi],
                              !case_uses_h_a8(c, mode_names[mi], form_override));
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
                            check_rel_rms(tag, co_ref, da, db, h0, y0, h1, nullptr, nullptr, &rs[mi],
                                          !case_uses_h_a8(co_ref, mode_names[mi]));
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
                        bool check_ref, bool check_ks, bool is_up = false) {
        RNG = 0x44040000ull ^ (uint64_t)(m * 131 + W * 17 + ntok * 31 + ne) ^ (is_up ? 0x5555ull : 0ull);
        Case c = make_case(m, W, D, ne, k, ntok, 1, 1, 2, 16, 2, true, is_up);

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
            check_rel_rms(name, c, a0, c1, h0, y0, h1, nullptr, nullptr, &st, !case_uses_h_a8(c, "auto"));
        } else {
            set_env_opt("KTQI_MOE_MODE", "f16");
            const DevRun f1 = run_dev(c, false, false, nullptr, true);
            set_env_opt("KTQI_MOE_MODE", nullptr);
            if (f1.rc != RAD_OK) { fail(std::string(name) + ": f16 baseline failed"); return; }
            const bool check_rot_h = !case_uses_h_a8(c, "auto");
            const Err fh = check_rot_h ? cmp(c1.h, f1.h, c, c.W, false) : Err{};
            const Err fy = cmp(c1.y, f1.y, c, c.D, true);
            if (check_rot_h) st.worst_h_rms = std::max(st.worst_h_rms, fh.rel_rms());
            st.worst_p_rms = std::max(st.worst_p_rms, fy.rel_rms());
            if ((check_rot_h && (fh.nbad || fh.zbad || fh.rel_rms() >= 3.5e-2)) ||
                fy.nbad || fy.zbad || fy.rel_rms() >= 3.5e-2) {
                char s[224];
                std::snprintf(s, sizeof s, "%s [auto vs f16]: rel_rms h %.3g pair y %.3g", name, fh.rel_rms(), fy.rel_rms());
                fail(s);
            }
        }
    };

    // Qwen4 TP1 (W=512), TP2 (W=256), TP4 (W=128), K=2048, 256e/top8 across integer/fractional rates & rows 1,8,24,64.
    check_q4("Q4 TP1 W512 m72(4.5) tok1",  72, 512, 2048, 256, 8,  1, true,  true);
    check_q4("Q4 TP2 W256 m84(5.25) tok1", 84, 256, 2048, 256, 8,  1, true,  true);
    check_q4("Q4 TP2 W256 m96(6.0) tok1",  96, 256, 2048, 256, 8,  1, true,  true);
    check_q4("Q4 TP2 W256 m96(6.0) up KS", 96, 256, 2048, 256, 8,  1, true,  true,  true);
    check_q4("Q4 TP2 W256 m100(6.25) up KS", 100, 256, 2048, 256, 8, 1, true, true, true);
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
            std::snprintf(s, sizeof s, "%s: KTQI_MOE_H_A8=1 pair y != unfused pair y", name);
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
    // AUTO decode/verify (dot_run + i8 WMMA mixed runs) and prefill bit-exact parity.
    check_ha8("Q4 h_a8 auto dec W1024 K2048 m72 tok1", make_case(72, 1024, 2048,  64, 8,  1, 1, 1, 2, 16, 2), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto dec W1024 K2048 m72 tok8", make_case(72, 1024, 2048,  64, 8,  8, 1, 1, 2, 16, 2), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto dec W512 K2048 m72 tok1",  make_case(72,  512, 2048, 256, 8,  1, 1, 1, 2, 16, 2), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto dec W256 K2048 m72 tok8",  make_case(72,  256, 2048, 256, 8,  8, 1, 1, 2, 16, 2), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto dec W128 K2048 m92 tok24", make_case(92,  128, 2048, 256, 8, 24, 1, 1, 2, 16, 2), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto dec W256 K2048 m84 tok32", make_case(84,  256, 2048, 256, 8, 32, 1, 1, 2, 16, 2), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto pre W256 K2048 m72 tok20", make_case(72,  256, 2048, 256, 8, 20, 1, 1, 2, 16, 2), "auto", "prefill", true);
    check_ha8("Q4 h_a8 auto up W1024 K256 m64 dec",    make_case(64, 1024,  256,  32, 4,  4, 1, 1, 2, 16, 2, true, true), "auto", "decode", true);
    check_ha8("Q4 h_a8 auto up W384 K256 m64 dec",     make_case(64,  384,  256,  32, 4,  4, 1, 1, 2, 16, 2, true, true), "auto", "decode", true);
    // Nano-95B TP2 ungated ReLU2 shape (W=2048, K=768): prefill-only H_A8=1 bit-exact parity.
    check_ha8("Nano h_a8 auto up W2048 K768 m48 dec",  make_case(48, 2048,  768,  32, 4,  4, 1, 1, 2, 16, 2, true, true), "auto", "decode", true);
    check_ha8("Nano h_a8 auto up W2048 K768 m48 pre",  make_case(48, 2048,  768,  32, 8, 64, 1, 1, 2, 16, 2, true, true), "auto", "prefill", true);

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

// EP routing: each token picks top_k distinct global experts in [0, n_expert_local * ep_world);
// slots assigned to global experts [0, n_expert_local) populate [protect, off[n_expert_local)),
// leaving the remaining trailing slots as unowned (-1).
static Routing make_ep_routing(int64_t n_tok, int64_t top_k, int64_t n_expert_local, int ep_world,
                               int protect = 0, int holes = 0) {
    if (ep_world <= 1) return make_routing(n_tok, top_k, n_expert_local, 1, protect, 0, holes);
    Routing r{n_tok, top_k, n_expert_local, n_tok * top_k, {}, {}};
    const int64_t ne_global = n_expert_local * (int64_t)ep_world;
    std::vector<std::vector<int32_t>> by((size_t)n_expert_local);
    std::vector<int32_t> picked((size_t)top_k);
    int64_t budget = r.T - protect;
    for (int64_t t = 0; t < n_tok; ++t) {
        int64_t np = 0;
        for (int64_t s = 0; s < top_k && budget > 0; ++s) {
            int32_t ge = 0;
            bool dup = true;
            for (int tries = 0; tries < 64 && dup; ++tries) {
                ge = (int32_t)(rnd() % (uint32_t)ne_global);
                dup = false;
                for (int64_t j = 0; j < np; ++j) {
                    if (picked[(size_t)j] == ge) { dup = true; break; }
                }
            }
            if (dup) continue;
            picked[(size_t)np++] = ge;
            if (ge < n_expert_local) {
                by[(size_t)ge].push_back((int32_t)(t * top_k + s));
                --budget;
            }
        }
    }
    r.sorted.assign((size_t)r.T, -1);
    r.off.resize((size_t)n_expert_local + 1);
    int64_t pos = protect;
    for (int i = 0; i < protect; ++i) r.sorted[(size_t)i] = (int32_t)(rnd() % (uint32_t)r.T);
    for (int64_t e = 0; e < n_expert_local; ++e) {
        r.off[(size_t)e] = (int32_t)pos;
        for (int32_t v : by[(size_t)e]) r.sorted[(size_t)pos++] = v;
    }
    r.off[(size_t)n_expert_local] = (int32_t)pos;
    for (int i = 0; i < holes && pos > protect; ++i)
        r.sorted[(size_t)(protect + rnd() % (uint32_t)(pos - protect))] = -1;
    return r;
}

static void rk_rows_to_tiles(const uint32_t* rows_rec, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, tw = m / 2;
    for (int64_t t = 0; t < nt; ++t)
        for (int64_t kk = 0; kk < kt; ++kk)
            std::memcpy(out + (kk * nt + t) * tw, rows_rec + (t * kt + kk) * tw, (size_t)tw * 4);
}

// Brilliance: the UCRT has no posix_memalign, and its aligned blocks go back through _aligned_free.
#if defined(_WIN32)
#include <malloc.h>
static void* rk_aligned_alloc(size_t align, size_t n) { return _aligned_malloc(n, align); }
static void rk_aligned_free(void* p) { _aligned_free(p); }
#else
static void* rk_aligned_alloc(size_t align, size_t n) { void* p = nullptr; return posix_memalign(&p, align, n) == 0 ? p : nullptr; }
static void rk_aligned_free(void* p) { std::free(p); }
#endif

struct RkHostBuf {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    RkHostBuf() = default;
    ~RkHostBuf() { rk_aligned_free(ptr); }
    RkHostBuf(const RkHostBuf&) = delete;
    RkHostBuf& operator=(const RkHostBuf&) = delete;
    RkHostBuf(RkHostBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    RkHostBuf& operator=(RkHostBuf&& o) noexcept {
        if (this != &o) { rk_aligned_free(ptr); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }
};

static RkHostBuf pack_rk_chunk(int is_up, int64_t fixed_dim, int m, const std::vector<int32_t>& W_list,
                               const std::vector<const Expert*>& exps, int64_t shape_out[3]) {
    const uint32_t n_exp = (uint32_t)W_list.size();
    uint32_t max_W = 0;
    uint64_t sum_W = 0;
    for (uint32_t e = 0; e < n_exp; ++e) {
        if ((uint32_t)W_list[e] > max_W) max_W = (uint32_t)W_list[e];
        sum_W += (uint64_t)W_list[e];
    }
    const uint64_t meta_off = sizeof(KtqiRkHeader);
    const uint64_t suh_off  = ktqi_rk_align_up(meta_off + (uint64_t)n_exp * sizeof(KtqiRkExp), KTQI_RK_ALIGN);
    const uint64_t suh_b    = is_up ? ((uint64_t)n_exp * (uint64_t)fixed_dim * 2u) : (sum_W * 2u);
    const uint64_t svh_off  = ktqi_rk_align_up(suh_off + suh_b, KTQI_RK_ALIGN);
    const uint64_t svh_b    = is_up ? (sum_W * 2u) : ((uint64_t)n_exp * (uint64_t)fixed_dim * 2u);
    const uint64_t rec_off  = ktqi_rk_align_up(svh_off + svh_b, KTQI_RK_ALIGN);
    std::vector<KtqiRkExp> meta(n_exp);
    uint64_t w_el = 0, rec_cur = 0;
    for (uint32_t e = 0; e < n_exp; ++e) {
        meta[e].W = (uint32_t)W_list[e];
        meta[e].w_elem_off = (uint32_t)w_el;
        meta[e].rec_byte_off = rec_cur;
        w_el += (uint64_t)W_list[e];
        rec_cur = ktqi_rk_align_up(rec_cur + ktqi_rk_rec_bytes(W_list[e], fixed_dim, m), KTQI_RK_ALIGN);
    }
    int64_t slice = 0;
    const uint64_t total_b = ktqi_rk_padded_bytes(rec_off + rec_cur, m * 4, (int)max_W, &slice);
    shape_out[0] = m;
    shape_out[1] = (int64_t)(max_W / 128u);
    shape_out[2] = slice;
    RkHostBuf buf;
    void* mem = nullptr;
    if (!(mem = rk_aligned_alloc(KTQI_RK_ALIGN, (size_t)total_b))) std::abort();
    std::memset(mem, 0, (size_t)total_b);
    buf.ptr = (uint8_t*)mem;
    buf.bytes = (size_t)total_b;
    KtqiRkHeader hdr{};
    hdr.magic = KTQI_RK_MAGIC;
    hdr.version = KTQI_RK_VERSION;
    hdr.n_exp = n_exp;
    hdr.fixed_dim = (uint32_t)fixed_dim;
    hdr.m = (uint32_t)m;
    hdr.cb = KTQI_CB_MAD;
    hdr.is_up = (uint32_t)is_up;
    hdr.max_W = max_W;
    hdr.sum_W = sum_W;
    hdr.meta_off = meta_off;
    hdr.suh_off = suh_off;
    hdr.svh_off = svh_off;
    hdr.rec_off = rec_off;
    hdr.total_bytes = total_b;
    std::memcpy(buf.ptr, &hdr, sizeof hdr);
    std::memcpy(buf.ptr + meta_off, meta.data(), (size_t)n_exp * sizeof(KtqiRkExp));
    for (uint32_t e = 0; e < n_exp; ++e) {
        const Expert* ex = exps[e];
        const int64_t W_e = W_list[e];
        if (is_up) {
            std::memcpy(buf.ptr + suh_off + (size_t)e * (size_t)fixed_dim * 2u, ex->suh.data(), (size_t)fixed_dim * 2u);
            std::memcpy(buf.ptr + svh_off + (size_t)meta[e].w_elem_off * 2u, ex->svh.data(), (size_t)W_e * 2u);
            rk_rows_to_tiles(ex->rec.data(), W_e, fixed_dim, m, (uint32_t*)(buf.ptr + rec_off + meta[e].rec_byte_off));
        } else {
            std::memcpy(buf.ptr + suh_off + (size_t)meta[e].w_elem_off * 2u, ex->suh.data(), (size_t)W_e * 2u);
            std::memcpy(buf.ptr + svh_off + (size_t)e * (size_t)fixed_dim * 2u, ex->svh.data(), (size_t)fixed_dim * 2u);
            rk_rows_to_tiles(ex->rec.data(), fixed_dim, W_e, m, (uint32_t*)(buf.ptr + rec_off + meta[e].rec_byte_off));
        }
    }
    return buf;
}

static RadTensor mk_rk_t(void* p, const int64_t sh[3]) {
    RadTensor t{};
    t.data = p; t.dtype = RAD_U32; t.rank = 3;
    t.shape[0] = sh[0]; t.shape[1] = sh[1]; t.shape[2] = sh[2];
    t.stride[2] = 1; t.stride[1] = sh[2]; t.stride[0] = sh[1] * sh[2];
    return t;
}

struct BenchShape {
    const char* name;
    int m_gu, m_dn;
    int64_t W, D, ne, k;
    int h_rot;
    double limit;
    bool ungated = false;
    int ep_world = 1;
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

static bool BENCH_SHARED_SUH = false;            // --shared-suh: identical suh == suh1 across all gate_up experts

static bool build_bench_weights(const BenchShape& sh, Arena& war, BenchWeights* bw) {
    ktqi_rate_str(sh.m_gu, bw->rate_gu);
    ktqi_rate_str(sh.m_dn, bw->rate_dn);
    const int n_class = 2;
    const int first_op = sh.ungated ? KTQI_MOE_UP : KTQI_MOE_GATE_UP;
    const int64_t N_first = sh.ungated ? sh.W : 2 * sh.W;

    bw->gu_p = {
        RAD_INT("M", 1), RAD_INT("N", N_first), RAD_INT("K", sh.D), RAD_INT("n_expert", sh.ne),
        RAD_INT("top_k", sh.k), RAD_STR("dtype", bw->rate_gu), RAD_STR("codebook", bw->cbn),
        RAD_INT("h_rot", sh.h_rot),
    };
    if (sh.ungated) bw->gu_p.push_back(RAD_STR("act", "relu2"));
    else bw->gu_p.push_back(RAD_INT("a_rot", 0));
    if (sh.limit > 0.0) bw->gu_p.push_back(RAD_F64("limit", sh.limit));

    bw->dn_p = {
        RAD_INT("M", 1), RAD_INT("N", sh.D), RAD_INT("K", sh.W), RAD_INT("n_expert", sh.ne),
        RAD_INT("top_k", sh.k), RAD_STR("dtype", bw->rate_dn), RAD_STR("codebook", bw->cbn),
        RAD_INT("h_rot", sh.h_rot),
    };

    RadEncoding enc_gu, enc_dn;
    if (ktqi_encoding_make(sh.m_gu, KTQI_CB_MAD, sh.ungated ? 0 : 1, N_first, sh.D, &enc_gu) != RAD_OK ||
        ktqi_encoding_make(sh.m_dn, KTQI_CB_MAD, 0, sh.D, sh.W, &enc_dn) != RAD_OK)
        return false;

    const float gs = 12.f / std::sqrt((float)sh.D), ds = 12.f / std::sqrt((float)sh.W);
    std::vector<Expert> gu((size_t)sh.ne), dn((size_t)sh.ne);
    for (int64_t e = 0; e < sh.ne; ++e) {
        gu[(size_t)e] = make_expert(sh.m_gu, N_first, sh.D, !sh.ungated, gs);
        dn[(size_t)e] = make_expert(sh.m_dn, sh.D, sh.W, false, ds);
    }
    if (BENCH_SHARED_SUH && sh.ne > 0) {
        for (int64_t e = 0; e < sh.ne; ++e) {
            gu[(size_t)e].suh = gu[0].suh;
            if (!sh.ungated) gu[(size_t)e].suh1 = gu[0].suh;
        }
    }

    auto upload_op_tabs = [&](int op, const std::vector<RadParam>& pa, std::vector<RadTensor>* out_tabs) -> bool {
        const bool gate_up = op == KTQI_MOE_GATE_UP;
        const bool is_up = op == KTQI_MOE_UP;
        const bool first_proj = gate_up || is_up;
        const RadKernelInfo* row = is_up ? PI.up : (gate_up ? PI.gu : PI.dn);
        if (!row) return false;
        const KtqiMoePos* at = ktqi_moe_positions(op);
        const int64_t N = gate_up ? 2 * sh.W : (is_up ? sh.W : sh.D);
        const int64_t K = first_proj ? sh.D : sh.W;
        const int m = first_proj ? sh.m_gu : sh.m_dn;
        out_tabs->assign((size_t)at->n_opd, RadTensor{});
        for (int cl = 0; cl < n_class; ++cl) {
            for (int p = 0; p < KTQI_MP_N; ++p) {
                const int opd = at->plane[cl][p];
                if (opd < 0 || (p == KTQI_MP_DN_SUH && !sh.h_rot)) continue;
                const int64_t ent = ktqi_moe_class_entries(sh.ne, n_class, cl);
                const bool rec = p == KTQI_MP_RECORD;
                const RadEncoding* enc = (first_proj && p != KTQI_MP_DN_SUH) ? &enc_gu : &enc_dn;
                const int plane = rec ? KTQI_PLANE_RECORD : p == KTQI_MP_SVH ? KTQI_PLANE_SVH
                                  : p == KTQI_MP_SUH1 ? KTQI_PLANE_SUH1 : KTQI_PLANE_SUH;
                std::vector<void*> ptrs((size_t)ent);
                RadLayout L{};
                for (int64_t j = 0; j < ent; ++j) {
                    const int64_t e = j * n_class + cl;
                    const Expert& ex = (first_proj && p != KTQI_MP_DN_SUH) ? gu[(size_t)e] : dn[(size_t)e];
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

    return upload_op_tabs(first_op, bw->gu_p, &bw->gu_tabs) &&
           upload_op_tabs(KTQI_MOE_DOWN, bw->dn_p, &bw->dn_tabs);
}

static std::vector<std::string> BENCH_SHAPES;   // --shapes: name substrings (empty: every shape)
static std::vector<int64_t> BENCH_TOKENS;       // --tokens (empty: the default lengths)
static int BENCH_RATE = 0;                       // --rate: m (16 K) for both projections (0: the shape's own)
static int BENCH_COLD = 1;                       // --cold: routings a timed loop cycles through (1: the same experts every launch)

// Verify moe_ktq_down_gather against moe_ktq_down (i8) + host reference gather/shared/hc_write,
// including deterministic bit-exact repeatability, f32/bf16 ew, sigmoid/none shared gate, hc=4
// in-place HyperConn update, dropped slots, forced overflow replay (|val| >= 8192), and refusals.
static void test_down_gather_suite() {
    if (!PI.dng) { fail("DNG: moe_ktq_down_gather row missing"); return; }
    const KtqiMoePos* at_dn = ktqi_moe_positions(KTQI_MOE_DOWN);
    const KtqiMoePos* at_dng = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
    long n_cases = 0;
    double worst_y_rms = 0.0, worst_hc_rms = 0.0;

    auto run_dng_case = [&](const char* name, int m, int64_t W, int64_t D, int64_t ne, int64_t k,
                            int64_t M, bool ew_f32, bool with_sh, bool sig_act, int hc, bool write_y,
                            float ew_scale, int drop_every, int cb_kind = KTQI_CB_MAD) {
        ++n_cases;
        RNG = 0xD6000000ull ^ (uint64_t)(m * 97 + W * 13 + M * 29 + hc * 7 + (ew_f32 ? 1 : 0) + (with_sh ? 2 : 0) + cb_kind * 41);
        Case c = make_case(m, W, D, ne, k, M, 1, 1, drop_every ? 1 : 0, drop_every, 1);
        c.cb = cb_kind;
        const int64_t T = c.rt.T;
        set_env_opt("KTQI_MOE_MODE", "i8");
        set_env_opt("KTQI_MOE_FORM", nullptr);
        const DevRun ref_dn = run_dev(c, false, false, nullptr, false);
        if (ref_dn.rc != RAD_OK) { fail(std::string(name) + ": ref down rc"); return; }

        std::vector<float> ew_f((size_t)(M * k));
        std::vector<uint16_t> ew_b((size_t)(M * k));
        for (size_t i = 0; i < ew_f.size(); ++i) {
            const float sc = (ew_scale > 10.0f && (i % 13) != 0) ? 1.0f : ew_scale;
            const float v = (0.15f + 0.3f * std::fabs(rndn())) * sc;
            ew_f[i] = v;
            ew_b[i] = f2bf(v);
        }
        std::vector<uint16_t> sh_v((size_t)(M * D), 0), sg_v((size_t)M, 0);
        std::vector<uint16_t> inj_v((size_t)(M * std::max(hc, 1)), 0);
        std::vector<uint16_t> hc_init((size_t)(M * std::max(hc, 1) * D), 0);
        for (auto& x : sh_v) x = f2bf(0.25f * rndn());
        for (auto& x : sg_v) x = f2bf(rndn());
        for (auto& x : inj_v) x = f2bf(0.3f * rndn());
        for (auto& x : hc_init) x = f2bf(0.2f * rndn());

        // Host reference: gather from ref_dn.y (i8 moe_ktq_down) + shared + hc_write.
        std::vector<float> acc((size_t)(M * D), 0.0f);
        const int64_t o0 = std::max<int64_t>(0, std::min<int64_t>(c.rt.off[0], T));
        const int64_t oN = std::max<int64_t>(o0, std::min<int64_t>(c.rt.off[(size_t)ne], T));
        for (int64_t r = o0; r < oN; ++r) {
            const int32_t sl = c.rt.sorted[(size_t)r];
            if (sl < 0) continue;
            const int64_t tok = std::min<int64_t>(sl / k, M - 1);
            const int64_t kj = sl - tok * k;
            const float w = ew_f32 ? ew_f[(size_t)(tok * k + kj)] : bf2f(ew_b[(size_t)(tok * k + kj)]);
            for (int64_t col = 0; col < D; ++col)
                acc[(size_t)(tok * D + col)] += w * bf2f(ref_dn.y[(size_t)(r * D + col)]);
        }
        std::vector<uint16_t> ref_y((size_t)(M * D));
        for (int64_t tok = 0; tok < M; ++tok) {
            const float g0 = bf2f(sg_v[(size_t)tok]);
            const float gate = sig_act ? (1.0f / (1.0f + std::exp(-g0))) : g0;
            for (int64_t col = 0; col < D; ++col) {
                const float g_val = bf2f(f2bf(acc[(size_t)(tok * D + col)]));
                if (with_sh) {
                    const float p = bf2f(f2bf(bf2f(sh_v[(size_t)(tok * D + col)]) * gate));
                    ref_y[(size_t)(tok * D + col)] = f2bf(p + g_val);
                } else {
                    ref_y[(size_t)(tok * D + col)] = f2bf(acc[(size_t)(tok * D + col)]);
                }
            }
        }
        std::vector<uint16_t> ref_hc = hc_init;
        if (hc > 0) {
            for (int64_t tok = 0; tok < M; ++tok)
                for (int s = 0; s < hc; ++s) {
                    const float pi = bf2f(inj_v[(size_t)(tok * hc + s)]);
                    for (int64_t col = 0; col < D; ++col) {
                        const size_t idx = (size_t)((tok * hc + s) * D + col);
                        ref_hc[idx] = f2bf(bf2f(hc_init[idx]) + pi * bf2f(ref_y[(size_t)(tok * D + col)]));
                    }
                }
        }

        // Build device moe_ktq_down_gather op (reusing down's relayout tables).
        Arena ar;
        void* dh = ar.up(ref_dn.h.data(), ref_dn.h.size() * 2);
        void* dy_dn = ar.get((size_t)(T * D) * 2);
        const RadTensor th = mat_t(dh, RAD_F16, T, W);
        const RadTensor ty_dn = mat_t(dy_dn, RAD_BF16, T, D);
        HostOp hd;
        build_op(c, KTQI_MOE_DOWN, false, false, th, ty_dn, &hd);
        DevOp d_base;
        if (build_dev(c, KTQI_MOE_DOWN, false, false, th, ty_dn, ar, &d_base, hd, false, false) != RAD_OK) {
            fail(std::string(name) + ": build_dev down failed");
            return;
        }
        DevOp dng;
        dng.p = d_base.p;
        dng.p.push_back(RAD_INT("hc", hc));
        dng.p.push_back(RAD_STR("act", sig_act ? "sigmoid" : "none"));
        dng.t.assign(KTQI_DNG_N_OPD, RadTensor{});
        dng.t[KTQI_DNG_H]      = th;
        dng.t[KTQI_DNG_SORTED] = d_base.t[(size_t)at_dn->sorted];
        dng.t[KTQI_DNG_OFFSET] = d_base.t[(size_t)at_dn->offset];
        for (int cl = 0; cl < 2; ++cl)
            for (int p = 0; p < KTQI_MP_N; ++p)
                if (at_dng->plane[cl][p] >= 0 && at_dn->plane[cl][p] >= 0)
                    dng.t[(size_t)at_dng->plane[cl][p]] = d_base.t[(size_t)at_dn->plane[cl][p]];
        void* d_ew = ew_f32 ? ar.up(ew_f.data(), ew_f.size() * 4) : ar.up(ew_b.data(), ew_b.size() * 2);
        dng.t[KTQI_DNG_EW] = mat_t(d_ew, ew_f32 ? RAD_F32 : RAD_BF16, M, k);
        void* d_y = write_y ? ar.get((size_t)(M * D) * 2) : nullptr;
        if (write_y) dng.t[KTQI_DNG_Y] = mat_t(d_y, RAD_BF16, M, D);
        if (with_sh) {
            dng.t[KTQI_DNG_SH] = mat_t(ar.up(sh_v.data(), sh_v.size() * 2), RAD_BF16, M, D);
            dng.t[KTQI_DNG_SG] = mat_t(ar.up(sg_v.data(), sg_v.size() * 2), RAD_BF16, M, 1);
        }
        void* d_hc = nullptr;
        if (hc > 0) {
            dng.t[KTQI_DNG_INJ] = mat_t(ar.up(inj_v.data(), inj_v.size() * 2), RAD_BF16, M, hc);
            d_hc = ar.up(hc_init.data(), hc_init.size() * 2);
            dng.t[KTQI_DNG_HC_H] = mat_t(d_hc, RAD_BF16, M, hc * D);
        }
        RadArgs sa{};
        sa.p = dng.p.data(); sa.n_p = (int)dng.p.size();
        dng.scratch_bytes = PI.dng->scratch(&sa);
        if (dng.scratch_bytes <= 0) { fail(std::string(name) + ": scratch <= 0"); return; }
        dng.scratch = ar.get((size_t)dng.scratch_bytes);

        auto run_once = [&](std::vector<uint16_t>* out_y, std::vector<uint16_t>* out_hc) -> int {
            if (d_hc) HIPCHECK(hipMemcpy(d_hc, hc_init.data(), hc_init.size() * 2, hipMemcpyHostToDevice));
            const int rc = launch(PI.dng, dng);
            if (rc != RAD_OK) return rc;
            HIPCHECK(hipDeviceSynchronize());
            if (write_y) {
                out_y->resize((size_t)(M * D));
                HIPCHECK(hipMemcpy(out_y->data(), d_y, out_y->size() * 2, hipMemcpyDeviceToHost));
            }
            if (hc > 0) {
                out_hc->resize(hc_init.size());
                HIPCHECK(hipMemcpy(out_hc->data(), d_hc, out_hc->size() * 2, hipMemcpyDeviceToHost));
            }
            return RAD_OK;
        };

        std::vector<uint16_t> y1, y2, hc1, hc2;
        const int rc1 = run_once(&y1, &hc1);
        const int rc2 = run_once(&y2, &hc2);
        if (rc1 != RAD_OK || rc2 != RAD_OK) {
            char s[128]; std::snprintf(s, sizeof s, "%s: launch rc=%d/%d", name, rc1, rc2);
            fail(s); return;
        }
        if ((write_y && y1 != y2) || (hc > 0 && hc1 != hc2)) {
            fail(std::string(name) + ": non-deterministic between repeat launches");
            return;
        }
        auto vec_rel_rms = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double va = bf2f(a[i]), vb = bf2f(b[i]);
                if (!std::isfinite(va)) return 1e9;
                se += (va - vb) * (va - vb);
                sr += vb * vb;
            }
            return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
        };
        if (write_y) {
            const double rms = vec_rel_rms(y1, ref_y);
            worst_y_rms = std::max(worst_y_rms, rms);
            if (rms >= 1.5e-2) {
                char s[160]; std::snprintf(s, sizeof s, "%s: y rel_rms %.4g >= 1.5e-2", name, rms);
                fail(s);
            }
        }
        if (hc > 0) {
            const double rms = vec_rel_rms(hc1, ref_hc);
            worst_hc_rms = std::max(worst_hc_rms, rms);
            if (rms >= 1.5e-2) {
                char s[160]; std::snprintf(s, sizeof s, "%s: hc rel_rms %.4g >= 1.5e-2", name, rms);
                fail(s);
            }
        }
    };

    // Decode & prefill shapes, f32/bf16 ew, shared expert (sigmoid/none), hc=0/4, dropped slots, overflow.
    run_dng_case("DNG f32 plain dec M4",     72, 256, 512,  16, 4,   4, true,  false, false, 0, true,  1.0f, 0);
    run_dng_case("DNG bf16 plain pre M128",  72, 256, 512,  16, 4, 128, false, false, false, 0, true,  1.0f, 7);
    run_dng_case("DNG sh sigmoid M65",       64, 512, 2048, 32, 8,  65, true,  true,  true,  0, true,  1.0f, 11);
    run_dng_case("DNG sh none hc4 y=0 M128", 72, 512, 2048, 32, 8, 128, true,  true,  false, 4, false, 1.0f, 0);
    run_dng_case("DNG qwen4 hc4 sig M129",   72, 512, 2048, 64, 8, 129, true,  true,  true,  4, false, 1.0f, 13);
    run_dng_case("DNG hc4+y both M70",       84, 256, 512,  16, 4,  70, false, true,  true,  4, true,  1.0f, 0);
    run_dng_case("DNG overflow replay M32",  64, 256, 512,   8, 4,  32, true,  true,  true,  4, true,  5e4f, 0);
    run_dng_case("DNG top_k9 no int32 wrap", 64, 256, 512,  18, 9,  24, true,  false, false, 0, true,  8e3f, 0);
    run_dng_case("DNG bm128 M256",           72, 1024, 512, 16, 4, 256, true,  true,  true,  4, true,  1.0f, 9);
    // Finalize w32<8> 2048-wave cliff: M=2048, N=768 -> (2048+7)/8 = 256 WGs * 8 waves = 2048 waves -> padded to 257.
    run_dng_case("DNG cliff fin w32 M2048",  48, 256, 768,   8, 2, 2048, true, false, false, 0, true,  1.0f, 5);
    // KTQI_CB_CUB (K4.5..K8.0) moe_ktq_down_gather for Hy4.1-Flash hc=4 HyperConn + shared expert (I8 prefill + h_rot=1 + bm128).
    run_dng_case("DNG cub K4.5 hc4 M70",     72, 256, 512,  16, 4,  70, true,  true,  false, 4, true,  1.0f, 0, KTQI_CB_CUB);
    run_dng_case("DNG cub K5.5 hc4 y=0 M129",88, 512, 1024, 16, 4, 129, true,  true,  false, 4, false, 1.0f, 7, KTQI_CB_CUB);
    run_dng_case("DNG cub K6.0 bm128 M256",  96, 1024, 512, 16, 4, 256, true,  true,  true,  4, true,  1.0f, 9, KTQI_CB_CUB);

    set_env_opt("KTQI_MOE_MODE", nullptr);
    std::printf("D down_gather: %ld cases (incl. hc=4, shared, drops, overflow, bit-exact repeat); worst rel_rms y %.3g hc %.3g\n",
                n_cases, worst_y_rms, worst_hc_rms);
}

// NemoChonk-Flash-422B suite:
//   1) TP4 WS (W=1792, D=1536, E=512, top_k=10, M=1,4) and TP8 WS (W=896, D=1536, E=512, top_k=10, M=1,4):
//      decode (chain=0 vs chain=1 bit-exact, TP8 up ksn=2, down zero-prep F16) across auto/i8/f16 and ref parity.
//   2) TP8 WS K_down=896 BM=128 (rw=128) vs BM=64 bit-exact parity + down_gather check.
//   3) Ungated 4-class moe_ktq_up_mod4 (uniform and uneven ETP widths, h_rot=0/1, chain=0/1, ref parity).
static void test_flash422b_suite() {
    long n_chain = 0, n_up4 = 0, n_bm128 = 0;
    double worst_h_rms = 0.0, worst_y_rms = 0.0;

    auto check_flash_ws = [&](const char* name, int m, int64_t W, int64_t D, int64_t ne, int64_t k,
                              int64_t ntok, const char* mode_str, bool check_ref) {
        RNG = 0xF422B000ull ^ (uint64_t)(m * 131 + W * 17 + ntok * 31 + ne);
        Case c = make_case(m, W, D, ne, k, ntok, 1, 1, 2, 16, 2, true, true);
        c.has_limit = 1;
        c.limit = 16.0;
        set_env_opt("KTQI_MOE_MODE", mode_str);
        set_env_opt("KTQI_MOE_FORM", nullptr);
        set_env_opt("KTQI_MOE_KSN", nullptr);
        set_env_opt("KTQI_MOE_H_A8", nullptr);
        const DevRun c0 = run_dev(c, false, false, nullptr, false);
        const DevRun c1 = run_dev(c, false, false, nullptr, true);
        set_env_opt("KTQI_MOE_MODE", nullptr);
        if (c0.rc != RAD_OK || c1.rc != RAD_OK) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: launch rc=%d/%d", name, c0.rc, c1.rc);
            fail(s);
            return;
        }
        ++n_chain;
        if (c0.h != c1.h || c0.y != c1.y) {
            char s[192];
            std::snprintf(s, sizeof s, "%s: chain=0 vs chain=1 mismatch", name);
            fail(s);
        }
        if (check_ref) {
            std::vector<uint16_t> h0, y0, h1, y1;
            Case cr = c;
            cr.h_rot = 0;
            if (ref_pair(cr, false, false, &h0, &y0) != RAD_OK) { fail(std::string(name) + ": ref0 failed"); return; }
            cr.h_rot = 1;
            if (ref_pair(cr, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail(std::string(name) + ": ref1 failed"); return; }
            const bool check_rot_h = !case_uses_h_a8(cr, mode_str ? mode_str : "auto");
            const Err eh = check_rot_h ? cmp(c1.h, h1, cr, cr.W, false) : Err{};
            const Err ey = cmp(c1.y, y1, cr, cr.D, true);
            if (check_rot_h) worst_h_rms = std::max(worst_h_rms, eh.rel_rms());
            worst_y_rms = std::max(worst_y_rms, ey.rel_rms());
            const bool strict = mode_str && !std::strcmp(mode_str, "f16");
            const bool ok = strict
                ? (!eh.nbad && !ey.nbad && !eh.zbad && !ey.zbad &&
                   eh.e <= eh.m * (1.0 / 256.0) && ey.e <= ey.m * (1.0 / 128.0))
                : ((!check_rot_h || (!eh.nbad && !eh.zbad && eh.rel_rms() < 3.5e-2)) &&
                   !ey.nbad && !ey.zbad && ey.rel_rms() < 3.5e-2);
            if (!ok) {
                char s[256];
                std::snprintf(s, sizeof s, "%s: ref mismatch h rms %.3g (max %.3g/%.3g) y rms %.3g (max %.3g/%.3g) zbad %ld nbad %ld",
                              name, eh.rel_rms(), eh.e, eh.m, ey.rel_rms(), ey.e, ey.m,
                              eh.zbad + ey.zbad, eh.nbad + ey.nbad);
                fail(s);
            }
        }
    };

    // TP4 WS (N_up=1792 ncb=14, N_dn=1536 ncb=12, E=512, top_k=10):
    // M=1 exercises dng=2 on ncb=12 (60 WGs = 240 waves <= 384, r4dchain enabled);
    // M=4 keeps WS4 un-capped; M=5 (spec=4, T=50 <= 80) exercises zero-prep F16 down.
    check_flash_ws("F422B TP4 WS m32 tok1 auto", 32, 1792, 1536, 512, 10, 1, nullptr, true);
    check_flash_ws("F422B TP4 WS m32 tok4 auto", 32, 1792, 1536, 512, 10, 4, nullptr, true);
    check_flash_ws("F422B TP4 WS m32 tok5 auto", 32, 1792, 1536, 512, 10, 5, nullptr, true);
    check_flash_ws("F422B TP4 WS m32 tok1 f16",  32, 1792, 1536, 512, 10, 1, "f16",   true);
    check_flash_ws("F422B TP4 WS m32 tok4 i8",   32, 1792, 1536, 512, 10, 4, "i8",    true);
    // TP8 WS (N_up=896 ncb=7, N_dn=1536 ncb=12, E=512, top_k=10): M=1 fits un-persistent, M=4 persists.
    check_flash_ws("F422B TP8 WS m48 tok1 auto", 48,  896, 1536, 512, 10, 1, nullptr, true);
    check_flash_ws("F422B TP8 WS m48 tok4 auto", 48,  896, 1536, 512, 10, 4, nullptr, true);
    check_flash_ws("F422B TP8 WS m48 tok1 f16",  48,  896, 1536, 512, 10, 1, "f16",   true);
    check_flash_ws("F422B TP8 WS m48 tok4 i8",   48,  896, 1536, 512, 10, 4, "i8",    true);
    // ne <= NTH find_unit fast path (ne=128 EP4, ne=64 EP8, ne=17 non-multiple of 32), kFuse1Chunk=16
    // (K=1536 and K=2048 single-row FUSE_ROT up decode), MATS==1 moe_prep prefill (nrows>=8 and <8) +
    // hoisted dn_suh, and moe_pass F16 DQ + nrows==1 DOT decode:
    check_flash_ws("F422B EP4 ne128 tok1 auto",  48,  896, 1536, 128, 10, 1, nullptr, true);
    check_flash_ws("F422B EP4 ne128 tok1 f16",   48,  896, 1536, 128, 10, 1, "f16",   true);
    check_flash_ws("F422B EP4 ne128 tok4 f16",   48,  896, 1536, 128, 10, 4, "f16",   true);
    check_flash_ws("F422B EP8 ne64 K2048 auto",  64,  512, 2048,  64,  8, 1, nullptr, true);
    check_flash_ws("F422B ne17 non-mul32 auto",  48,  512, 1536,  17,  4, 2, nullptr, true);
    check_flash_ws("F422B MATS1 prep pre i8",    48,  512, 1536,  16,  8, 40, "i8",   true);

    // TP8 WS K_down=896 BM=128 (rw=128) vs BM=64 bit-exact parity at T=1024 == 64*16.
    {
        RNG = 0xF422B896ull;
        Case cb = make_case(48, 896, 1536, 16, 4, 256, 1, 1, 2, 16, 2, true, true);
        set_env_opt("KTQI_MOE_MODE", "i8");
        set_env_opt("KTQI_MOE_FORM", "prefill");
        const DevRun bm128 = run_dev(cb, false, false, nullptr, false);
        set_env_opt("KTQI_MOE_BM128_MULT", "0");
        const DevRun bm64 = run_dev(cb, false, false, nullptr, false);
        set_env_opt("KTQI_MOE_BM128_MULT", nullptr);
        set_env_opt("KTQI_MOE_FORM", nullptr);
        set_env_opt("KTQI_MOE_MODE", nullptr);
        ++n_bm128;
        if (bm128.rc != RAD_OK || bm64.rc != RAD_OK || bm128.h != bm64.h || bm128.y != bm64.y)
            fail("F422B TP8 WS K_down=896: BM=128 != BM=64");
    }

    // Flash TP4 WS down_gather at K_down=1792, D=1536, E=16, top_k=10, M=4.
    {
        RNG = 0xF422BD60ull;
        Case cd = make_case(48, 1792, 1536, 16, 10, 4, 1, 1, 0, 0, 0, true, true);
        const int64_t T = cd.rt.T, M = cd.rt.n_tok, k = cd.rt.top_k, D = cd.D, W = cd.W;
        const KtqiMoePos* at_dn = ktqi_moe_positions(KTQI_MOE_DOWN);
        const KtqiMoePos* at_dng = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
        set_env_opt("KTQI_MOE_MODE", "i8");
        const DevRun ref_dn = run_dev(cd, false, false, nullptr, false);
        if (ref_dn.rc != RAD_OK) {
            fail("F422B DNG ref_dn rc");
        } else {
            Arena ar;
            void* dh = ar.up(ref_dn.h.data(), ref_dn.h.size() * 2);
            void* dy_dn = ar.get((size_t)(T * D) * 2);
            const RadTensor th = mat_t(dh, RAD_F16, T, W);
            const RadTensor ty_dn = mat_t(dy_dn, RAD_BF16, T, D);
            HostOp hd;
            build_op(cd, KTQI_MOE_DOWN, false, false, th, ty_dn, &hd);
            DevOp d_base;
            if (build_dev(cd, KTQI_MOE_DOWN, false, false, th, ty_dn, ar, &d_base, hd, false, false) != RAD_OK) {
                fail("F422B DNG build_dev down failed");
            } else {
                DevOp dng;
                dng.p = d_base.p;
                dng.p.push_back(RAD_INT("hc", 0));
                dng.p.push_back(RAD_STR("act", "none"));
                dng.t.assign(KTQI_DNG_N_OPD, RadTensor{});
                dng.t[KTQI_DNG_H] = th;
                dng.t[KTQI_DNG_SORTED] = d_base.t[(size_t)at_dn->sorted];
                dng.t[KTQI_DNG_OFFSET] = d_base.t[(size_t)at_dn->offset];
                for (int cl = 0; cl < 2; ++cl)
                    for (int p = 0; p < KTQI_MP_N; ++p)
                        if (at_dng->plane[cl][p] >= 0 && at_dn->plane[cl][p] >= 0)
                            dng.t[(size_t)at_dng->plane[cl][p]] = d_base.t[(size_t)at_dn->plane[cl][p]];
                std::vector<float> ew_f((size_t)(M * k), 0.1f);
                void* d_y = ar.get((size_t)(M * D) * 2);
                dng.t[KTQI_DNG_EW] = mat_t(ar.up(ew_f.data(), ew_f.size() * 4), RAD_F32, M, k);
                dng.t[KTQI_DNG_Y] = mat_t(d_y, RAD_BF16, M, D);
                RadArgs sa{}; sa.p = dng.p.data(); sa.n_p = (int)dng.p.size();
                dng.scratch_bytes = PI.dng->scratch(&sa);
                dng.scratch = ar.get((size_t)dng.scratch_bytes);
                if (launch(PI.dng, dng) != RAD_OK) {
                    fail("F422B DNG launch failed");
                } else {
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<uint16_t> got((size_t)(M * D)), ref_y((size_t)(M * D));
                    HIPCHECK(hipMemcpy(got.data(), d_y, got.size() * 2, hipMemcpyDeviceToHost));
                    std::vector<float> acc((size_t)(M * D), 0.0f);
                    for (int64_t r = cd.rt.off[0]; r < cd.rt.off[(size_t)cd.rt.n_expert]; ++r) {
                        const int32_t sl = cd.rt.sorted[(size_t)r];
                        if (sl < 0) continue;
                        const int64_t tok = sl / k;
                        for (int64_t col = 0; col < D; ++col)
                            acc[(size_t)(tok * D + col)] += 0.1f * bf2f(ref_dn.y[(size_t)(r * D + col)]);
                    }
                    double se = 0.0, sr = 0.0;
                    for (size_t i = 0; i < ref_y.size(); ++i) {
                        const double a = bf2f(got[i]), b = bf2f(f2bf(acc[i]));
                        if (!std::isfinite(a)) { se = 1e9; break; }
                        se += (a - b) * (a - b);
                        sr += b * b;
                    }
                    const double rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
                    if (rms >= 1.5e-2) {
                        char s[128]; std::snprintf(s, sizeof s, "F422B DNG rel_rms %.4g >= 1.5e-2", rms);
                        fail(s);
                    }
                }
            }
        }
        set_env_opt("KTQI_MOE_MODE", nullptr);
    }

    // Ungated 4-class moe_ktq_up_mod4 parity against ktqi_moe_ref_up4 (uniform + uneven ETP widths).
    auto check_up4 = [&](const char* name, int m, const int64_t Nq[4], int64_t D, int64_t ne, int64_t k,
                         int64_t ntok, int h_rot, const char* mode_str) {
        ++n_up4;
        RNG = 0x44C40000ull ^ (uint64_t)(m * 73 + Nq[1] * 11 + ntok * 29 + h_rot * 7);
        const int64_t N_max = std::max({Nq[0], Nq[1], Nq[2], Nq[3]});
        const Routing rt = make_routing(ntok, k, ne, 1, 2, 16, 2);
        const int64_t T = rt.T;
        std::vector<Expert> ex((size_t)ne), dn((size_t)ne);
        const float gs = 12.f / std::sqrt((float)D);
        for (int64_t e = 0; e < ne; ++e) {
            const int64_t Nc = Nq[e & 3];
            ex[(size_t)e] = make_expert(m, Nc, D, false, gs);
            dn[(size_t)e] = make_expert(m, D, Nc, false, 1.0f);
        }
        std::vector<uint16_t> a((size_t)(ntok * D));
        for (auto& x : a) x = f2bf(rndn());

        char rate[16], cbn[] = "mad";
        ktqi_rate_str(m, rate);
        std::vector<RadParam> base_p = {
            RAD_INT("M", ntok), RAD_INT("N", Nq[0]), RAD_INT("K", D),
            RAD_INT("N_1", Nq[1]), RAD_INT("K_1", D),
            RAD_INT("N_2", Nq[2]), RAD_INT("K_2", D),
            RAD_INT("N_3", Nq[3]), RAD_INT("K_3", D),
            RAD_INT("n_expert", ne), RAD_INT("top_k", k),
            RAD_STR("dtype", rate), RAD_STR("codebook", cbn),
            RAD_INT("h_rot", h_rot), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0),
        };
        const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_UP4);

        // Host reference run.
        std::vector<uint16_t> h_ref((size_t)(T * N_max), 0x7E00);
        std::vector<std::vector<const void*>> h_ptrs;
        h_ptrs.reserve(16);
        std::vector<RadTensor> ht((size_t)at->n_opd, RadTensor{});
        ht[KTQI_UP4_A] = mat_t(a.data(), RAD_BF16, ntok, D);
        ht[KTQI_UP4_H] = mat_t(h_ref.data(), RAD_F16, T, N_max);
        ht[KTQI_UP4_SORTED] = vec_t((void*)rt.sorted.data(), RAD_I32, T);
        ht[KTQI_UP4_OFFSET] = vec_t((void*)rt.off.data(), RAD_I32, ne + 1);
        for (int cl = 0; cl < 4; ++cl) {
            const int64_t Nc = Nq[cl];
            const int64_t ent = ktqi_moe_class_entries(ne, 4, cl);
            const int64_t words = ktqi_row_words(D, m);
            for (int p = 0; p < KTQI_MP_N; ++p) {
                const int opd = at->plane[cl][p];
                if (opd < 0 || (p == KTQI_MP_DN_SUH && !h_rot)) continue;
                const bool rec = p == KTQI_MP_RECORD;
                const int64_t numel = rec ? (Nc / 16 * words) : (p == KTQI_MP_SVH ? Nc : (p == KTQI_MP_DN_SUH ? Nc : D));
                h_ptrs.emplace_back();
                for (int64_t j = 0; j < ent; ++j) {
                    const int64_t e = j * 4 + cl;
                    h_ptrs.back().push_back(rec ? (const void*)ex[(size_t)e].rec.data()
                                                : p == KTQI_MP_SUH ? (const void*)ex[(size_t)e].suh.data()
                                                : p == KTQI_MP_SVH ? (const void*)ex[(size_t)e].svh.data()
                                                                   : (const void*)dn[(size_t)e].suh.data());
                }
                RadTensor t{};
                t.dtype = rec ? RAD_U32 : RAD_F16;
                t.rank = rec ? 3 : 2;
                t.shape[0] = ent;
                if (rec) { t.shape[1] = Nc / 16; t.shape[2] = words; t.stride[1] = words; t.stride[2] = 1; }
                else { t.shape[1] = numel; t.stride[1] = 1; }
                t.data = (void*)h_ptrs.back().data();
                t.stride[0] = 0;
                ht[(size_t)opd] = t;
            }
        }
        RadArgs ra{};
        ra.t = ht.data(); ra.n_t = (int)ht.size(); ra.p = base_p.data(); ra.n_p = (int)base_p.size(); ra.world_size = 1;
        if (ktqi_moe_ref_launch(&ra, KTQI_MOE_UP4) != RAD_OK) {
            fail(std::string(name) + ": ref failed");
            return;
        }

        // Device run (chain=0 and chain=1).
        Arena ar;
        void* dx = ar.up(a.data(), a.size() * 2);
        std::vector<uint16_t> h_init((size_t)(T * N_max), 0x7E00);
        void* dh = ar.up(h_init.data(), h_init.size() * 2);
        DevOp dop;
        dop.p = base_p;
        dop.t.assign((size_t)at->n_opd, RadTensor{});
        dop.t[KTQI_UP4_A] = mat_t(dx, RAD_BF16, ntok, D);
        dop.t[KTQI_UP4_H] = mat_t(dh, RAD_F16, T, N_max);
        dop.t[KTQI_UP4_SORTED] = vec_t(ar.up(rt.sorted.data(), (size_t)T * 4), RAD_I32, T);
        dop.t[KTQI_UP4_OFFSET] = vec_t(ar.up(rt.off.data(), (size_t)(ne + 1) * 4), RAD_I32, ne + 1);
        for (int cl = 0; cl < 4; ++cl) {
            const int64_t Nc = Nq[cl];
            const int64_t ent = ktqi_moe_class_entries(ne, 4, cl);
            RadEncoding enc_u{}, enc_d{};
            if (ktqi_encoding_make(m, KTQI_CB_MAD, 0, Nc, D, &enc_u) != RAD_OK ||
                ktqi_encoding_make(m, KTQI_CB_MAD, 0, D, Nc, &enc_d) != RAD_OK) {
                fail(std::string(name) + ": encoding_make failed");
                return;
            }
            for (int p = 0; p < KTQI_MP_N; ++p) {
                const int opd = at->plane[cl][p];
                if (opd < 0 || (p == KTQI_MP_DN_SUH && !h_rot)) continue;
                const bool rec = p == KTQI_MP_RECORD;
                const RadEncoding* enc = p == KTQI_MP_DN_SUH ? &enc_d : &enc_u;
                const int plane = rec ? KTQI_PLANE_RECORD : p == KTQI_MP_SVH ? KTQI_PLANE_SVH : KTQI_PLANE_SUH;
                std::vector<void*> ptrs((size_t)ent);
                RadLayout L{};
                for (int64_t j = 0; j < ent; ++j) {
                    const int64_t e = j * 4 + cl;
                    const void* src = rec ? (const void*)ex[(size_t)e].rec.data()
                                          : p == KTQI_MP_SUH ? (const void*)ex[(size_t)e].suh.data()
                                          : p == KTQI_MP_SVH ? (const void*)ex[(size_t)e].svh.data()
                                                             : (const void*)dn[(size_t)e].suh.data();
                    const int64_t numel = rec ? 0 : (p == KTQI_MP_SUH ? D : Nc);
                    RadTensor pl = rec ? mat_t((void*)src, RAD_U32, Nc / 16, ktqi_row_words(D, m))
                                       : p == KTQI_MP_SVH ? mat_t((void*)src, RAD_F16, numel, 1)
                                                          : mat_t((void*)src, RAD_F16, 1, numel);
                    int sel = plane;
                    if (PI.up4->layout(dop.p.data(), (int)dop.p.size(), opd, enc, &sel, &pl, 1, &L) != RAD_OK) {
                        fail(std::string(name) + ": layout failed");
                        return;
                    }
                    std::vector<char> buf((size_t)L.bytes);
                    if (PI.up4->relayout(dop.p.data(), (int)dop.p.size(), opd, enc, &sel, &pl, 1, buf.data(), L.bytes) != RAD_OK) {
                        fail(std::string(name) + ": relayout failed");
                        return;
                    }
                    ptrs[(size_t)j] = ar.up(buf.data(), buf.size());
                }
                RadTensor t{};
                t.dtype = L.dtype; t.rank = 1 + L.rank; t.shape[0] = ent;
                for (uint32_t r = 0; r < L.rank; ++r) t.shape[1 + r] = L.shape[r];
                for (int r = (int)L.rank, acc = 1; r >= 1; --r) { t.stride[r] = acc; acc *= (int)t.shape[r]; }
                t.data = ar.up(ptrs.data(), ptrs.size() * sizeof(void*));
                t.stride[0] = 0;
                dop.t[(size_t)opd] = t;
            }
        }
        RadArgs sa{}; sa.p = dop.p.data(); sa.n_p = (int)dop.p.size();
        dop.scratch_bytes = PI.up4->scratch(&sa);
        if (dop.scratch_bytes <= 0) { fail(std::string(name) + ": scratch <= 0"); return; }
        dop.scratch = ar.get((size_t)dop.scratch_bytes);

        set_env_opt("KTQI_MOE_MODE", mode_str);
        std::vector<uint16_t> h0((size_t)(T * N_max)), h1((size_t)(T * N_max));
        int rc0 = launch(PI.up4, dop);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(h0.data(), dh, h0.size() * 2, hipMemcpyDeviceToHost));
        HIPCHECK(hipMemcpy(dh, h_init.data(), h_init.size() * 2, hipMemcpyHostToDevice));
        DevOp dop1 = dop;
        dop1.p.push_back(RAD_INT("chain", 1));
        int rc1 = launch(PI.up4, dop1);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(h1.data(), dh, h1.size() * 2, hipMemcpyDeviceToHost));
        set_env_opt("KTQI_MOE_MODE", nullptr);
        if (rc0 != RAD_OK || rc1 != RAD_OK) {
            char s[128]; std::snprintf(s, sizeof s, "%s: launch rc=%d/%d", name, rc0, rc1);
            fail(s); return;
        }
        if (h0 != h1) fail(std::string(name) + ": chain=0 vs chain=1 mismatch");

        // Compare [0, N_max) for dropped/unowned rows and [0, Nq[e%4]) for live rows.
        double max_e = 0.0, max_m = 0.0, se = 0.0, sr = 0.0;
        long zbad = 0, nbad = 0;
        for (int64_t r = 0; r < T; ++r) {
            if (r < rt.off[0]) {
                for (int64_t col = 0; col < N_max; ++col)
                    zbad += h1[(size_t)(r * N_max + col)] != h_ref[(size_t)(r * N_max + col)];
                continue;
            }
            const bool zero = r >= rt.off[(size_t)ne] || rt.sorted[(size_t)r] < 0;
            int64_t w_live = N_max;
            if (!zero) {
                for (int64_t e = 0; e < ne; ++e)
                    if (r >= rt.off[(size_t)e] && r < rt.off[(size_t)e + 1]) { w_live = Nq[e & 3]; break; }
            }
            for (int64_t col = 0; col < N_max; ++col) {
                const uint16_t gv = h1[(size_t)(r * N_max + col)], rv = h_ref[(size_t)(r * N_max + col)];
                if (zero || col >= w_live) {
                    if (zero) zbad += gv != 0;
                    continue;
                }
                const double a_v = h2f(gv), b_v = h2f(rv);
                if (!std::isfinite(a_v)) { ++nbad; max_e = 1e30; continue; }
                const double d = std::fabs(a_v - b_v);
                if (d > max_e) max_e = d;
                if (std::fabs(b_v) > max_m) max_m = std::fabs(b_v);
                se += d * d;
                sr += b_v * b_v;
            }
        }
        const double rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
        const bool strict = mode_str && !std::strcmp(mode_str, "f16");
        const bool ok = strict ? (!nbad && !zbad && max_e <= max_m * (1.0 / 256.0))
                               : (!nbad && !zbad && rms < 3.5e-2);
        if (!ok) {
            char s[224];
            std::snprintf(s, sizeof s, "%s: rms %.3g max %.3g/%.3g zbad %ld nbad %ld", name, rms, max_e, max_m, zbad, nbad);
            fail(s);
        }
    };

    const int64_t nq_unif[4] = {1792, 1792, 1792, 1792};
    const int64_t nq_uneven[4] = {1792, 1664, 1792, 1536};
    check_up4("F422B up4 uniform m48 tok1 hrot0 f16", 48, nq_unif,   1536, 16, 4, 1, 0, "f16");
    check_up4("F422B up4 uniform m48 tok4 hrot1 auto",48, nq_unif,   1536, 16, 4, 4, 1, nullptr);
    check_up4("F422B up4 uneven  m48 tok4 hrot1 f16", 48, nq_uneven, 1536, 16, 4, 4, 1, "f16");
    check_up4("F422B up4 uneven  m40 tok4 hrot1 i8",  40, nq_uneven, 1536, 16, 4, 4, 1, "i8");

    // 4) Live gfx1201 Ragged-KTQ-v1 (moe_ktq_up_ragged -> moe_ktq_down_ragged) parity vs moe_ref.c
    //    across 2 chunks, mixed per-expert W_e, h_rot=0/1, chain=0 vs chain=1, decode + prefill.
    long n_rk = 0, n_rk_ep = 0, n_rk_pre = 0, n_dn_rkg = 0;
    auto check_ragged = [&](const char* name, int m_up, int m_dn, int64_t D,
                            const std::vector<int32_t>& W_exp, int64_t chunk_exp,
                            int64_t k, int64_t ntok, int h_rot, const char* mode_str) {
        ++n_rk;
        const int64_t ne = (int64_t)W_exp.size();
        const int64_t nc = ne / chunk_exp;
        int64_t max_W = 0;
        for (int32_t w : W_exp) if (w > max_W) max_W = w;
        const int64_t h_pitch = max_W + 128;
        RNG = 0x9A66ED1201ull ^ (uint64_t)(m_up * 31 + m_dn * 17 + D + ntok * 7 + h_rot * 3);
        Case base = make_case(m_up, max_W, D, ne, k, ntok, 0, 1, 1, 15, 2, true, true);
        const int64_t T = base.rt.T;
        std::vector<Expert> ups(ne), dns(ne);
        for (int64_t e = 0; e < ne; ++e) {
            Case cu = make_case(m_up, W_exp[(size_t)e], D, 1, 1, 1, 0, 1, 0, 0, 0, true, true);
            Case cd = make_case(m_dn, W_exp[(size_t)e], D, 1, 1, 1, 0, 1, 0, 0, 0, true, true);
            ups[(size_t)e] = std::move(cu.gu[0]);
            dns[(size_t)e] = std::move(cd.dn[0]);
        }
        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc;
            std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < chunk_exp; ++el) {
                const int64_t e = ci * chunk_exp + el;
                wc.push_back(W_exp[(size_t)e]);
                eu.push_back(&ups[(size_t)e]);
                ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, m_up, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, m_dn, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }

        char dt_up[16], dt_dn[16];
        ktqi_rate_str(m_up, dt_up);
        ktqi_rate_str(m_dn, dt_dn);
        const double lim = 16.0;
        std::vector<RadParam> pu = {
            RAD_INT("M", ntok), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
            RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
            RAD_STR("dtype", dt_up), RAD_STR("codebook", "mad"),
            RAD_INT("h_rot", h_rot), RAD_STR("act", "relu2"), RAD_F64("limit", lim)
        };
        std::vector<RadParam> pd = {
            RAD_INT("M", ntok), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
            RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
            RAD_STR("dtype", dt_dn), RAD_STR("codebook", "mad"), RAD_INT("h_rot", h_rot)
        };

        // Host reference via moe_ref.c ragged path.
        std::vector<uint16_t> h_ref((size_t)(T * h_pitch), 0), y_ref((size_t)(T * D), 0);
        {
            RadTensor ou[KTQI_UPRK_N_OPD] = {};
            ou[KTQI_UPRK_A]      = mat_t(base.a.data(), RAD_BF16, ntok, D);
            ou[KTQI_UPRK_SORTED] = vec_t(base.rt.sorted.data(), RAD_I32, T);
            ou[KTQI_UPRK_OFFSET] = vec_t(base.rt.off.data(), RAD_I32, ne + 1);
            for (int64_t ci = 0; ci < nc; ++ci) {
                ou[KTQI_UPRK_UP(ci)] = mk_rk_t(up_h[(size_t)ci].ptr, &up_sh[(size_t)(ci * 3)]);
                if (h_rot) ou[KTQI_UPRK_DN(ci)] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
            }
            ou[KTQI_UPRK_H] = mat_t(h_ref.data(), RAD_F16, T, h_pitch);
            RadArgs au{}; au.p = pu.data(); au.n_p = (int)pu.size(); au.t = ou; au.n_t = KTQI_UPRK_N_OPD;
            if (ktqi_moe_ref_up_rk(&au, nullptr) != RAD_OK) { fail(std::string(name) + ": ref up failed"); return; }

            RadTensor od[KTQI_DNRK_N_OPD] = {};
            od[KTQI_DNRK_H]      = mat_t(h_ref.data(), RAD_F16, T, h_pitch);
            od[KTQI_DNRK_SORTED] = vec_t(base.rt.sorted.data(), RAD_I32, T);
            od[KTQI_DNRK_OFFSET] = vec_t(base.rt.off.data(), RAD_I32, ne + 1);
            for (int64_t ci = 0; ci < nc; ++ci)
                od[KTQI_DNRK_DN0 + ci] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
            od[KTQI_DNRK_Y] = mat_t(y_ref.data(), RAD_BF16, T, D);
            RadArgs ad{}; ad.p = pd.data(); ad.n_p = (int)pd.size(); ad.t = od; ad.n_t = KTQI_DNRK_N_OPD;
            if (ktqi_moe_ref_dn_rk(&ad, nullptr) != RAD_OK) { fail(std::string(name) + ": ref dn failed"); return; }
        }

        // Device upload & launch (chain=0 and chain=1).
        Arena ar;
        void* d_a = ar.up(base.a.data(), base.a.size() * 2);
        void* d_s = ar.up(base.rt.sorted.data(), (size_t)T * 4);
        void* d_o = ar.up(base.rt.off.data(), (size_t)(ne + 1) * 4);
        void* d_h = ar.get((size_t)(T * h_pitch) * 2);
        void* d_y = ar.get((size_t)(T * D) * 2);
        std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
        for (int64_t ci = 0; ci < nc; ++ci) {
            d_up[(size_t)ci] = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            d_dn[(size_t)ci] = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
        }

        DevOp du{}, dd{};
        du.p = pu;
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A]      = mat_t(d_a, RAD_BF16, ntok, D);
        du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
        du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        for (int64_t ci = 0; ci < nc; ++ci) {
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
            if (h_rot) du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        }
        du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);

        dd.p = pd;
        dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
        dd.t[KTQI_DNRK_H]      = mat_t(d_h, RAD_F16, T, h_pitch);
        dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
        dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        for (int64_t ci = 0; ci < nc; ++ci)
            dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);

        set_env_opt("KTQI_MOE_MODE", mode_str);
        if (PI.up_rk->scratch) {
            RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
            du.scratch_bytes = PI.up_rk->scratch(&sa);
            if (du.scratch_bytes > 0) du.scratch = ar.get((size_t)du.scratch_bytes);
        }
        if (PI.dn_rk->scratch) {
            RadArgs sa{}; sa.p = dd.p.data(); sa.n_p = (int)dd.p.size();
            dd.scratch_bytes = PI.dn_rk->scratch(&sa);
            if (dd.scratch_bytes > 0) dd.scratch = ar.get((size_t)dd.scratch_bytes);
        }

        std::vector<uint16_t> h0((size_t)(T * h_pitch)), y0((size_t)(T * D));
        std::vector<uint16_t> h1((size_t)(T * h_pitch)), y1((size_t)(T * D));
        HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * h_pitch) * 2));
        HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
        int rc_u0 = launch(PI.up_rk, du);
        int rc_d0 = launch(PI.dn_rk, dd);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(h0.data(), d_h, h0.size() * 2, hipMemcpyDeviceToHost));
        HIPCHECK(hipMemcpy(y0.data(), d_y, y0.size() * 2, hipMemcpyDeviceToHost));

        DevOp du1 = du, dd1 = dd;
        du1.p.push_back(RAD_INT("chain", 1));
        dd1.p.push_back(RAD_INT("chain", 1));
        HIPCHECK(hipMemset(d_h, 0xA5, (size_t)(T * h_pitch) * 2));
        HIPCHECK(hipMemset(d_y, 0xA5, (size_t)(T * D) * 2));
        int rc_u1 = launch(PI.up_rk, du1);
        int rc_d1 = launch(PI.dn_rk, dd1);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(h1.data(), d_h, h1.size() * 2, hipMemcpyDeviceToHost));
        HIPCHECK(hipMemcpy(y1.data(), d_y, y1.size() * 2, hipMemcpyDeviceToHost));
        set_env_opt("KTQI_MOE_MODE", nullptr);

        if (rc_u0 != RAD_OK || rc_d0 != RAD_OK || rc_u1 != RAD_OK || rc_d1 != RAD_OK) {
            char s[160];
            std::snprintf(s, sizeof s, "%s: launch rc=%d/%d/%d/%d", name, rc_u0, rc_d0, rc_u1, rc_d1);
            fail(s); return;
        }
        const char* ha_env = std::getenv("KTQI_MOE_H_A8");
        const bool ha8_on = !(ha_env && ha_env[0] == '0' && !ha_env[1]);
        const bool is_pre = ktqi_moe_rw_for_exp(T, k, ne, 0) != 16;
        const bool mode_i8 = mode_str
            ? !std::strcmp(mode_str, "i8")
            : (is_pre && (max_W >= 1024 ? (T >= 512) : (T >= 128)));
        const bool rk_ha8 = ha8_on && h_rot != 0 && is_pre && mode_i8;
        long ch_ybad = 0, ch_hbad = 0, pre_bad = 0, trail_h_touch = 0;
        for (int64_t r = 0; r < base.rt.off[0]; ++r) {
            for (int64_t col = 0; col < D; ++col)
                pre_bad += (y0[(size_t)(r * D + col)] != 0x5A5Au) || (y1[(size_t)(r * D + col)] != 0xA5A5u);
            for (int64_t col = 0; col < h_pitch; ++col)
                pre_bad += (h0[(size_t)(r * h_pitch + col)] != 0x5A5Au) || (h1[(size_t)(r * h_pitch + col)] != 0xA5A5u);
        }
        for (int64_t r = base.rt.off[0]; r < T; ++r) {
            for (int64_t col = 0; col < D; ++col)
                ch_ybad += (y0[(size_t)(r * D + col)] != y1[(size_t)(r * D + col)]);
            if (r >= base.rt.off[(size_t)ne]) {
                // up_ragged intentionally skips zeroing unowned trailing rows of b_xih.
                for (int64_t col = 0; col < h_pitch; ++col)
                    trail_h_touch += (h0[(size_t)(r * h_pitch + col)] != 0x5A5Au) ||
                                     (h1[(size_t)(r * h_pitch + col)] != 0xA5A5u);
                continue;
            }
            int64_t w_live = max_W;
            for (int64_t e = 0; e < ne; ++e)
                if (r >= base.rt.off[(size_t)e] && r < base.rt.off[(size_t)e + 1]) { w_live = W_exp[(size_t)e]; break; }
            const int64_t h_u16_live = rk_ha8 ? ((w_live + 4 * (w_live / 128)) / 2) : w_live;
            for (int64_t col = 0; col < h_u16_live; ++col) {
                ch_hbad += (h0[(size_t)(r * h_pitch + col)] != h1[(size_t)(r * h_pitch + col)]);
                if (base.rt.sorted[(size_t)r] < 0) ch_hbad += (h1[(size_t)(r * h_pitch + col)] != 0);
            }
        }
        if (pre_bad) fail(std::string(name) + ": overwrote rows before offset[0]");
        if (trail_h_touch) fail(std::string(name) + ": up_ragged unexpectedly wrote unowned trailing b_xih rows");
        if (ch_ybad) fail(std::string(name) + ": chain=0 vs chain=1 y mismatch");
        if (ch_hbad) fail(std::string(name) + ": chain=0 vs chain=1 h mismatch");

        double se = 0.0, sr = 0.0, max_e = 0.0, max_m = 0.0;
        long zbad = 0, nbad = 0;
        for (int64_t r = base.rt.off[0]; r < T; ++r) {
            const bool zero = r >= base.rt.off[(size_t)ne] || base.rt.sorted[(size_t)r] < 0;
            for (int64_t col = 0; col < D; ++col) {
                const uint16_t gv = y1[(size_t)(r * D + col)], rv = y_ref[(size_t)(r * D + col)];
                if (zero) { zbad += (gv != 0); continue; }
                const double av = bf2f(gv), bv = bf2f(rv);
                if (!std::isfinite(av)) { ++nbad; max_e = 1e30; continue; }
                const double d = std::fabs(av - bv);
                if (d > max_e) max_e = d;
                if (std::fabs(bv) > max_m) max_m = std::fabs(bv);
                se += d * d;
                sr += bv * bv;
            }
        }
        const double rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
        if (rms > worst_y_rms) worst_y_rms = rms;
        const bool strict = mode_str && !std::strcmp(mode_str, "f16");
        const bool ok = strict ? (!nbad && !zbad && max_e <= max_m * (1.0 / 128.0))
                               : (!nbad && !zbad && rms < 3.5e-2);
        if (!ok) {
            char s[224];
            std::snprintf(s, sizeof s, "%s: y rms %.3g max %.3g/%.3g zbad %ld nbad %ld",
                          name, rms, max_e, max_m, zbad, nbad);
            fail(s);
        }
    };
    const std::vector<int32_t> rk_w_small = { 128, 256, 384, 512, 256, 512, 128, 384 };
    const std::vector<int32_t> rk_w_flash = { 256, 512, 1024, 1536, 512, 1280, 256, 768 };
    check_ragged("F422B ragged m32/40 D256 tok4 hrot1 f16",   32, 40,  256, rk_w_small, 4, 2,  4, 1, "f16");
    check_ragged("F422B ragged m32/40 D256 tok4 hrot0 f16",   32, 40,  256, rk_w_small, 4, 2,  4, 0, "f16");
    check_ragged("F422B ragged m32/40 D1536 tok4 hrot1 auto", 32, 40, 1536, rk_w_flash, 4, 4,  4, 1, nullptr);
    check_ragged("F422B ragged m32/40 D1536 tok32 hrot1 auto",32, 40, 1536, rk_w_flash, 4, 4, 32, 1, nullptr);
    check_ragged("F422B ragged m32/40 D1536 tok32 hrot1 i8",  32, 40, 1536, rk_w_flash, 4, 4, 32, 1, "i8");

    // 5) EP4 Ragged-KTQ-v1 decode parity:
    //    - down_ragged zero-prep F16 (T <= 80, h_rot=1, AUTO) vs DOT and host ref
    //    - chain=0 vs chain=1 bit-exact across AUTO/DOT/I8/F16 at M=1, 4, 5 (spec=4, T=50)
    //    - EP4 25% active slots and mixed W_e (incl. odd 1664, max 7168)
    //    - b_xih trailing unowned rows remain untouched while y trailing rows are strictly zero
    auto check_ragged_ep_decode = [&](const char* name, int m_up, int m_dn, int64_t D,
                                      const std::vector<int32_t>& W_exp, int64_t chunk_exp,
                                      int64_t k, int64_t ntok, int ep_world, int h_rot) {
        ++n_rk_ep;
        const int64_t ne = (int64_t)W_exp.size();
        const int64_t nc = ne / chunk_exp;
        int64_t max_W = 0;
        for (int32_t w : W_exp) if (w > max_W) max_W = w;
        const int64_t h_pitch = max_W;
        RNG = 0xE94D0001ull ^ (uint64_t)(m_up * 43 + m_dn * 29 + ntok * 13 + h_rot * 7 + ne);
        Routing rt = make_ep_routing(ntok, k, ne, ep_world, 0, ntok >= 4 ? 1 : 0);
        if (ep_world > 1 && ntok == 1) {
            for (int tries = 0; tries < 32 && rt.off[(size_t)ne] < 2; ++tries)
                rt = make_ep_routing(ntok, k, ne, ep_world, 0, 0);
        }
        const int64_t T = rt.T;
        std::vector<uint16_t> a((size_t)(ntok * D));
        for (auto& x : a) x = f2bf(rndn());
        std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
        const float gs = 12.f / std::sqrt((float)D);
        for (int64_t e = 0; e < ne; ++e) {
            const float ds = 12.f / std::sqrt((float)W_exp[(size_t)e]);
            ups[(size_t)e] = make_expert(m_up, W_exp[(size_t)e], D, false, gs);
            dns[(size_t)e] = make_expert(m_dn, D, W_exp[(size_t)e], false, ds);
        }
        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc;
            std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < chunk_exp; ++el) {
                const int64_t e = ci * chunk_exp + el;
                wc.push_back(W_exp[(size_t)e]);
                eu.push_back(&ups[(size_t)e]);
                ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, m_up, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, m_dn, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }

        char dt_up[16], dt_dn[16];
        ktqi_rate_str(m_up, dt_up);
        ktqi_rate_str(m_dn, dt_dn);
        std::vector<RadParam> pu = {
            RAD_INT("M", ntok), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
            RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
            RAD_STR("dtype", dt_up), RAD_STR("codebook", "mad"),
            RAD_INT("h_rot", h_rot), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0)
        };
        std::vector<RadParam> pd = {
            RAD_INT("M", ntok), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
            RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
            RAD_STR("dtype", dt_dn), RAD_STR("codebook", "mad"), RAD_INT("h_rot", h_rot)
        };

        std::vector<uint16_t> h_ref((size_t)(T * h_pitch), 0), y_ref((size_t)(T * D), 0);
        {
            RadTensor ou[KTQI_UPRK_N_OPD] = {};
            ou[KTQI_UPRK_A]      = mat_t(a.data(), RAD_BF16, ntok, D);
            ou[KTQI_UPRK_SORTED] = vec_t(rt.sorted.data(), RAD_I32, T);
            ou[KTQI_UPRK_OFFSET] = vec_t(rt.off.data(), RAD_I32, ne + 1);
            for (int64_t ci = 0; ci < nc; ++ci) {
                ou[KTQI_UPRK_UP(ci)] = mk_rk_t(up_h[(size_t)ci].ptr, &up_sh[(size_t)(ci * 3)]);
                if (h_rot) ou[KTQI_UPRK_DN(ci)] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
            }
            ou[KTQI_UPRK_H] = mat_t(h_ref.data(), RAD_F16, T, h_pitch);
            RadArgs au{}; au.p = pu.data(); au.n_p = (int)pu.size(); au.t = ou; au.n_t = KTQI_UPRK_N_OPD;
            if (ktqi_moe_ref_up_rk(&au, nullptr) != RAD_OK) { fail(std::string(name) + ": ref up failed"); return; }
            RadTensor od[KTQI_DNRK_N_OPD] = {};
            od[KTQI_DNRK_H]      = mat_t(h_ref.data(), RAD_F16, T, h_pitch);
            od[KTQI_DNRK_SORTED] = vec_t(rt.sorted.data(), RAD_I32, T);
            od[KTQI_DNRK_OFFSET] = vec_t(rt.off.data(), RAD_I32, ne + 1);
            for (int64_t ci = 0; ci < nc; ++ci)
                od[KTQI_DNRK_DN0 + ci] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
            od[KTQI_DNRK_Y] = mat_t(y_ref.data(), RAD_BF16, T, D);
            RadArgs ad{}; ad.p = pd.data(); ad.n_p = (int)pd.size(); ad.t = od; ad.n_t = KTQI_DNRK_N_OPD;
            if (ktqi_moe_ref_dn_rk(&ad, nullptr) != RAD_OK) { fail(std::string(name) + ": ref dn failed"); return; }
        }

        Arena ar;
        void* d_a = ar.up(a.data(), a.size() * 2);
        void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
        void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
        void* d_h = ar.get((size_t)(T * h_pitch) * 2);
        void* d_y = ar.get((size_t)(T * D) * 2);
        std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
        for (int64_t ci = 0; ci < nc; ++ci) {
            d_up[(size_t)ci] = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            d_dn[(size_t)ci] = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
        }

        DevOp du{}, dd{};
        du.p = pu;
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A]      = mat_t(d_a, RAD_BF16, ntok, D);
        du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
        du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        for (int64_t ci = 0; ci < nc; ++ci) {
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
            if (h_rot) du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        }
        du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);

        dd.p = pd;
        dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
        dd.t[KTQI_DNRK_H]      = mat_t(d_h, RAD_F16, T, h_pitch);
        dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
        dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        for (int64_t ci = 0; ci < nc; ++ci)
            dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);

        // Size scratch to cover both DOT and AUTO (F16 decode K-split partials) so every mode fits.
        {
            RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
            RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
            set_env_opt("KTQI_MOE_MODE", "dot");
            const int64_t su_dot = PI.up_rk->scratch(&sa);
            const int64_t sd_dot = PI.dn_rk->scratch(&sd);
            set_env_opt("KTQI_MOE_MODE", nullptr);
            const int64_t su_auto = PI.up_rk->scratch(&sa);
            const int64_t sd_auto = PI.dn_rk->scratch(&sd);
            du.scratch_bytes = std::max(su_dot, su_auto);
            dd.scratch_bytes = std::max(sd_dot, sd_auto);
            if (du.scratch_bytes > 0) du.scratch = ar.get((size_t)du.scratch_bytes);
            if (dd.scratch_bytes > 0) dd.scratch = ar.get((size_t)dd.scratch_bytes);
        }

        auto run_pair = [&](const char* mode_s, bool ch, uint8_t poison,
                            std::vector<uint16_t>* oh, std::vector<uint16_t>* oy) -> int {
            set_env_opt("KTQI_MOE_MODE", mode_s);
            DevOp uo = du, do_ = dd;
            if (ch) { uo.p.push_back(RAD_INT("chain", 1)); do_.p.push_back(RAD_INT("chain", 1)); }
            HIPCHECK(hipMemset(d_h, poison, (size_t)(T * h_pitch) * 2));
            HIPCHECK(hipMemset(d_y, poison, (size_t)(T * D) * 2));
            int ru = launch(PI.up_rk, uo);
            int rd = launch(PI.dn_rk, do_);
            HIPCHECK(hipDeviceSynchronize());
            oh->resize((size_t)(T * h_pitch));
            oy->resize((size_t)(T * D));
            HIPCHECK(hipMemcpy(oh->data(), d_h, oh->size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(oy->data(), d_y, oy->size() * 2, hipMemcpyDeviceToHost));
            return ru != RAD_OK ? ru : rd;
        };
        auto cmp_owned_h = [&](const std::vector<uint16_t>& ha, const std::vector<uint16_t>& hb) -> long {
            long bad = 0;
            for (int64_t e = 0; e < ne; ++e)
                for (int64_t r = rt.off[(size_t)e]; r < rt.off[(size_t)e + 1]; ++r)
                    for (int64_t col = 0; col < W_exp[(size_t)e]; ++col)
                        bad += ha[(size_t)(r * h_pitch + col)] != hb[(size_t)(r * h_pitch + col)];
            return bad;
        };
        auto check_y_ref = [&](const char* tag, const std::vector<uint16_t>& yg, const std::vector<uint16_t>& yr,
                               bool strict) {
            double se = 0.0, sr = 0.0, max_e = 0.0, max_m = 0.0;
            long zbad = 0, nbad = 0;
            for (int64_t r = 0; r < T; ++r) {
                const bool zero = r >= rt.off[(size_t)ne] || rt.sorted[(size_t)r] < 0;
                for (int64_t col = 0; col < D; ++col) {
                    const uint16_t gv = yg[(size_t)(r * D + col)], rv = yr[(size_t)(r * D + col)];
                    if (zero) { zbad += (gv != 0); continue; }
                    const double av = bf2f(gv), bv = bf2f(rv);
                    if (!std::isfinite(av)) { ++nbad; max_e = 1e30; continue; }
                    const double d = std::fabs(av - bv);
                    if (d > max_e) max_e = d;
                    if (std::fabs(bv) > max_m) max_m = std::fabs(bv);
                    se += d * d;
                    sr += bv * bv;
                }
            }
            const double rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
            if (rms > worst_y_rms) worst_y_rms = rms;
            const bool ok = strict ? (!nbad && !zbad && max_e <= max_m * (1.0 / 128.0))
                                   : (!nbad && !zbad && rms < 3.5e-2);
            if (!ok) {
                char s[240];
                std::snprintf(s, sizeof s, "%s (%s): y rms %.3g max %.3g/%.3g zbad %ld nbad %ld",
                              name, tag, rms, max_e, max_m, zbad, nbad);
                fail(s);
            }
        };

        std::vector<uint16_t> ha_ch0, ya_ch0, ha_ch1, ya_ch1;
        std::vector<uint16_t> hd_ch0, yd_ch0, hd_ch1, yd_ch1;
        std::vector<uint16_t> hi_ch0, yi_ch0, hi_ch1, yi_ch1;
        std::vector<uint16_t> hf_ch0, yf_ch0, hf_ch1, yf_ch1;
        int rc = 0;
        rc |= run_pair(nullptr, false, 0x5A, &ha_ch0, &ya_ch0);
        rc |= run_pair(nullptr, true,  0xA5, &ha_ch1, &ya_ch1);
        rc |= run_pair("dot",   false, 0x5A, &hd_ch0, &yd_ch0);
        rc |= run_pair("dot",   true,  0xA5, &hd_ch1, &yd_ch1);
        rc |= run_pair("i8",    false, 0x5A, &hi_ch0, &yi_ch0);
        rc |= run_pair("i8",    true,  0xA5, &hi_ch1, &yi_ch1);
        rc |= run_pair("f16",   false, 0x5A, &hf_ch0, &yf_ch0);
        rc |= run_pair("f16",   true,  0xA5, &hf_ch1, &yf_ch1);
        set_env_opt("KTQI_MOE_MODE", nullptr);
        if (rc != RAD_OK) { fail(std::string(name) + ": launch failed"); return; }

        // Check b_xih trailing unowned rows stayed untouched (poison 0xA5A5 in ha_ch1).
        long trail_touch = 0;
        for (int64_t r = rt.off[(size_t)ne]; r < T; ++r)
            for (int64_t col = 0; col < h_pitch; ++col)
                trail_touch += (ha_ch1[(size_t)(r * h_pitch + col)] != 0xA5A5u);
        if (trail_touch) fail(std::string(name) + ": up_ragged wrote trailing unowned b_xih rows");

        if (ya_ch0 != ya_ch1 || cmp_owned_h(ha_ch0, ha_ch1) != 0)
            fail(std::string(name) + ": AUTO chain=0 vs chain=1 mismatch");
        if (yd_ch0 != yd_ch1 || cmp_owned_h(hd_ch0, hd_ch1) != 0)
            fail(std::string(name) + ": DOT chain=0 vs chain=1 mismatch");
        if (yi_ch0 != yi_ch1 || cmp_owned_h(hi_ch0, hi_ch1) != 0)
            fail(std::string(name) + ": I8 chain=0 vs chain=1 mismatch");
        if (yf_ch0 != yf_ch1 || cmp_owned_h(hf_ch0, hf_ch1) != 0)
            fail(std::string(name) + ": F16 chain=0 vs chain=1 mismatch");

        check_y_ref("auto_zero_prep_f16 vs ref", ya_ch1, y_ref, false);
        check_y_ref("auto_zero_prep_f16 vs dot", ya_ch1, yd_ch1, false);
        check_y_ref("i8 vs ref",                 yi_ch1, y_ref, false);
        check_y_ref("f16 strict vs ref",         yf_ch1, y_ref, true);
    };

    const std::vector<int32_t> rk_w_ep4 = {
        1664, 1792, 2560, 3840, 5120, 7168, 1664, 2688,
        1664, 3840, 1792, 7168, 1664, 5120, 2560, 1664
    };
    check_ragged_ep_decode("F422B EP4 ragged dec M1 hrot1", 32, 32, 1536, rk_w_ep4, 8, 10, 1, 4, 1);
    check_ragged_ep_decode("F422B EP4 ragged dec M4 hrot1", 32, 32, 1536, rk_w_ep4, 8, 10, 4, 4, 1);
    check_ragged_ep_decode("F422B EP4 ragged dec M5 hrot1", 32, 32, 1536, rk_w_ep4, 8, 10, 5, 4, 1);
    check_ragged_ep_decode("F422B EP4 ragged dec M4 hrot0", 32, 32, 1536, rk_w_ep4, 8, 10, 4, 4, 0);

    // 5b) All-empty EP4 rank edge case (off[0..ne]=0) across AUTO/F16/DOT/I8 + chain=0/1.
    {
        ++n_rk_ep;
        const int64_t ne = 16, chunk_exp = 8, nc = 2, D = 1536, k = 10, ntok = 1, T = 10, max_W = 7168;
        RNG = 0xE94E0000ull;
        std::vector<int32_t> sorted_z((size_t)T, -1), off_z((size_t)(ne + 1), 0);
        std::vector<uint16_t> a((size_t)(ntok * D), 0);
        std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
        for (int64_t e = 0; e < ne; ++e) {
            ups[(size_t)e] = make_expert(32, rk_w_ep4[(size_t)e], D, false, 0.25f);
            dns[(size_t)e] = make_expert(32, D, rk_w_ep4[(size_t)e], false, 0.25f);
        }
        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < chunk_exp; ++el) {
                const int64_t e = ci * chunk_exp + el;
                wc.push_back(rk_w_ep4[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }
        Arena ar;
        void* d_a = ar.up(a.data(), a.size() * 2);
        void* d_s = ar.up(sorted_z.data(), (size_t)T * 4);
        void* d_o = ar.up(off_z.data(), (size_t)(ne + 1) * 4);
        void* d_h = ar.get((size_t)(T * max_W) * 2);
        void* d_y = ar.get((size_t)(T * D) * 2);
        DevOp du{}, dd{};
        du.p = { RAD_INT("M", ntok), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
                 RAD_STR("dtype", "2"), RAD_STR("codebook", "mad"),
                 RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0) };
        dd.p = { RAD_INT("M", ntok), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
                 RAD_STR("dtype", "2"), RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1) };
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, ntok, D);
        du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
        du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, max_W);
        dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
        dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, max_W);
        dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
        dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);
        for (int64_t ci = 0; ci < nc; ++ci) {
            void* pu_d = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            void* pd_d = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(pu_d, &up_sh[(size_t)(ci * 3)]);
            du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(pd_d, &dn_sh[(size_t)(ci * 3)]);
            dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(pd_d, &dn_sh[(size_t)(ci * 3)]);
        }
        set_env_opt("KTQI_MOE_MODE", "dot");
        {
            RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
            du.scratch_bytes = PI.up_rk->scratch(&sa); du.scratch = ar.get((size_t)du.scratch_bytes);
            RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
            dd.scratch_bytes = PI.dn_rk->scratch(&sd); dd.scratch = ar.get((size_t)dd.scratch_bytes);
        }
        const char* modes[4] = { nullptr, "f16", "dot", "i8" };
        for (const char* ms : modes) {
            set_env_opt("KTQI_MOE_MODE", ms);
            for (int ch = 0; ch < 2; ++ch) {
                DevOp uo = du, do_ = dd;
                if (ch) { uo.p.push_back(RAD_INT("chain", 1)); do_.p.push_back(RAD_INT("chain", 1)); }
                HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * max_W) * 2));
                HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
                int rc = launch(PI.up_rk, uo) | launch(PI.dn_rk, do_);
                HIPCHECK(hipDeviceSynchronize());
                std::vector<uint16_t> ho((size_t)(T * max_W)), yo((size_t)(T * D));
                HIPCHECK(hipMemcpy(ho.data(), d_h, ho.size() * 2, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(yo.data(), d_y, yo.size() * 2, hipMemcpyDeviceToHost));
                long h_bad = 0, y_bad = 0;
                for (uint16_t v : ho) h_bad += (v != 0x5A5Au);
                for (uint16_t v : yo) y_bad += (v != 0u);
                if (rc != RAD_OK || h_bad || y_bad) {
                    char s[160];
                    std::snprintf(s, sizeof s, "F422B EP4 empty rank (%s ch=%d): rc=%d h_bad=%ld y_bad=%ld",
                                  ms ? ms : "auto", ch, rc, h_bad, y_bad);
                    fail(s);
                }
            }
        }
        set_env_opt("KTQI_MOE_MODE", nullptr);
    }

    // 6) Ragged-KTQ-v1 prefill optimizations:
    //    - odd W_e (1664 = 13*128) under even max_W (1792 = 14*128) CBG=2 vs UP_RW=96 bit-exact
    //    - b_xih trailing unowned rows skipped on EP4 prefill while down_ragged y is zeroed
    //    - down_ragged BM=128 vs BM=64 (KTQI_MOE_BM128_MULT=0) bit-exact
    //    - up_ragged SSUH (cache populate + cache hit + 1-bit mismatch fallback) under CBG=2 & UP_RW=96
    {
        ++n_rk_pre;
        const std::vector<int32_t> wp = {
            1664, 768, 1024, 1792, 1280, 1536, 896, 1664,
            1792, 1664, 1152, 768, 1408, 1664, 1024, 1792
        };
        const int64_t ne = (int64_t)wp.size(), chunk_exp = 8, nc = 2, D = 1536, k = 10, ntok = 128, max_W = 1792;
        RNG = 0x55A49901ull;
        const Routing rt = make_ep_routing(ntok, k, ne, 4, 0, 2);
        const int64_t T = rt.T;
        std::vector<uint16_t> a((size_t)(ntok * D));
        for (auto& x : a) x = f2bf(rndn());
        std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
        const float gs = 12.f / std::sqrt((float)D);
        for (int64_t e = 0; e < ne; ++e) {
            const float ds = 12.f / std::sqrt((float)wp[(size_t)e]);
            ups[(size_t)e] = make_expert(32, wp[(size_t)e], D, false, gs);
            dns[(size_t)e] = make_expert(32, D, wp[(size_t)e], false, ds);
        }
        // Make all experts share ups[0].suh so SSUH activates on up_ragged.
        for (int64_t e = 1; e < ne; ++e) ups[(size_t)e].suh = ups[0].suh;

        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < chunk_exp; ++el) {
                const int64_t e = ci * chunk_exp + el;
                wc.push_back(wp[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }
        // Also build a 1-bit mutated copy of chunk 1 (expert 15) to verify SSUH mismatch fallback.
        std::vector<Expert> ups_mut = ups;
        ups_mut[(size_t)(ne - 1)].suh[17] ^= 0x0001u;
        RkHostBuf up_mut1;
        int64_t up_mut1_sh[3] = {};
        {
            std::vector<int32_t> wc; std::vector<const Expert*> eu;
            for (int64_t el = 0; el < chunk_exp; ++el) {
                const int64_t e = chunk_exp + el;
                wc.push_back(wp[(size_t)e]); eu.push_back(&ups_mut[(size_t)e]);
            }
            up_mut1 = pack_rk_chunk(1, D, 32, wc, eu, up_mut1_sh);
        }

        Arena ar;
        void* d_a = ar.up(a.data(), a.size() * 2);
        void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
        void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
        void* d_h = ar.get((size_t)(T * max_W) * 2);
        void* d_y = ar.get((size_t)(T * D) * 2);
        std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
        for (int64_t ci = 0; ci < nc; ++ci) {
            d_up[(size_t)ci] = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            d_dn[(size_t)ci] = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
        }
        void* d_up_mut1 = ar.up(up_mut1.ptr, up_mut1.bytes);

        DevOp du{}, dd{};
        du.p = { RAD_INT("M", ntok), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
                 RAD_STR("dtype", "2"), RAD_STR("codebook", "mad"),
                 RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0) };
        dd.p = { RAD_INT("M", ntok), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
                 RAD_STR("dtype", "2"), RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1) };
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, ntok, D);
        du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
        du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, max_W);
        dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
        dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, max_W);
        dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
        dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);
        for (int64_t ci = 0; ci < nc; ++ci) {
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
            du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
            dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        }

        set_env_opt("KTQI_MOE_MODE", "i8");
        {
            RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
            du.scratch_bytes = PI.up_rk->scratch(&sa); du.scratch = ar.get((size_t)du.scratch_bytes);
            RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
            dd.scratch_bytes = PI.dn_rk->scratch(&sd); dd.scratch = ar.get((size_t)dd.scratch_bytes);
        }

        auto run_up_pre = [&](const DevOp& op, const char* rw_s, const char* ssuh_s, int reps,
                              std::vector<uint16_t>* oh) -> int {
            set_env_opt("KTQI_MOE_MODE", "i8");
            set_env_opt("KTQI_MOE_UP_RW", rw_s);
            set_env_opt("KTQI_MOE_SHARED_SUH", ssuh_s);
            int rc = RAD_OK;
            for (int r = 0; r < reps; ++r) {
                HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * max_W) * 2));
                rc = launch(PI.up_rk, op);
                HIPCHECK(hipDeviceSynchronize());
                if (rc != RAD_OK) break;
            }
            oh->resize((size_t)(T * max_W));
            HIPCHECK(hipMemcpy(oh->data(), d_h, oh->size() * 2, hipMemcpyDeviceToHost));
            return rc;
        };
        auto cmp_owned_h_pre = [&](const std::vector<uint16_t>& ha, const std::vector<uint16_t>& hb) -> long {
            long bad = 0;
            for (int64_t e = 0; e < ne; ++e)
                for (int64_t r = rt.off[(size_t)e]; r < rt.off[(size_t)e + 1]; ++r)
                    for (int64_t col = 0; col < wp[(size_t)e]; ++col)
                        bad += ha[(size_t)(r * max_W + col)] != hb[(size_t)(r * max_W + col)];
            return bad;
        };

        std::vector<uint16_t> h_rw64_no, h_rw96_no, h_rw128_no, h_rw64_ssuh, h_rw96_ssuh, h_rw128_ssuh, h_mut_no, h_mut_ssuh;
        int rc_p = 0;
        rc_p |= run_up_pre(du, "64",  "0", 1, &h_rw64_no);
        rc_p |= run_up_pre(du, "96",  "0", 1, &h_rw96_no);
        rc_p |= run_up_pre(du, "128", "0", 1, &h_rw128_no);
        rc_p |= run_up_pre(du, "64",  "1", 2, &h_rw64_ssuh);
        rc_p |= run_up_pre(du, "96",  "1", 2, &h_rw96_ssuh);
        rc_p |= run_up_pre(du, "128", "1", 2, &h_rw128_ssuh);

        // Mutated chunk 1 fallback test (SSUH=1 must match SSUH=0 bit-exact).
        DevOp du_mut = du;
        du_mut.t[KTQI_UPRK_UP(1)] = mk_rk_t(d_up_mut1, up_mut1_sh);
        rc_p |= run_up_pre(du_mut, "64", "0", 1, &h_mut_no);
        rc_p |= run_up_pre(du_mut, "64", "1", 2, &h_mut_ssuh);

        // down_ragged BM=128 (T=1280 >= 64*16, K=1792 >= 768) vs BM=64 (KTQI_MOE_BM128_MULT=0).
        HIPCHECK(hipMemcpy(d_h, h_rw128_no.data(), h_rw128_no.size() * 2, hipMemcpyHostToDevice));
        std::vector<uint16_t> y_bm128((size_t)(T * D)), y_bm64((size_t)(T * D));
        set_env_opt("KTQI_MOE_MODE", "i8");
        set_env_opt("KTQI_MOE_BM128_MULT", nullptr);
        HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
        rc_p |= launch(PI.dn_rk, dd);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(y_bm128.data(), d_y, y_bm128.size() * 2, hipMemcpyDeviceToHost));
        set_env_opt("KTQI_MOE_BM128_MULT", "0");
        HIPCHECK(hipMemset(d_y, 0xA5, (size_t)(T * D) * 2));
        rc_p |= launch(PI.dn_rk, dd);
        HIPCHECK(hipDeviceSynchronize());
        HIPCHECK(hipMemcpy(y_bm64.data(), d_y, y_bm64.size() * 2, hipMemcpyDeviceToHost));

        set_env_opt("KTQI_MOE_MODE", nullptr);
        set_env_opt("KTQI_MOE_UP_RW", nullptr);
        set_env_opt("KTQI_MOE_BM128_MULT", nullptr);
        set_env_opt("KTQI_MOE_SHARED_SUH", nullptr);

        long trail_h = 0, trail_y_bad = 0;
        for (int64_t r = rt.off[(size_t)ne]; r < T; ++r) {
            for (int64_t col = 0; col < max_W; ++col) trail_h += (h_rw64_no[(size_t)(r * max_W + col)] != 0x5A5Au);
            for (int64_t col = 0; col < D; ++col) trail_y_bad += (y_bm128[(size_t)(r * D + col)] != 0u);
        }
        if (rc_p != RAD_OK) fail("F422B ragged prefill wins: launch failed");
        if (trail_h) fail("F422B ragged prefill: up_ragged wrote trailing unowned b_xih rows");
        if (trail_y_bad) fail("F422B ragged prefill: down_ragged left non-zero trailing y rows");
        if (cmp_owned_h_pre(h_rw64_no, h_rw96_no) != 0)
            fail("F422B ragged prefill: odd W_e CBG=2 (rw=64) != UP_RW=96");
        if (cmp_owned_h_pre(h_rw64_no, h_rw128_no) != 0)
            fail("F422B ragged prefill: odd W_e CBG=2 (rw=64) != UP_RW=128");
        if (cmp_owned_h_pre(h_rw64_no, h_rw64_ssuh) != 0)
            fail("F422B ragged prefill: SSUH CBG=2 != non-SSUH");
        if (cmp_owned_h_pre(h_rw96_no, h_rw96_ssuh) != 0)
            fail("F422B ragged prefill: SSUH UP_RW=96 != non-SSUH");
        if (cmp_owned_h_pre(h_rw128_no, h_rw128_ssuh) != 0)
            fail("F422B ragged prefill: SSUH UP_RW=128 != non-SSUH");
        if (cmp_owned_h_pre(h_mut_no, h_mut_ssuh) != 0)
            fail("F422B ragged prefill: SSUH 1-bit mismatch fallback failed");
        if (y_bm128 != y_bm64)
            fail("F422B ragged prefill: down_ragged BM=128 != BM=64");
    }

    // 7) Live gfx1201 moe_ktq_down_ragged_gather parity vs moe_ktq_down_ragged (i8) + host ref:
    //    plain, sout+sgate (gated=1/0), ungated sout without sgate, hc_n=4 (with/without y),
    //    top_k=10 overflow replay (acc_lim = 65535/top_k), BM=128, h_rot=0, repeat determinism.
    auto check_dn_rkg = [&](const char* name, int m_up, int m_dn, int64_t D,
                            const std::vector<int32_t>& W_exp, int64_t chunk_exp, int64_t k,
                            int64_t M, int ep_world, int h_rot, bool ew_f32, bool with_sh,
                            bool with_sg, int gated, int hc_n, bool write_y, float ew_scale,
                            bool bm128_check) {
        ++n_dn_rkg;
        const int64_t ne = (int64_t)W_exp.size(), nc = ne / chunk_exp;
        int64_t max_W = 0;
        for (int32_t w : W_exp) if (w > max_W) max_W = w;
        const int64_t h_pitch = max_W;
        RNG = 0xD2A60000ull ^ (uint64_t)(m_up * 53 + m_dn * 37 + M * 19 + hc_n * 11 +
                                         (ew_f32 ? 1 : 0) + (with_sh ? 2 : 0) + (gated ? 4 : 0) + (h_rot ? 8 : 0));
        const Routing rt = make_ep_routing(M, k, ne, ep_world, 0, 2);
        const int64_t T = rt.T;
        std::vector<uint16_t> a((size_t)(M * D));
        for (auto& x : a) x = f2bf(rndn());
        std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
        const float gs = 12.f / std::sqrt((float)D);
        for (int64_t e = 0; e < ne; ++e) {
            const float ds = 12.f / std::sqrt((float)W_exp[(size_t)e]);
            ups[(size_t)e] = make_expert(m_up, W_exp[(size_t)e], D, false, gs);
            dns[(size_t)e] = make_expert(m_dn, D, W_exp[(size_t)e], false, ds);
        }
        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < chunk_exp; ++el) {
                const int64_t e = ci * chunk_exp + el;
                wc.push_back(W_exp[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, m_up, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, m_dn, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }

        Arena ar;
        void* d_a = ar.up(a.data(), a.size() * 2);
        void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
        void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
        void* d_h = ar.get((size_t)(T * h_pitch) * 2);
        void* d_y_dn = ar.get((size_t)(T * D) * 2);
        std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
        for (int64_t ci = 0; ci < nc; ++ci) {
            d_up[(size_t)ci] = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            d_dn[(size_t)ci] = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
        }

        char dt_up[16], dt_dn[16];
        ktqi_rate_str(m_up, dt_up);
        ktqi_rate_str(m_dn, dt_dn);
        DevOp du{}, dd{};
        du.p = { RAD_INT("M", M), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
                 RAD_STR("dtype", dt_up), RAD_STR("codebook", "mad"),
                 RAD_INT("h_rot", h_rot), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0) };
        dd.p = { RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
                 RAD_STR("dtype", dt_dn), RAD_STR("codebook", "mad"), RAD_INT("h_rot", h_rot) };
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, M, D);
        du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
        du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);
        dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
        dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);
        dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
        dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        dd.t[KTQI_DNRK_Y] = mat_t(d_y_dn, RAD_BF16, T, D);
        for (int64_t ci = 0; ci < nc; ++ci) {
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
            if (h_rot) du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
            dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        }

        set_env_opt("KTQI_MOE_MODE", "i8");
        {
            RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
            du.scratch_bytes = PI.up_rk->scratch(&sa); du.scratch = ar.get((size_t)du.scratch_bytes);
            RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
            dd.scratch_bytes = PI.dn_rk->scratch(&sd); dd.scratch = ar.get((size_t)dd.scratch_bytes);
        }
        HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * h_pitch) * 2));
        if (launch(PI.up_rk, du) != RAD_OK || launch(PI.dn_rk, dd) != RAD_OK) {
            set_env_opt("KTQI_MOE_MODE", nullptr);
            fail(std::string(name) + ": ref up/dn ragged launch failed");
            return;
        }
        HIPCHECK(hipDeviceSynchronize());
        std::vector<uint16_t> y_dn((size_t)(T * D));
        HIPCHECK(hipMemcpy(y_dn.data(), d_y_dn, y_dn.size() * 2, hipMemcpyDeviceToHost));

        std::vector<float> ew_f((size_t)(M * k));
        std::vector<uint16_t> ew_b((size_t)(M * k));
        for (size_t i = 0; i < ew_f.size(); ++i) {
            const float sc = (ew_scale > 10.0f && (i % 13) != 0) ? 1.0f : ew_scale;
            const float v = (0.15f + 0.3f * std::fabs(rndn())) * sc;
            ew_f[i] = v;
            ew_b[i] = f2bf(v);
        }
        std::vector<uint16_t> sh_v((size_t)(M * D), 0), sg_v((size_t)M, 0);
        std::vector<uint16_t> inj_v((size_t)(M * std::max(hc_n, 1)), 0);
        std::vector<uint16_t> hc_init((size_t)(M * std::max(hc_n, 1) * D), 0);
        for (auto& x : sh_v) x = f2bf(0.25f * rndn());
        for (auto& x : sg_v) x = f2bf(rndn());
        for (auto& x : inj_v) x = f2bf(0.3f * rndn());
        for (auto& x : hc_init) x = f2bf(0.2f * rndn());

        // Host reference gather + optional shared + optional HyperConn update.
        std::vector<float> acc((size_t)(M * D), 0.0f);
        for (int64_t r = rt.off[0]; r < rt.off[(size_t)ne]; ++r) {
            const int32_t sl = rt.sorted[(size_t)r];
            if (sl < 0) continue;
            const int64_t tok = std::min<int64_t>(sl / k, M - 1);
            const int64_t kj = sl - tok * k;
            const float w = ew_f32 ? ew_f[(size_t)(tok * k + kj)] : bf2f(ew_b[(size_t)(tok * k + kj)]);
            for (int64_t col = 0; col < D; ++col)
                acc[(size_t)(tok * D + col)] += w * bf2f(y_dn[(size_t)(r * D + col)]);
        }
        std::vector<uint16_t> ref_y((size_t)(M * D));
        for (int64_t tok = 0; tok < M; ++tok) {
            float gate = 1.0f;
            if (with_sg) {
                const float g0 = bf2f(sg_v[(size_t)tok]);
                gate = gated ? (1.0f / (1.0f + std::exp(-g0))) : g0;
            }
            for (int64_t col = 0; col < D; ++col) {
                const float g_val = bf2f(f2bf(acc[(size_t)(tok * D + col)]));
                if (with_sh) {
                    const float p = bf2f(f2bf(bf2f(sh_v[(size_t)(tok * D + col)]) * gate));
                    ref_y[(size_t)(tok * D + col)] = f2bf(p + g_val);
                } else {
                    ref_y[(size_t)(tok * D + col)] = f2bf(acc[(size_t)(tok * D + col)]);
                }
            }
        }
        std::vector<uint16_t> ref_hc = hc_init;
        if (hc_n > 0) {
            for (int64_t tok = 0; tok < M; ++tok)
                for (int s = 0; s < hc_n; ++s) {
                    const float pi = bf2f(inj_v[(size_t)(tok * hc_n + s)]);
                    for (int64_t col = 0; col < D; ++col) {
                        const size_t idx = (size_t)((tok * hc_n + s) * D + col);
                        ref_hc[idx] = f2bf(bf2f(hc_init[idx]) + pi * bf2f(ref_y[(size_t)(tok * D + col)]));
                    }
                }
        }

        // Build device moe_ktq_down_ragged_gather op.
        DevOp rkg{};
        rkg.p = {
            RAD_INT("n_expert", ne), RAD_INT("n_chunks", nc), RAD_INT("chunk_exp", chunk_exp),
            RAD_INT("top_k", k), RAD_INT("K", max_W), RAD_INT("N", D), RAD_INT("m", m_dn),
            RAD_STR("codebook", "mad"), RAD_INT("h_rot", h_rot), RAD_INT("hc_n", hc_n),
            RAD_INT("gated", gated), RAD_INT("M", M)
        };
        rkg.t.assign(KTQI_DNRKG_N_OPD, RadTensor{});
        rkg.t[KTQI_DNRKG_X]      = mat_t(d_h, RAD_F16, T, h_pitch);
        rkg.t[KTQI_DNRKG_SORTED] = vec_t(d_s, RAD_I32, T);
        rkg.t[KTQI_DNRKG_OFF]    = vec_t(d_o, RAD_I32, ne + 1);
        void* d_ew = ew_f32 ? ar.up(ew_f.data(), ew_f.size() * 4) : ar.up(ew_b.data(), ew_b.size() * 2);
        rkg.t[KTQI_DNRKG_EW]     = mat_t(d_ew, ew_f32 ? RAD_F32 : RAD_BF16, M, k);
        for (int64_t ci = 0; ci < nc; ++ci)
            rkg.t[KTQI_DNRKG_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        if (with_sh) rkg.t[KTQI_DNRKG_SOUT] = mat_t(ar.up(sh_v.data(), sh_v.size() * 2), RAD_BF16, M, D);
        if (with_sg) rkg.t[KTQI_DNRKG_SGATE] = mat_t(ar.up(sg_v.data(), sg_v.size() * 2), RAD_BF16, M, 1);
        void* d_y = write_y ? ar.get((size_t)(M * D) * 2) : nullptr;
        if (write_y) rkg.t[KTQI_DNRKG_Y] = mat_t(d_y, RAD_BF16, M, D);
        void* d_hc = nullptr;
        if (hc_n > 0) {
            rkg.t[KTQI_DNRKG_HC_INJ] = mat_t(ar.up(inj_v.data(), inj_v.size() * 2), RAD_BF16, M, hc_n);
            d_hc = ar.up(hc_init.data(), hc_init.size() * 2);
            rkg.t[KTQI_DNRKG_HC_H] = mat_t(d_hc, RAD_BF16, M, hc_n * D);
        }
        RadArgs sg{}; sg.p = rkg.p.data(); sg.n_p = (int)rkg.p.size();
        rkg.scratch_bytes = PI.dn_rkg->scratch(&sg);
        if (rkg.scratch_bytes <= 0) {
            set_env_opt("KTQI_MOE_MODE", nullptr);
            fail(std::string(name) + ": scratch <= 0");
            return;
        }
        rkg.scratch = ar.get((size_t)rkg.scratch_bytes);

        auto run_rkg = [&](std::vector<uint16_t>* oy, std::vector<uint16_t>* ohc) -> int {
            if (d_hc) HIPCHECK(hipMemcpy(d_hc, hc_init.data(), hc_init.size() * 2, hipMemcpyHostToDevice));
            int rc = launch(PI.dn_rkg, rkg);
            if (rc != RAD_OK) return rc;
            HIPCHECK(hipDeviceSynchronize());
            if (write_y) {
                oy->resize((size_t)(M * D));
                HIPCHECK(hipMemcpy(oy->data(), d_y, oy->size() * 2, hipMemcpyDeviceToHost));
            }
            if (hc_n > 0) {
                ohc->resize(hc_init.size());
                HIPCHECK(hipMemcpy(ohc->data(), d_hc, ohc->size() * 2, hipMemcpyDeviceToHost));
            }
            return RAD_OK;
        };
        std::vector<uint16_t> y1, y2, hc1, hc2;
        int rc1 = run_rkg(&y1, &hc1);
        int rc2 = run_rkg(&y2, &hc2);
        std::vector<uint16_t> y_bm64, hc_bm64;
        int rc_bm64 = RAD_OK;
        if (bm128_check) {
            set_env_opt("KTQI_MOE_BM128_MULT", "0");
            rc_bm64 = run_rkg(&y_bm64, &hc_bm64);
            set_env_opt("KTQI_MOE_BM128_MULT", nullptr);
        }
        set_env_opt("KTQI_MOE_MODE", nullptr);

        if (rc1 != RAD_OK || rc2 != RAD_OK || rc_bm64 != RAD_OK) {
            char s[160];
            std::snprintf(s, sizeof s, "%s: launch rc=%d/%d/%d", name, rc1, rc2, rc_bm64);
            fail(s); return;
        }
        if ((write_y && y1 != y2) || (hc_n > 0 && hc1 != hc2)) {
            fail(std::string(name) + ": non-deterministic between repeat launches");
            return;
        }
        if (bm128_check && ((write_y && y1 != y_bm64) || (hc_n > 0 && hc1 != hc_bm64))) {
            fail(std::string(name) + ": BM=128 != BM=64");
        }
        auto vec_rms = [](const std::vector<uint16_t>& va, const std::vector<uint16_t>& vb) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < va.size(); ++i) {
                const double x = bf2f(va[i]), y = bf2f(vb[i]);
                if (!std::isfinite(x)) return 1e9;
                se += (x - y) * (x - y);
                sr += y * y;
            }
            return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
        };
        if (write_y) {
            const double rms = vec_rms(y1, ref_y);
            if (rms > worst_y_rms) worst_y_rms = rms;
            if (rms >= 1.5e-2) {
                char s[160]; std::snprintf(s, sizeof s, "%s: y rel_rms %.4g >= 1.5e-2", name, rms);
                fail(s);
            }
        }
        if (hc_n > 0) {
            const double rms = vec_rms(hc1, ref_hc);
            if (rms >= 1.5e-2) {
                char s[160]; std::snprintf(s, sizeof s, "%s: hc rel_rms %.4g >= 1.5e-2", name, rms);
                fail(s);
            }
        }
    };

    const std::vector<int32_t> rk_w_rkg = {
        1664, 768, 1024, 1792, 1280, 1536, 896, 1664,
        1792, 1664, 1152, 768, 1408, 1664, 1024, 1792
    };
    check_dn_rkg("F422B dnrkg plain f32 EP4 M65",       32, 32, 1536, rk_w_rkg, 8, 10,  65, 4, 1, true,  false, false, 0, 0, true,  1.0f, false);
    check_dn_rkg("F422B dnrkg sh+sg gated bf16 M65",    32, 32, 1536, rk_w_rkg, 8, 10,  65, 4, 1, false, true,  true,  1, 0, true,  1.0f, false);
    check_dn_rkg("F422B dnrkg sh+sg linear f32 M65",    32, 32, 1536, rk_w_rkg, 8, 10,  65, 4, 1, true,  true,  true,  0, 0, true,  1.0f, false);
    check_dn_rkg("F422B dnrkg sh ungated no-sg M65",    32, 32, 1536, rk_w_rkg, 8, 10,  65, 4, 1, true,  true,  false, 0, 0, true,  1.0f, false);
    check_dn_rkg("F422B dnrkg hc4 y=0 sh+sg M65",       32, 32, 1536, rk_w_rkg, 8, 10,  65, 4, 1, true,  true,  true,  1, 4, false, 1.0f, false);
    check_dn_rkg("F422B dnrkg overflow top_k=10 M32",   32, 32, 1536, rk_w_rkg, 8, 10,  32, 1, 1, true,  true,  true,  1, 4, true,  5e4f, false);
    check_dn_rkg("F422B dnrkg bm128 EP4 M128",          32, 32, 1536, rk_w_rkg, 8, 10, 128, 4, 1, true,  true,  true,  1, 0, true,  1.0f, true);
    check_dn_rkg("F422B dnrkg hrot0 plain M65",         32, 32, 1536, rk_w_rkg, 8, 10,  65, 4, 0, true,  false, false, 0, 0, true,  1.0f, false);

    // 8) Ragged compact tile worklist stress parity:
    //    - widely varying W_e (128, 1664, 3712, 7168) across sparse EP4 (eoff=T/4), dense worst-case
    //      (eoff=T), single-expert-all-rows, empty rank (eoff=0), and small-prefill r4dchain
    //    - bit-exact parity across default UP_RW=64 (CBG=2 worklist), UP_RW=96, and explicit UP_RW=128
    long n_rk_wl = 0, n_ha8_pair = 0, n_rk_ks = 0;
    {
        const std::vector<int32_t> w_wide = {
            128, 1664, 3712, 7168, 256, 5120, 1664, 7168,
            128, 3712, 7168, 1664, 640, 2688,  128, 7168
        };
        const int64_t ne = (int64_t)w_wide.size(), ce = 8, nc = 2, D = 1536, k = 10, max_W = 7168;
        RNG = 0xC049AC7001ull;
        std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
        const float gs = 12.f / std::sqrt((float)D);
        for (int64_t e = 0; e < ne; ++e) {
            const float ds = 12.f / std::sqrt((float)w_wide[(size_t)e]);
            ups[(size_t)e] = make_expert(32, w_wide[(size_t)e], D, false, gs);
            dns[(size_t)e] = make_expert(32, D, w_wide[(size_t)e], false, ds);
        }
        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < ce; ++el) {
                const int64_t e = ci * ce + el;
                wc.push_back(w_wide[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }
        Arena war;
        std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
        for (int64_t ci = 0; ci < nc; ++ci) {
            d_up[(size_t)ci] = war.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            d_dn[(size_t)ci] = war.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
        }

        auto check_wl_routing = [&](const char* tag, int64_t M, const Routing& rt, int64_t h_pitch, bool test_ha8_pair) {
            ++n_rk_wl;
            const int64_t T = rt.T;
            std::vector<uint16_t> a((size_t)(M * D));
            for (auto& x : a) x = f2bf(rndn());

            std::vector<RadParam> pu = {
                RAD_INT("M", M), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                RAD_INT("top_k", k), RAD_INT("chunk_exp", ce),
                RAD_STR("dtype", "2"), RAD_STR("codebook", "mad"),
                RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0)
            };
            std::vector<RadParam> pd = {
                RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                RAD_INT("top_k", k), RAD_INT("chunk_exp", ce),
                RAD_STR("dtype", "2"), RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1)
            };

            std::vector<uint16_t> h_ref((size_t)(T * h_pitch), 0), y_ref((size_t)(T * D), 0);
            {
                RadTensor ou[KTQI_UPRK_N_OPD] = {};
                ou[KTQI_UPRK_A] = mat_t(a.data(), RAD_BF16, M, D);
                ou[KTQI_UPRK_SORTED] = vec_t((void*)rt.sorted.data(), RAD_I32, T);
                ou[KTQI_UPRK_OFFSET] = vec_t((void*)rt.off.data(), RAD_I32, ne + 1);
                for (int64_t ci = 0; ci < nc; ++ci) {
                    ou[KTQI_UPRK_UP(ci)] = mk_rk_t(up_h[(size_t)ci].ptr, &up_sh[(size_t)(ci * 3)]);
                    ou[KTQI_UPRK_DN(ci)] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
                }
                ou[KTQI_UPRK_H] = mat_t(h_ref.data(), RAD_F16, T, h_pitch);
                RadArgs au{}; au.p = pu.data(); au.n_p = (int)pu.size(); au.t = ou; au.n_t = KTQI_UPRK_N_OPD;
                if (ktqi_moe_ref_up_rk(&au, nullptr) != RAD_OK) { fail(std::string(tag) + ": ref up failed"); return; }

                RadTensor od[KTQI_DNRK_N_OPD] = {};
                od[KTQI_DNRK_H] = mat_t(h_ref.data(), RAD_F16, T, h_pitch);
                od[KTQI_DNRK_SORTED] = vec_t((void*)rt.sorted.data(), RAD_I32, T);
                od[KTQI_DNRK_OFFSET] = vec_t((void*)rt.off.data(), RAD_I32, ne + 1);
                for (int64_t ci = 0; ci < nc; ++ci)
                    od[KTQI_DNRK_DN0 + ci] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
                od[KTQI_DNRK_Y] = mat_t(y_ref.data(), RAD_BF16, T, D);
                RadArgs ad{}; ad.p = pd.data(); ad.n_p = (int)pd.size(); ad.t = od; ad.n_t = KTQI_DNRK_N_OPD;
                if (ktqi_moe_ref_dn_rk(&ad, nullptr) != RAD_OK) { fail(std::string(tag) + ": ref dn failed"); return; }
            }

            Arena ar;
            void* d_a = ar.up(a.data(), a.size() * 2);
            void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
            void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
            void* d_h = ar.get((size_t)(T * h_pitch) * 2);
            void* d_y = ar.get((size_t)(T * D) * 2);

            DevOp du{}, dd{};
            du.p = pu; dd.p = pd;
            du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
            du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, M, D);
            du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
            du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);
            dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
            dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);
            dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
            dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);
            for (int64_t ci = 0; ci < nc; ++ci) {
                du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
                du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
                dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
            }
            // Size scratch under H_A8=0 so both H_A8=0 and default H_A8=1 fit.
            set_env_opt("KTQI_MOE_MODE", "i8");
            set_env_opt("KTQI_MOE_H_A8", "0");
            {
                RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
                du.scratch_bytes = PI.up_rk->scratch(&sa); du.scratch = ar.get((size_t)du.scratch_bytes);
                RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
                dd.scratch_bytes = PI.dn_rk->scratch(&sd); dd.scratch = ar.get((size_t)dd.scratch_bytes);
            }
            set_env_opt("KTQI_MOE_H_A8", nullptr);

            auto run_cfg = [&](const char* up_rw, const char* ha8_s, std::vector<uint16_t>* oy) -> int {
                set_env_opt("KTQI_MOE_MODE", "i8");
                set_env_opt("KTQI_MOE_UP_RW", up_rw);
                set_env_opt("KTQI_MOE_H_A8", ha8_s);
                HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * h_pitch) * 2));
                HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
                int rc = launch(PI.up_rk, du);
                if (rc == RAD_OK) rc = launch(PI.dn_rk, dd);
                HIPCHECK(hipDeviceSynchronize());
                oy->resize((size_t)(T * D));
                HIPCHECK(hipMemcpy(oy->data(), d_y, oy->size() * 2, hipMemcpyDeviceToHost));
                return rc;
            };
            std::vector<uint16_t> y_def, y_rw96, y_rw128, y_ha8_off;
            int rc = 0;
            rc |= run_cfg(nullptr, nullptr, &y_def);
            rc |= run_cfg("96",    nullptr, &y_rw96);
            rc |= run_cfg("128",   nullptr, &y_rw128);
            if (test_ha8_pair) {
                ++n_ha8_pair;
                rc |= run_cfg(nullptr, "0", &y_ha8_off);
            }
            set_env_opt("KTQI_MOE_H_A8", nullptr);
            set_env_opt("KTQI_MOE_UP_RW", nullptr);
            set_env_opt("KTQI_MOE_MODE", nullptr);

            if (rc != RAD_OK) { fail(std::string(tag) + ": launch failed"); return; }
            if (y_def != y_rw96) fail(std::string(tag) + ": default UP_RW=64 (CBG=2 worklist) != UP_RW=96");
            if (y_def != y_rw128) fail(std::string(tag) + ": default UP_RW=64 (CBG=2 worklist) != UP_RW=128");
            if (test_ha8_pair && y_def != y_ha8_off) fail(std::string(tag) + ": default H_A8=1 != H_A8=0");

            double se = 0.0, sr = 0.0;
            long zbad = 0, nbad = 0;
            for (int64_t r = 0; r < T; ++r) {
                const bool zero = r < rt.off[0] || r >= rt.off[(size_t)ne] || rt.sorted[(size_t)r] < 0;
                for (int64_t col = 0; col < D; ++col) {
                    const uint16_t gv = y_def[(size_t)(r * D + col)], rv = y_ref[(size_t)(r * D + col)];
                    if (zero) { zbad += (gv != 0); continue; }
                    const double av = bf2f(gv), bv = bf2f(rv);
                    if (!std::isfinite(av)) { ++nbad; continue; }
                    se += (av - bv) * (av - bv);
                    sr += bv * bv;
                }
            }
            const double rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
            if (rms > worst_y_rms) worst_y_rms = rms;
            if (nbad || zbad || rms >= 3.5e-2) {
                char s[200];
                std::snprintf(s, sizeof s, "%s: y rms %.3g zbad %ld nbad %ld", tag, rms, zbad, nbad);
                fail(s);
            }
        };

        // 8a) Sparse EP4 (eoff[ne] ~= T/4), M=128 (T=1280 -> default UP_RW=64 CBG=2 + BM=128 + h_a8=1).
        check_wl_routing("compact wl sparse EP4 M128", 128, make_ep_routing(128, k, ne, 4, 0, 2), max_W, true);
        // 8b) Dense worst-case (eoff[ne] == T), M=64 (T=640), pitched h_pitch = max_W + 128.
        check_wl_routing("compact wl dense T M64 pitched", 64, make_ep_routing(64, k, ne, 1, 0, 2), max_W + 128, true);
        // 8c) Single-expert-all-rows: 400 rows routed to expert 1 (W_1=1664, multi-unit single expert).
        {
            const int64_t Ms = 40, Ts = Ms * k;
            Routing r_one{Ms, k, ne, Ts, {}, {}};
            r_one.off.assign((size_t)(ne + 1), 0);
            r_one.off[0] = 0; r_one.off[1] = 0;
            for (int64_t e = 2; e <= ne; ++e) r_one.off[(size_t)e] = (int32_t)Ts;
            r_one.sorted.resize((size_t)Ts);
            for (int64_t r = 0; r < Ts; ++r) r_one.sorted[(size_t)r] = (r % 29 == 0) ? -1 : (int32_t)r;
            check_wl_routing("compact wl single-expert-all-rows", Ms, r_one, max_W, true);
        }
        // 8d) Empty EP rank (eoff = 0, total_units = 0, n_tiles = 0).
        {
            const int64_t Me = 32, Te = Me * k;
            Routing r_empty{Me, k, ne, Te, {}, {}};
            r_empty.off.assign((size_t)(ne + 1), 0);
            r_empty.sorted.assign((size_t)Te, -1);
            check_wl_routing("compact wl empty rank", Me, r_empty, max_W, false);
        }
        // 8e) Small prefill r4dchain + compact worklist (max_tiles = 36 <= 96, chain=0 == chain=1 bit-exact).
        check_ragged("compact wl small prefill chain", 32, 32, 256, rk_w_small, 4, 4, 32, 1, "i8");
    }

    // 9) Fused h_a8 default-on (unset vs KTQI_MOE_H_A8=0) bit-exact pair parity on Ragged down_ragged_gather
    //    (with pitched h) AND WS (up relu2 explicit UP_RW=128 vs default 64, gate_up silu, gate_up gelu_tanh).
    {
        // 9a) Ragged up_ragged -> down_ragged_gather (h_pitch = max_W + 128, hc_n=4 + sout + sgate): H_A8=1 vs 0 bit-exact.
        ++n_ha8_pair;
        const std::vector<int32_t> wp = { 128, 1664, 3712, 7168, 256, 5120, 1664, 7168 };
        const int64_t ne = 8, ce = 4, nc = 2, D = 1536, k = 10, M = 64, max_W = 7168, h_pitch = max_W + 128;
        RNG = 0xFA800001ull;
        const Routing rt = make_ep_routing(M, k, ne, 4, 0, 2);
        const int64_t T = rt.T;
        std::vector<uint16_t> a((size_t)(M * D));
        for (auto& x : a) x = f2bf(rndn());
        std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
        const float gs = 12.f / std::sqrt((float)D);
        for (int64_t e = 0; e < ne; ++e) {
            ups[(size_t)e] = make_expert(32, wp[(size_t)e], D, false, gs);
            dns[(size_t)e] = make_expert(32, D, wp[(size_t)e], false, 12.f / std::sqrt((float)wp[(size_t)e]));
        }
        std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
        std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
        for (int64_t ci = 0; ci < nc; ++ci) {
            std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
            for (int64_t el = 0; el < ce; ++el) {
                const int64_t e = ci * ce + el;
                wc.push_back(wp[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
            }
            up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
            dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
        }
        Arena ar;
        void* d_a = ar.up(a.data(), a.size() * 2);
        void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
        void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
        void* d_h = ar.get((size_t)(T * h_pitch) * 2);
        void* d_y = ar.get((size_t)(M * D) * 2);
        std::vector<float> ew_f((size_t)(M * k), 0.1f);
        std::vector<uint16_t> sh_v((size_t)(M * D), 0), sg_v((size_t)M, 0), inj_v((size_t)(M * 4), 0), hc_in((size_t)(M * 4 * D), 0);
        for (auto& x : sh_v) x = f2bf(0.25f * rndn());
        for (auto& x : sg_v) x = f2bf(rndn());
        for (auto& x : inj_v) x = f2bf(0.3f * rndn());
        for (auto& x : hc_in) x = f2bf(0.2f * rndn());
        void* d_hc = ar.up(hc_in.data(), hc_in.size() * 2);
        std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
        for (int64_t ci = 0; ci < nc; ++ci) {
            d_up[(size_t)ci] = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
            d_dn[(size_t)ci] = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
        }
        DevOp du{}, rkg{};
        du.p = { RAD_INT("M", M), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                 RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                 RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0) };
        rkg.p = { RAD_INT("n_expert", ne), RAD_INT("n_chunks", nc), RAD_INT("chunk_exp", ce),
                  RAD_INT("top_k", k), RAD_INT("K", max_W), RAD_INT("N", D), RAD_INT("m", 32),
                  RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("hc_n", 4),
                  RAD_INT("gated", 1), RAD_INT("M", M) };
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, M, D);
        du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
        du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
        du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, h_pitch);
        rkg.t.assign(KTQI_DNRKG_N_OPD, RadTensor{});
        rkg.t[KTQI_DNRKG_X] = mat_t(d_h, RAD_F16, T, h_pitch);
        rkg.t[KTQI_DNRKG_SORTED] = vec_t(d_s, RAD_I32, T);
        rkg.t[KTQI_DNRKG_OFF] = vec_t(d_o, RAD_I32, ne + 1);
        rkg.t[KTQI_DNRKG_EW] = mat_t(ar.up(ew_f.data(), ew_f.size() * 4), RAD_F32, M, k);
        rkg.t[KTQI_DNRKG_SOUT] = mat_t(ar.up(sh_v.data(), sh_v.size() * 2), RAD_BF16, M, D);
        rkg.t[KTQI_DNRKG_SGATE] = mat_t(ar.up(sg_v.data(), sg_v.size() * 2), RAD_BF16, M, 1);
        rkg.t[KTQI_DNRKG_HC_INJ] = mat_t(ar.up(inj_v.data(), inj_v.size() * 2), RAD_BF16, M, 4);
        rkg.t[KTQI_DNRKG_Y] = mat_t(d_y, RAD_BF16, M, D);
        rkg.t[KTQI_DNRKG_HC_H] = mat_t(d_hc, RAD_BF16, M, 4 * D);
        for (int64_t ci = 0; ci < nc; ++ci) {
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
            du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
            rkg.t[KTQI_DNRKG_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        }
        set_env_opt("KTQI_MOE_MODE", "i8");
        set_env_opt("KTQI_MOE_H_A8", "0");
        {
            RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
            du.scratch_bytes = PI.up_rk->scratch(&sa); du.scratch = ar.get((size_t)du.scratch_bytes);
            RadArgs sg{}; sg.p = rkg.p.data(); sg.n_p = (int)rkg.p.size();
            rkg.scratch_bytes = PI.dn_rkg->scratch(&sg); rkg.scratch = ar.get((size_t)rkg.scratch_bytes);
        }
        auto run_rkg_pair = [&](const char* ha8_s, std::vector<uint16_t>* oy, std::vector<uint16_t>* ohc) -> int {
            set_env_opt("KTQI_MOE_H_A8", ha8_s);
            HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * h_pitch) * 2));
            HIPCHECK(hipMemcpy(d_hc, hc_in.data(), hc_in.size() * 2, hipMemcpyHostToDevice));
            int rc = launch(PI.up_rk, du);
            if (rc == RAD_OK) rc = launch(PI.dn_rkg, rkg);
            HIPCHECK(hipDeviceSynchronize());
            oy->resize((size_t)(M * D));
            ohc->resize(hc_in.size());
            HIPCHECK(hipMemcpy(oy->data(), d_y, oy->size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(ohc->data(), d_hc, ohc->size() * 2, hipMemcpyDeviceToHost));
            return rc;
        };
        std::vector<uint16_t> y_on, hc_on, y_off, hc_off;
        int rc_g = run_rkg_pair(nullptr, &y_on, &hc_on) | run_rkg_pair("0", &y_off, &hc_off);
        set_env_opt("KTQI_MOE_H_A8", nullptr);
        set_env_opt("KTQI_MOE_MODE", nullptr);
        if (rc_g != RAD_OK || y_on != y_off || hc_on != hc_off)
            fail("h_a8 ragged down_ragged_gather: default H_A8=1 != H_A8=0");

        // 9b) WS default H_A8=1 vs H_A8=0 bit-exact parity (relu2 ungated + explicit UP_RW=128 vs default 64, silu gated, gelu_tanh gated).
        auto check_ws_ha8_uprw = [&](const char* tag, Case c, bool check_uprw) {
            ++n_ha8_pair;
            c.h_rot = 1;
            set_env_opt("KTQI_MOE_MODE", "i8");
            set_env_opt("KTQI_MOE_FORM", "prefill");
            set_env_opt("KTQI_MOE_H_A8", nullptr);
            set_env_opt("KTQI_MOE_UP_RW", nullptr);
            const DevRun r_on = run_dev(c, false, false, nullptr, false);
            set_env_opt("KTQI_MOE_H_A8", "0");
            const DevRun r_off = run_dev(c, false, false, nullptr, false);
            DevRun r_rw128 = r_on;
            if (check_uprw) {
                set_env_opt("KTQI_MOE_H_A8", nullptr);
                set_env_opt("KTQI_MOE_UP_RW", "128");
                r_rw128 = run_dev(c, false, false, nullptr, false);
            }
            set_env_opt("KTQI_MOE_UP_RW", nullptr);
            set_env_opt("KTQI_MOE_H_A8", nullptr);
            set_env_opt("KTQI_MOE_FORM", nullptr);
            set_env_opt("KTQI_MOE_MODE", nullptr);
            if (r_on.rc != RAD_OK || r_off.rc != RAD_OK || r_rw128.rc != RAD_OK) {
                fail(std::string(tag) + ": launch failed"); return;
            }
            if (r_on.y != r_off.y) fail(std::string(tag) + ": default H_A8=1 != H_A8=0");
            if (check_uprw && r_on.y != r_rw128.y) fail(std::string(tag) + ": default UP_RW=64 != UP_RW=128");
        };
        RNG = 0xFA800002ull;
        Case c_ws_up = make_case(48, 1792, 1536, 16, 4, 128, 1, 1, 2, 16, 2, true, true);
        c_ws_up.has_limit = 1; c_ws_up.limit = 16.0;
        check_ws_ha8_uprw("WS up relu2 H_A8 + UP_RW=128", c_ws_up, true);
        Case c_ws_silu = make_case(64, 512, 1024, 16, 4, 64, 1, 1, 2, 16, 2, true, false);
        check_ws_ha8_uprw("WS gate_up silu H_A8", c_ws_silu, false);
        Case c_ws_gelu = make_case(48, 512, 1024, 16, 4, 64, 1, 1, 2, 16, 2, true, false);
        c_ws_gelu.glu = "gelu_tanh"; c_ws_gelu.has_limit = 1; c_ws_gelu.limit = 2.0;
        check_ws_ha8_uprw("WS gate_up gelu_tanh H_A8", c_ws_gelu, false);
    }

    // 10) Ragged decode K-split (ksn=2, plus ksn=4 stress) with W_e=128 (empty K-slice kps==0),
    //     W_e=1664, 3712, 7168 across M=1 and M=4, chained and unchained, AUTO / DOT / F16.
    {
        const std::vector<int32_t> w_ks = { 128, 1664, 3712, 7168, 128, 256, 5120, 7168 };
        const int64_t ne = 8, ce = 4, nc = 2, max_W = 7168;
        auto check_rk_ks = [&](const char* tag, int64_t D, int64_t k, int64_t M) {
            ++n_rk_ks;
            RNG = 0x454B0001ull ^ (uint64_t)(D * 17 + k * 7 + M * 31);
            const int64_t T = M * k;
            Routing rt = make_routing(M, k, ne, 1, 0, 0, 0);
            // Force expert 0 (W_e=128, nkb_e=1 < ksn=2/4) to own at least 1 active row so kps==0 runs live.
            if (rt.off[1] == rt.off[0]) {
                rt.off.assign((size_t)(ne + 1), (int32_t)T);
                rt.off[0] = 0;
                int32_t pos = 0;
                for (int64_t e = 0; e < ne; ++e) {
                    rt.off[(size_t)e] = pos;
                    const int32_t cnt = (int32_t)((T - pos) / (ne - e) + ((e == 0 && pos == 0) ? 1 : 0));
                    pos = std::min<int32_t>((int32_t)T, pos + cnt);
                }
                rt.off[(size_t)ne] = (int32_t)T;
                for (int64_t r = 0; r < T; ++r) rt.sorted[(size_t)r] = (int32_t)r;
            }
            std::vector<uint16_t> a((size_t)(M * D));
            for (auto& x : a) x = f2bf(rndn());
            std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
            for (int64_t e = 0; e < ne; ++e) {
                ups[(size_t)e] = make_expert(32, w_ks[(size_t)e], D, false, 12.f / std::sqrt((float)D));
                dns[(size_t)e] = make_expert(32, D, w_ks[(size_t)e], false, 12.f / std::sqrt((float)w_ks[(size_t)e]));
            }
            std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
            std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
            for (int64_t ci = 0; ci < nc; ++ci) {
                std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
                for (int64_t el = 0; el < ce; ++el) {
                    const int64_t e = ci * ce + el;
                    wc.push_back(w_ks[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
                }
                up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
                dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
            }
            std::vector<RadParam> pu = {
                RAD_INT("M", M), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0)
            };
            std::vector<RadParam> pd = {
                RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1)
            };
            std::vector<uint16_t> h_ref((size_t)(T * max_W), 0), y_ref((size_t)(T * D), 0);
            {
                RadTensor ou[KTQI_UPRK_N_OPD] = {};
                ou[KTQI_UPRK_A] = mat_t(a.data(), RAD_BF16, M, D);
                ou[KTQI_UPRK_SORTED] = vec_t(rt.sorted.data(), RAD_I32, T);
                ou[KTQI_UPRK_OFFSET] = vec_t(rt.off.data(), RAD_I32, ne + 1);
                for (int64_t ci = 0; ci < nc; ++ci) {
                    ou[KTQI_UPRK_UP(ci)] = mk_rk_t(up_h[(size_t)ci].ptr, &up_sh[(size_t)(ci * 3)]);
                    ou[KTQI_UPRK_DN(ci)] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
                }
                ou[KTQI_UPRK_H] = mat_t(h_ref.data(), RAD_F16, T, max_W);
                RadArgs au{}; au.p = pu.data(); au.n_p = (int)pu.size(); au.t = ou; au.n_t = KTQI_UPRK_N_OPD;
                if (ktqi_moe_ref_up_rk(&au, nullptr) != RAD_OK) { fail(std::string(tag) + ": ref up"); return; }
                RadTensor od[KTQI_DNRK_N_OPD] = {};
                od[KTQI_DNRK_H] = mat_t(h_ref.data(), RAD_F16, T, max_W);
                od[KTQI_DNRK_SORTED] = vec_t(rt.sorted.data(), RAD_I32, T);
                od[KTQI_DNRK_OFFSET] = vec_t(rt.off.data(), RAD_I32, ne + 1);
                for (int64_t ci = 0; ci < nc; ++ci) od[KTQI_DNRK_DN0 + ci] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
                od[KTQI_DNRK_Y] = mat_t(y_ref.data(), RAD_BF16, T, D);
                RadArgs ad{}; ad.p = pd.data(); ad.n_p = (int)pd.size(); ad.t = od; ad.n_t = KTQI_DNRK_N_OPD;
                if (ktqi_moe_ref_dn_rk(&ad, nullptr) != RAD_OK) { fail(std::string(tag) + ": ref dn"); return; }
            }
            Arena ar;
            void* d_h = ar.up(h_ref.data(), h_ref.size() * 2);
            void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
            void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
            void* d_y = ar.get((size_t)(T * D) * 2);
            DevOp dd{};
            dd.p = pd;
            dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
            dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, max_W);
            dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
            dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);
            for (int64_t ci = 0; ci < nc; ++ci)
                dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes), &dn_sh[(size_t)(ci * 3)]);
            {
                RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
                set_env_opt("KTQI_MOE_MODE", "dot");
                const int64_t s_dot = PI.dn_rk->scratch(&sd);
                set_env_opt("KTQI_MOE_MODE", nullptr);
                const int64_t s_auto = PI.dn_rk->scratch(&sd);
                dd.scratch_bytes = std::max(s_dot, s_auto);
                dd.scratch = ar.get((size_t)dd.scratch_bytes);
            }
            auto run_dn_ks = [&](const char* mode_s, const char* ksn_s, bool ch, std::vector<uint16_t>* oy) -> int {
                set_env_opt("KTQI_MOE_MODE", mode_s);
                set_env_opt("KTQI_MOE_KSN", ksn_s);
                DevOp dop = dd;
                if (ch) dop.p.push_back(RAD_INT("chain", 1));
                HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
                const int rc = launch(PI.dn_rk, dop);
                HIPCHECK(hipDeviceSynchronize());
                oy->resize((size_t)(T * D));
                HIPCHECK(hipMemcpy(oy->data(), d_y, oy->size() * 2, hipMemcpyDeviceToHost));
                return rc;
            };
            auto y_rms = [&](const std::vector<uint16_t>& va, const std::vector<uint16_t>& vb) {
                double se = 0.0, sr = 0.0;
                for (size_t i = 0; i < va.size(); ++i) {
                    const double x = bf2f(va[i]), y = bf2f(vb[i]);
                    if (!std::isfinite(x)) return 1e9;
                    se += (x - y) * (x - y);
                    sr += y * y;
                }
                return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
            };
            const struct { const char* m; const char* k; const char* lbl; double lim_k1; } cfgs[] = {
                { nullptr, nullptr, "auto-ks2", 1.5e-3 },
                { "dot",   nullptr, "dot-ks2",  4.0e-3 },
                { "f16",   "2",     "f16-ks2",  1.5e-3 },
                { "f16",   "4",     "f16-ks4",  1.5e-3 },
            };
            for (const auto& cf : cfgs) {
                std::vector<uint16_t> y_c0, y_c1, y_rep, y_k1;
                int rc = run_dn_ks(cf.m, cf.k, false, &y_c0) |
                         run_dn_ks(cf.m, cf.k, true,  &y_c1) |
                         run_dn_ks(cf.m, cf.k, true,  &y_rep) |
                         run_dn_ks(cf.m, "1",  true,  &y_k1);
                if (rc != RAD_OK) { fail(std::string(tag) + " " + cf.lbl + ": launch rc"); continue; }
                if (y_c0 != y_c1) fail(std::string(tag) + " " + cf.lbl + ": chain=0 != chain=1");
                if (y_c1 != y_rep) fail(std::string(tag) + " " + cf.lbl + ": repeat launch non-deterministic");
                const double r_k1 = y_rms(y_c1, y_k1);
                const double r_ref = y_rms(y_c1, y_ref);
                if (r_k1 >= cf.lim_k1 || r_ref >= 3.5e-2) {
                    char s[224];
                    std::snprintf(s, sizeof s, "%s %s: vs ksn=1 %.3g (lim %.3g), vs ref %.3g",
                                  tag, cf.lbl, r_k1, cf.lim_k1, r_ref);
                    fail(s);
                }
            }
            set_env_opt("KTQI_MOE_KSN", nullptr);
            set_env_opt("KTQI_MOE_MODE", nullptr);
        };
        check_rk_ks("rk KS D512 k4 M1 chain",  512,  4, 1);
        check_rk_ks("rk KS D512 k4 M4",        512,  4, 4);
        check_rk_ks("rk KS D1536 k10 M1",     1536, 10, 1);
        check_rk_ks("rk KS D1536 k10 M4",     1536, 10, 4);
    }

    // 11) Persistent ragged prefill, EP4 ragged K-split, WS4 MT=6, and E=512 decode GPU parity checks:
    //     11a) Persistent work-stealing ragged prefill (n_tiles > 192) + warm single-launch SSUH (reps=3)
    //          + down_ragged BM=128 at T=40*E.
    //     11b) Compact ragged decode (up_ragged + down_ragged) with EP4 world_size=4 M=4 K-split (ksn=2)
    //          and per-expert skip across W_e < 2560 vs W_e >= 2560.
    //     11c) WS4 up CBG=2 MT=6 (rw=96) + fractional RELU2 T_OUTER (m=36, 40, 48) + warm SSUH.
    //     11d) WS4 E=512 1-WG decode unit table (exact nrows=16 and 17=16+1 boundary, chain=0 == chain=1).
    long n_rk_ws4 = 0;
    {
        auto launch_ws = [&](const RadKernelInfo* row, const DevOp& d, int world_size) -> int {
            RadArgs a{};
            a.t = d.t.data();
            a.n_t = (int)d.t.size();
            a.p = d.p.data();
            a.n_p = (int)d.p.size();
            a.scratch = d.scratch;
            a.scratch_bytes = d.scratch_bytes;
            a.world_size = world_size;
            return row->launch(&a, nullptr);
        };
        auto y_rms = [&](const std::vector<uint16_t>& va, const std::vector<uint16_t>& vb) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < va.size(); ++i) {
                const double x = bf2f(va[i]), y = bf2f(vb[i]);
                if (!std::isfinite(x)) return 1e9;
                se += (x - y) * (x - y);
                sr += y * y;
            }
            return sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
        };

        // 11a) Persistent work-stealing ragged prefill (n_tiles > 192) + warm single-launch SSUH (reps=3).
        {
            ++n_rk_ws4;
            const int64_t ne = 32, ce = 16, nc = 2, D = 1536, k = 10, M = 128, max_W = 3840;
            std::vector<int32_t> wp((size_t)ne);
            const int32_t w_pat[8] = { 128, 1664, 2432, 2560, 3712, 3840, 1792, 3840 };
            for (int64_t e = 0; e < ne; ++e) wp[(size_t)e] = w_pat[e & 7];
            RNG = 0x57EA1001ull;
            const Routing rt = make_routing(M, k, ne, 1, 0, 0, 0);
            const int64_t T = rt.T;
            std::vector<uint16_t> a((size_t)(M * D));
            for (auto& x : a) x = f2bf(rndn());
            std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
            const float gs = 12.f / std::sqrt((float)D);
            for (int64_t e = 0; e < ne; ++e) {
                ups[(size_t)e] = make_expert(32, wp[(size_t)e], D, false, gs);
                dns[(size_t)e] = make_expert(32, D, wp[(size_t)e], false, 12.f / std::sqrt((float)wp[(size_t)e]));
                if (e > 0) ups[(size_t)e].suh = ups[0].suh;  // shared suh across all experts
            }
            std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
            std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
            for (int64_t ci = 0; ci < nc; ++ci) {
                std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
                for (int64_t el = 0; el < ce; ++el) {
                    const int64_t e = ci * ce + el;
                    wc.push_back(wp[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
                }
                up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
                dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
            }
            // Non-shared suh variant for warm verdict==1 single-launch non-SSUH check.
            Expert up_mut = ups[1];
            up_mut.suh[0] ^= 0x0400u;
            std::vector<int32_t> wc0; std::vector<const Expert*> eu0;
            for (int64_t el = 0; el < ce; ++el) {
                wc0.push_back(wp[(size_t)el]);
                eu0.push_back(el == 1 ? &up_mut : &ups[(size_t)el]);
            }
            int64_t mut0_sh[3];
            RkHostBuf up_mut0 = pack_rk_chunk(1, D, 32, wc0, eu0, mut0_sh);

            Arena ar;
            void* d_a = ar.up(a.data(), a.size() * 2);
            void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
            void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
            void* d_h = ar.get((size_t)(T * max_W) * 2);
            void* d_y = ar.get((size_t)(T * D) * 2);
            std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
            for (int64_t ci = 0; ci < nc; ++ci) {
                d_up[(size_t)ci] = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
                d_dn[(size_t)ci] = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
            }
            void* d_up_mut0 = ar.up(up_mut0.ptr, up_mut0.bytes);

            DevOp du{}, dd{};
            du.p = { RAD_INT("M", M), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                     RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                     RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0) };
            dd.p = { RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                     RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                     RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1) };
            du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
            du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, M, D);
            du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
            du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, max_W);
            dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
            dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, max_W);
            dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
            dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);
            for (int64_t ci = 0; ci < nc; ++ci) {
                du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
                du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
                dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
            }
            set_env_opt("KTQI_MOE_MODE", "i8");
            set_env_opt("KTQI_MOE_H_A8", "0");
            {
                RadArgs sa{}; sa.p = du.p.data(); sa.n_p = (int)du.p.size();
                du.scratch_bytes = PI.up_rk->scratch(&sa); du.scratch = ar.get((size_t)du.scratch_bytes);
                RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size();
                dd.scratch_bytes = PI.dn_rk->scratch(&sd); dd.scratch = ar.get((size_t)dd.scratch_bytes);
            }
            set_env_opt("KTQI_MOE_H_A8", nullptr);
            auto run_up_ws = [&](const DevOp& op, const char* rw_s, const char* ssuh_s, int reps,
                                 std::vector<uint16_t>* oh) -> int {
                set_env_opt("KTQI_MOE_MODE", "i8");
                set_env_opt("KTQI_MOE_H_A8", "0");
                set_env_opt("KTQI_MOE_UP_RW", rw_s);
                set_env_opt("KTQI_MOE_SHARED_SUH", ssuh_s);
                int rc = RAD_OK;
                for (int r = 0; r < reps && rc == RAD_OK; ++r) {
                    HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * max_W) * 2));
                    rc = launch(PI.up_rk, op);
                    HIPCHECK(hipDeviceSynchronize());
                }
                oh->resize((size_t)(T * max_W));
                HIPCHECK(hipMemcpy(oh->data(), d_h, oh->size() * 2, hipMemcpyDeviceToHost));
                return rc;
            };
            auto cmp_owned_h = [&](const std::vector<uint16_t>& ha, const std::vector<uint16_t>& hb) -> long {
                long bad = 0;
                for (int64_t e = 0; e < ne; ++e)
                    for (int64_t r = rt.off[(size_t)e]; r < rt.off[(size_t)e + 1]; ++r)
                        for (int64_t col = 0; col < wp[(size_t)e]; ++col)
                            bad += ha[(size_t)(r * max_W + col)] != hb[(size_t)(r * max_W + col)];
                return bad;
            };
            std::vector<uint16_t> h64_no, h96_no, h128_no, h64_s, h96_s, h128_s, hm_no, hm_s;
            int rc_ws = 0;
            rc_ws |= run_up_ws(du, "64",  "0", 1, &h64_no);
            rc_ws |= run_up_ws(du, "96",  "0", 1, &h96_no);
            rc_ws |= run_up_ws(du, "128", "0", 1, &h128_no);
            rc_ws |= run_up_ws(du, "64",  "1", 3, &h64_s);
            rc_ws |= run_up_ws(du, "96",  "1", 3, &h96_s);
            rc_ws |= run_up_ws(du, "128", "1", 3, &h128_s);
            DevOp du_m = du;
            du_m.t[KTQI_UPRK_UP(0)] = mk_rk_t(d_up_mut0, mut0_sh);
            rc_ws |= run_up_ws(du_m, "96", "0", 1, &hm_no);
            rc_ws |= run_up_ws(du_m, "96", "1", 3, &hm_s);
            // down_ragged persistent work-stealing at T=1280 with KTQI_MOE_BM128_MULT=40 (BM=128) vs BM=64.
            HIPCHECK(hipMemcpy(d_h, h64_no.data(), h64_no.size() * 2, hipMemcpyHostToDevice));
            std::vector<uint16_t> y_bm128((size_t)(T * D)), y_bm64((size_t)(T * D));
            set_env_opt("KTQI_MOE_MODE", "i8");
            set_env_opt("KTQI_MOE_H_A8", "0");
            set_env_opt("KTQI_MOE_BM128_MULT", "40");
            HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
            rc_ws |= launch(PI.dn_rk, dd);
            HIPCHECK(hipDeviceSynchronize());
            HIPCHECK(hipMemcpy(y_bm128.data(), d_y, y_bm128.size() * 2, hipMemcpyDeviceToHost));
            set_env_opt("KTQI_MOE_BM128_MULT", "0");
            HIPCHECK(hipMemset(d_y, 0xA5, (size_t)(T * D) * 2));
            rc_ws |= launch(PI.dn_rk, dd);
            HIPCHECK(hipDeviceSynchronize());
            HIPCHECK(hipMemcpy(y_bm64.data(), d_y, y_bm64.size() * 2, hipMemcpyDeviceToHost));
            set_env_opt("KTQI_MOE_BM128_MULT", nullptr);
            set_env_opt("KTQI_MOE_SHARED_SUH", nullptr);
            set_env_opt("KTQI_MOE_UP_RW", nullptr);
            set_env_opt("KTQI_MOE_H_A8", nullptr);
            set_env_opt("KTQI_MOE_MODE", nullptr);
            if (rc_ws != RAD_OK) fail("11a persistent ragged prefill: launch failed");
            if (cmp_owned_h(h64_no, h96_no) != 0) fail("11a persistent ragged: rw=64 != rw=96");
            if (cmp_owned_h(h64_no, h128_no) != 0) fail("11a persistent ragged: rw=64 != rw=128");
            if (cmp_owned_h(h64_no, h64_s) != 0) fail("11a warm SSUH rw=64 != non-SSUH");
            if (cmp_owned_h(h96_no, h96_s) != 0) fail("11a warm SSUH rw=96 (CBG=2 MT=6) != non-SSUH");
            if (cmp_owned_h(h128_no, h128_s) != 0) fail("11a warm SSUH rw=128 != non-SSUH");
            if (cmp_owned_h(hm_no, hm_s) != 0) fail("11a warm non-SSUH fallback (verdict=1) failed");
            if (y_bm128 != y_bm64) fail("11a down_ragged persistent BM=128 (T=40*E) != BM=64");
        }

        // 11b) Compact ragged decode + EP4 world_size=4 M=4 K-split with per-expert W_e<2560 skip.
        {
            ++n_rk_ws4;
            const std::vector<int32_t> w_ep = {
                128, 1664, 2432, 2560, 3712, 5120, 7168, 256,
                128, 2432, 2560, 7168, 1664, 3712, 5120, 7168
            };
            const int64_t ne = (int64_t)w_ep.size(), ce = 8, nc = 2, D = 1536, k = 10, M = 4, max_W = 7168;
            RNG = 0xE9040040ull;
            const Routing rt = make_ep_routing(M, k, ne, 4, 0, 0);
            const int64_t T = rt.T;
            std::vector<uint16_t> a((size_t)(M * D));
            for (auto& x : a) x = f2bf(rndn());
            std::vector<Expert> ups((size_t)ne), dns((size_t)ne);
            for (int64_t e = 0; e < ne; ++e) {
                ups[(size_t)e] = make_expert(32, w_ep[(size_t)e], D, false, 12.f / std::sqrt((float)D));
                dns[(size_t)e] = make_expert(32, D, w_ep[(size_t)e], false, 12.f / std::sqrt((float)w_ep[(size_t)e]));
            }
            std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
            std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
            for (int64_t ci = 0; ci < nc; ++ci) {
                std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
                for (int64_t el = 0; el < ce; ++el) {
                    const int64_t e = ci * ce + el;
                    wc.push_back(w_ep[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
                }
                up_h[(size_t)ci] = pack_rk_chunk(1, D, 32, wc, eu, &up_sh[(size_t)(ci * 3)]);
                dn_h[(size_t)ci] = pack_rk_chunk(0, D, 32, wc, ed, &dn_sh[(size_t)(ci * 3)]);
            }
            std::vector<RadParam> pu = {
                RAD_INT("M", M), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
                RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", 16.0)
            };
            std::vector<RadParam> pd = {
                RAD_INT("M", M), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
                RAD_INT("top_k", k), RAD_INT("chunk_exp", ce), RAD_STR("dtype", "2"),
                RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1)
            };
            std::vector<uint16_t> h_ref((size_t)(T * max_W), 0), y_ref((size_t)(T * D), 0);
            {
                RadTensor ou[KTQI_UPRK_N_OPD] = {};
                ou[KTQI_UPRK_A] = mat_t(a.data(), RAD_BF16, M, D);
                ou[KTQI_UPRK_SORTED] = vec_t((void*)rt.sorted.data(), RAD_I32, T);
                ou[KTQI_UPRK_OFFSET] = vec_t((void*)rt.off.data(), RAD_I32, ne + 1);
                for (int64_t ci = 0; ci < nc; ++ci) {
                    ou[KTQI_UPRK_UP(ci)] = mk_rk_t(up_h[(size_t)ci].ptr, &up_sh[(size_t)(ci * 3)]);
                    ou[KTQI_UPRK_DN(ci)] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
                }
                ou[KTQI_UPRK_H] = mat_t(h_ref.data(), RAD_F16, T, max_W);
                RadArgs au{}; au.p = pu.data(); au.n_p = (int)pu.size(); au.t = ou; au.n_t = KTQI_UPRK_N_OPD;
                if (ktqi_moe_ref_up_rk(&au, nullptr) != RAD_OK) fail("11b: ref up failed");
                RadTensor od[KTQI_DNRK_N_OPD] = {};
                od[KTQI_DNRK_H] = mat_t(h_ref.data(), RAD_F16, T, max_W);
                od[KTQI_DNRK_SORTED] = vec_t((void*)rt.sorted.data(), RAD_I32, T);
                od[KTQI_DNRK_OFFSET] = vec_t((void*)rt.off.data(), RAD_I32, ne + 1);
                for (int64_t ci = 0; ci < nc; ++ci)
                    od[KTQI_DNRK_DN0 + ci] = mk_rk_t(dn_h[(size_t)ci].ptr, &dn_sh[(size_t)(ci * 3)]);
                od[KTQI_DNRK_Y] = mat_t(y_ref.data(), RAD_BF16, T, D);
                RadArgs ad{}; ad.p = pd.data(); ad.n_p = (int)pd.size(); ad.t = od; ad.n_t = KTQI_DNRK_N_OPD;
                if (ktqi_moe_ref_dn_rk(&ad, nullptr) != RAD_OK) fail("11b: ref dn failed");
            }
            Arena ar;
            void* d_a = ar.up(a.data(), a.size() * 2);
            void* d_h = ar.get((size_t)(T * max_W) * 2);
            void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
            void* d_o = ar.up(rt.off.data(), (size_t)(ne + 1) * 4);
            void* d_y = ar.get((size_t)(T * D) * 2);
            DevOp du{}, dd{};
            du.p = pu; dd.p = pd;
            du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
            du.t[KTQI_UPRK_A] = mat_t(d_a, RAD_BF16, M, D);
            du.t[KTQI_UPRK_SORTED] = vec_t(d_s, RAD_I32, T);
            du.t[KTQI_UPRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            du.t[KTQI_UPRK_H] = mat_t(d_h, RAD_F16, T, max_W);
            dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
            dd.t[KTQI_DNRK_H] = mat_t(d_h, RAD_F16, T, max_W);
            dd.t[KTQI_DNRK_SORTED] = vec_t(d_s, RAD_I32, T);
            dd.t[KTQI_DNRK_OFFSET] = vec_t(d_o, RAD_I32, ne + 1);
            dd.t[KTQI_DNRK_Y] = mat_t(d_y, RAD_BF16, T, D);
            for (int64_t ci = 0; ci < nc; ++ci) {
                void* up_dev = ar.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
                void* dn_dev = ar.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
                du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(up_dev, &up_sh[(size_t)(ci * 3)]);
                du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(dn_dev, &dn_sh[(size_t)(ci * 3)]);
                dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(dn_dev, &dn_sh[(size_t)(ci * 3)]);
            }
            {
                RadArgs su{}; su.p = du.p.data(); su.n_p = (int)du.p.size(); su.world_size = 4;
                set_env_opt("KTQI_MOE_MODE", "dot");
                const int64_t su_dot = PI.up_rk->scratch(&su);
                set_env_opt("KTQI_MOE_MODE", nullptr);
                du.scratch_bytes = std::max(su_dot, PI.up_rk->scratch(&su));
                du.scratch = ar.get((size_t)du.scratch_bytes);
                RadArgs sd{}; sd.p = dd.p.data(); sd.n_p = (int)dd.p.size(); sd.world_size = 4;
                set_env_opt("KTQI_MOE_MODE", "dot");
                const int64_t sd_dot = PI.dn_rk->scratch(&sd);
                set_env_opt("KTQI_MOE_MODE", nullptr);
                dd.scratch_bytes = std::max(sd_dot, PI.dn_rk->scratch(&sd));
                dd.scratch = ar.get((size_t)dd.scratch_bytes);
            }
            const char* ep_modes[] = { nullptr, "f16", "dot", "i8" };
            for (const char* ms : ep_modes) {
                auto run_ep_pair = [&](bool ch, const char* ksn_s, std::vector<uint16_t>* oy) -> int {
                    set_env_opt("KTQI_MOE_MODE", ms);
                    set_env_opt("KTQI_MOE_KSN", ksn_s);
                    DevOp uop = du, dop = dd;
                    if (ch) { uop.p.push_back(RAD_INT("chain", 1)); dop.p.push_back(RAD_INT("chain", 1)); }
                    HIPCHECK(hipMemset(d_h, 0x5A, (size_t)(T * max_W) * 2));
                    HIPCHECK(hipMemset(d_y, 0x5A, (size_t)(T * D) * 2));
                    int rc = launch_ws(PI.up_rk, uop, 4);
                    if (rc == RAD_OK) rc = launch_ws(PI.dn_rk, dop, 4);
                    HIPCHECK(hipDeviceSynchronize());
                    oy->resize((size_t)(T * D));
                    HIPCHECK(hipMemcpy(oy->data(), d_y, oy->size() * 2, hipMemcpyDeviceToHost));
                    return rc;
                };
                std::vector<uint16_t> y0, y1, y2, y_k1;
                int rc = run_ep_pair(false, nullptr, &y0) |
                         run_ep_pair(true,  nullptr, &y1) |
                         run_ep_pair(true,  nullptr, &y2) |
                         run_ep_pair(true,  "1",     &y_k1);
                if (rc != RAD_OK) { fail(std::string("11b EP4 M4 ") + (ms ? ms : "auto") + ": rc"); continue; }
                if (y0 != y1) fail(std::string("11b EP4 M4 ") + (ms ? ms : "auto") + ": chain=0 != chain=1");
                if (y1 != y2) fail(std::string("11b EP4 M4 ") + (ms ? ms : "auto") + ": non-deterministic");
                const double r_k1 = y_rms(y1, y_k1);
                const double r_ref = y_rms(y1, y_ref);
                if (r_k1 >= 4.0e-3 || r_ref >= 3.5e-2) {
                    char s[200];
                    std::snprintf(s, sizeof s, "11b EP4 M4 %s: vs ksn=1 %.3g, vs ref %.3g",
                                  ms ? ms : "auto", r_k1, r_ref);
                    fail(s);
                }
            }
            set_env_opt("KTQI_MOE_KSN", nullptr);
            set_env_opt("KTQI_MOE_MODE", nullptr);
        }

        // 11c) WS4 up CBG=2 MT=6 (rw=96) + fractional RELU2 T_OUTER (m=36, 40, 48) + warm SSUH (M=80 > 64).
        for (int m_r : {36, 40, 48}) {
            ++n_rk_ws4;
            RNG = 0xCB620000ull ^ (uint64_t)(m_r * 131);
            Case c = make_case(m_r, 1792, 1536, 16, 4, 80, 1, 1, 0, 0, 0, true, true);
            c.has_limit = 1;
            c.limit = 16.0;
            for (size_t e = 1; e < c.gu.size(); ++e) c.gu[e].suh = c.gu[0].suh;
            std::vector<uint16_t> h_ref, y_ref;
            if (ref_pair(c, true, true, &h_ref, &y_ref) != RAD_OK) {
                fail("11c: ref_pair failed");
                continue;
            }
            set_env_opt("KTQI_MOE_MODE", "i8");
            set_env_opt("KTQI_MOE_FORM", "prefill");
            set_env_opt("KTQI_MOE_SHARED_SUH", "1");
            set_env_opt("KTQI_MOE_UP_RW", "64");
            const DevRun r64 = run_dev(c, true, true, nullptr, false, 0, 3);
            set_env_opt("KTQI_MOE_UP_RW", "96");
            const DevRun r96 = run_dev(c, true, true, nullptr, false, 0, 3);
            set_env_opt("KTQI_MOE_UP_RW", "128");
            const DevRun r128 = run_dev(c, true, true, nullptr, false, 0, 3);
            set_env_opt("KTQI_MOE_SHARED_SUH", "0");
            set_env_opt("KTQI_MOE_UP_RW", "96");
            const DevRun r96_no = run_dev(c, true, true, nullptr, false, 0, 1);
            set_env_opt("KTQI_MOE_UP_RW", nullptr);
            set_env_opt("KTQI_MOE_SHARED_SUH", nullptr);
            set_env_opt("KTQI_MOE_FORM", nullptr);
            set_env_opt("KTQI_MOE_MODE", nullptr);
            if (r64.rc != RAD_OK || r96.rc != RAD_OK || r128.rc != RAD_OK || r96_no.rc != RAD_OK) {
                fail("11c WS4 up CBG=2 MT=6 / T_OUTER: launch failed");
            } else {
                if (r64.y != r96.y || r64.y != r128.y || r96.y != r96_no.y) {
                    char s[160];
                    std::snprintf(s, sizeof s, "11c m=%d: rw=64/96/128 or warm SSUH mismatch", m_r);
                    fail(s);
                }
                const Err ey = cmp(r96.y, y_ref, c, c.D, true);
                if (ey.zbad || ey.nbad || ey.rel_rms() >= 3.5e-2) {
                    char s[160];
                    std::snprintf(s, sizeof s, "11c m=%d: rel_rms %.3g zbad %ld nbad %ld",
                                  m_r, ey.rel_rms(), ey.zbad, ey.nbad);
                    fail(s);
                }
            }
        }

        // 11d) WS4 E=512 1-WG decode unit table (exact nrows=16 and 17=16+1 boundary, chain=0 == chain=1).
        {
            ++n_rk_ws4;
            RNG = 0x512DEC00ull;
            std::vector<int> lens(512, 0);
            lens[0] = 1; lens[1] = 2; lens[63] = 1; lens[64] = 3;
            lens[255] = 16; lens[256] = 1; lens[510] = 2; lens[511] = 17;
            // protect=2, active=43, trail=3 -> T=48 <= 64 (engages 1-WG decode unit table).
            Case c512 = make_custom_case(40, 256, 256, lens, 2, 3, {255, 511}, 1, true, true, 16.0, nullptr);
            std::vector<uint16_t> h_ref, y_ref;
            if (ref_pair(c512, false, false, &h_ref, &y_ref) != RAD_OK) {
                fail("11d E=512 decode unit table: ref_pair failed");
            } else {
                const char* dec_modes[] = { nullptr, "f16", "dot", "i8" };
                for (const char* ms : dec_modes) {
                    set_env_opt("KTQI_MOE_MODE", ms);
                    set_env_opt("KTQI_MOE_FORM", "decode");
                    const DevRun d0 = run_dev(c512, false, false, nullptr, false);
                    const DevRun d1 = run_dev(c512, false, false, nullptr, true);
                    if (d0.rc != RAD_OK || d1.rc != RAD_OK) {
                        fail(std::string("11d E=512 ") + (ms ? ms : "auto") + ": launch failed");
                    } else {
                        if (d0.y != d1.y) fail(std::string("11d E=512 ") + (ms ? ms : "auto") + ": chain=0 != chain=1");
                        const Err ey = cmp(d1.y, y_ref, c512, c512.D, true);
                        if (ey.zbad || ey.nbad || ey.rel_rms() >= 3.5e-2) {
                            char s[160];
                            std::snprintf(s, sizeof s, "11d E=512 %s: rel_rms %.3g zbad %ld nbad %ld",
                                          ms ? ms : "auto", ey.rel_rms(), ey.zbad, ey.nbad);
                            fail(s);
                        }
                    }
                }
                set_env_opt("KTQI_MOE_FORM", nullptr);
                set_env_opt("KTQI_MOE_MODE", nullptr);
            }
        }
    }

    std::printf("F Flash-422B suite: %ld WS chain checks, %ld BM=128 K=896 check, %ld up_mod4 checks, "
                "%ld ragged GPU checks, %ld EP4 ragged decode checks, %ld ragged prefill checks, "
                "%ld down_ragged_gather checks, %ld compact worklist checks, %ld h_a8 pair checks, "
                "%ld ragged KS checks, %ld ragged/WS4 parity checks; worst rel_rms h %.3g y %.3g\n",
                n_chain, n_bm128, n_up4, n_rk, n_rk_ep, n_rk_pre, n_dn_rkg, n_rk_wl, n_ha8_pair, n_rk_ks,
                n_rk_ws4, worst_h_rms, worst_y_rms);
}

static void bench_shape(const BenchShape& sh) {
    Arena war;
    BenchWeights bw;
    RNG = 0x5A17FACE00000001ull ^ (uint64_t)(sh.W * 131 + sh.D * 17 + sh.ne + sh.m_gu * 7 + sh.m_dn);
    if (sh.ungated && !PI.up) {
        std::printf("\n%s: moe_ktq_up row missing\n", sh.name);
        return;
    }
    const int first_op = sh.ungated ? KTQI_MOE_UP : KTQI_MOE_GATE_UP;
    const RadKernelInfo* first_row = sh.ungated ? PI.up : PI.gu;
    const int64_t N_first = sh.ungated ? sh.W : 2 * sh.W;
    if (!build_bench_weights(sh, war, &bw)) {
        std::printf("\n%s: weight layout/relayout failed\n", sh.name);
        return;
    }
    std::printf("\n%s | %s K%s dn K%s | E=%lld k=%lld ep=%d [%s %lldx%lld, dn %lldx%lld] h_rot=%d limit=%.1f\n",
                sh.name, sh.ungated ? "up" : "gu", bw.rate_gu, bw.rate_dn, (long long)sh.ne, (long long)sh.k,
                sh.ep_world, sh.ungated ? "up" : "gu", (long long)N_first, (long long)sh.D, (long long)sh.D,
                (long long)sh.W, sh.h_rot, sh.limit);
    std::printf("%4s %5s %4s | %8s %8s %8s %8s %9s | %8s %8s %8s %9s\n",
                "M", "rows", "live",
                "ch0_gu", "ch0_dn", "ch0_dng", "ch0_pair", "ch0_tok/s",
                "ch1_gu", "ch1_dn", "ch1_pair", "ch1_tok/s");
    std::fflush(stdout);

    const KtqiMoePos* at_gu = ktqi_moe_positions(first_op);
    const KtqiMoePos* at_dn = ktqi_moe_positions(KTQI_MOE_DOWN);
    const std::vector<int64_t> def_toks = sh.ep_world > 1
        ? std::vector<int64_t>{1, 4, 5, 2048, 4096}
        : std::vector<int64_t>{1, 2, 4, 6, 8, 16, 64, 256, 2048};
    const std::vector<int64_t> toks = BENCH_TOKENS.empty() ? def_toks : BENCH_TOKENS;
    for (int64_t ntok : toks) {   // 2048: a prefill chunk (~128 rows an expert at top_k 8 of 128)
        RNG = 0x1234567ull + (uint64_t)ntok;
        Routing rt = make_ep_routing(ntok, sh.k, sh.ne, sh.ep_world, 0, 0);
        if (sh.ep_world > 1 && ntok == 1) {
            for (int tries = 0; tries < 32 && rt.off[(size_t)sh.ne] < 2; ++tries)
                rt = make_ep_routing(ntok, sh.k, sh.ne, sh.ep_world, 0, 0);
        }
        const int64_t T = rt.T;
        const int64_t active_rows = rt.off[(size_t)sh.ne];
        std::vector<Routing> rts;   // --cold: the other routings (same T)
        for (int c = 1; c < BENCH_COLD; ++c) rts.push_back(make_ep_routing(ntok, sh.k, sh.ne, sh.ep_world, 0, 0));
        std::vector<uint16_t> a((size_t)(ntok * sh.D));
        for (auto& x : a) x = f2bf(rndn());

        Arena ar;
        void* dx = ar.up(a.data(), a.size() * 2);
        void* dh = ar.get((size_t)(T * sh.W) * 2);
        HIPCHECK(hipMemset(dh, 0, (size_t)(T * sh.W) * 2));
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
        g.scratch_bytes = first_row->scratch(&ag);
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
        const double tg0 = time_us([&] { if (launch(first_row, gs[nxt()]) != RAD_OK) std::exit(3); }, it);
        const double td0 = time_us([&] { if (launch(PI.dn, ds[nxt()]) != RAD_OK) std::exit(3); }, it);
        const double tp0 = time_us([&] { const size_t c = nxt(); if (launch(first_row, gs[c]) != RAD_OK || launch(PI.dn, ds[c]) != RAD_OK) std::exit(3); }, it);

        double tdng0 = 0.0;
        if (PI.dng && ntok >= 65) {
            const KtqiMoePos* at_dng = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
            DevOp dng;
            dng.p = d.p;
            dng.p.push_back(RAD_INT("hc", 4));
            dng.p.push_back(RAD_STR("act", "sigmoid"));
            dng.t.assign(KTQI_DNG_N_OPD, RadTensor{});
            dng.t[KTQI_DNG_H]      = th;
            dng.t[KTQI_DNG_SORTED] = ts;
            dng.t[KTQI_DNG_OFFSET] = to;
            for (int cl = 0; cl < 2; ++cl)
                for (int p = 0; p < KTQI_MP_N; ++p)
                    if (at_dng->plane[cl][p] >= 0 && at_dn->plane[cl][p] >= 0)
                        dng.t[(size_t)at_dng->plane[cl][p]] = d.t[(size_t)at_dn->plane[cl][p]];
            std::vector<float> ew_h((size_t)(ntok * sh.k), 0.125f);
            void* d_sh = ar.get((size_t)(ntok * sh.D) * 2);
            void* d_sg = ar.get((size_t)ntok * 2);
            void* d_inj = ar.get((size_t)(ntok * 4) * 2);
            void* d_hc = ar.get((size_t)(ntok * 4 * sh.D) * 2);
            HIPCHECK(hipMemset(d_sh, 0, (size_t)(ntok * sh.D) * 2));
            HIPCHECK(hipMemset(d_sg, 0, (size_t)ntok * 2));
            HIPCHECK(hipMemset(d_inj, 0, (size_t)(ntok * 4) * 2));
            HIPCHECK(hipMemset(d_hc, 0, (size_t)(ntok * 4 * sh.D) * 2));
            dng.t[KTQI_DNG_EW]   = mat_t(ar.up(ew_h.data(), ew_h.size() * 4), RAD_F32, ntok, sh.k);
            dng.t[KTQI_DNG_SH]   = mat_t(d_sh, RAD_BF16, ntok, sh.D);
            dng.t[KTQI_DNG_SG]   = mat_t(d_sg, RAD_BF16, ntok, 1);
            dng.t[KTQI_DNG_INJ]  = mat_t(d_inj, RAD_BF16, ntok, 4);
            dng.t[KTQI_DNG_HC_H] = mat_t(d_hc, RAD_BF16, ntok, 4 * sh.D);
            RadArgs sa{}; sa.p = dng.p.data(); sa.n_p = (int)dng.p.size();
            dng.scratch_bytes = PI.dng->scratch(&sa);
            if (dng.scratch_bytes > 0) {
                dng.scratch = ar.get((size_t)dng.scratch_bytes);
                tdng0 = time_us([&] { if (launch(PI.dng, dng) != RAD_OK) std::exit(3); }, it);
            }
        }
        char dng_s[16];
        if (tdng0 > 0.0) std::snprintf(dng_s, sizeof dng_s, "%.1f", tdng0);
        else std::snprintf(dng_s, sizeof dng_s, "n/a");

        if (ntok <= 64 && BENCH_COLD == 1) {
            DevOp g1 = g, d1 = d;
            g1.p.push_back(RAD_INT("chain", 1));
            d1.p.push_back(RAD_INT("chain", 1));
            const double tg1 = time_us([&] { if (launch(first_row, g1) != RAD_OK) std::exit(3); }, it);
            const double td1 = time_us([&] { if (launch(PI.dn, d1) != RAD_OK) std::exit(3); }, it);
            const double tp1 = time_us([&] { if (launch(first_row, g1) != RAD_OK || launch(PI.dn, d1) != RAD_OK) std::exit(3); }, it);
            char c1g[16], c1d[16], c1p[16], c1t[16];
            std::snprintf(c1g, sizeof c1g, "%.1f", tg1);
            std::snprintf(c1d, sizeof c1d, "%.1f", td1);
            std::snprintf(c1p, sizeof c1p, "%.1f", tp1);
            std::snprintf(c1t, sizeof c1t, "%.0f", ntok * 1e6 / tp1);
            std::printf("%4lld %5lld %4d | %8.1f %8.1f %8s %8.1f %9.0f | %8s %8s %8s %9s\n",
                        (long long)ntok, (long long)active_rows, live, tg0, td0, dng_s, tp0, ntok * 1e6 / tp0, c1g, c1d, c1p, c1t);
        } else {   // chained timings: hot routing only (n/a with --cold)
            std::printf("%4lld %5lld %4d | %8.1f %8.1f %8s %8.1f %9.0f | %8s %8s %8s %9s\n",
                        (long long)ntok, (long long)active_rows, live, tg0, td0, dng_s, tp0, ntok * 1e6 / tp0, "n/a", "n/a", "n/a", "n/a");
        }
        std::fflush(stdout);
    }
}

struct RkBenchShape {
    const char* name;
    int m_up, m_dn;
    int64_t D, ne, chunk_exp, k;
    int h_rot;
    double limit;
    int ep_world;
    int profile;  // 0: Flash-422B L16 (avg 1792), 1: Flash-422B L05..L30 avg (avg 3834)
};

static std::vector<int32_t> build_rk_bench_widths(int64_t ne, int64_t chunk_exp, int profile) {
    std::vector<int32_t> w((size_t)ne, 1664);
    const int64_t nc = ne / chunk_exp;
    if (profile == 0) {
        // Exact mean 1792.0 across 128 experts (min 1664, max 7168 in every chunk).
        for (int64_t ci = 0; ci < nc; ++ci) w[(size_t)(ci * chunk_exp)] = 7168;
        if (ne >= 2) w[1] = 7040;
    } else {
        // Exact mean 3834.0 per 64-expert chunk (21x1664, 10x2688, 11x3840, 8x5120, 14x7168 = 1917*128).
        std::vector<int32_t> chunk_w;
        chunk_w.reserve((size_t)chunk_exp);
        for (int i = 0; i < 21; ++i) chunk_w.push_back(1664);
        for (int i = 0; i < 10; ++i) chunk_w.push_back(2688);
        for (int i = 0; i < 11; ++i) chunk_w.push_back(3840);
        for (int i = 0; i <  8; ++i) chunk_w.push_back(5120);
        for (int i = 0; i < 14; ++i) chunk_w.push_back(7168);
        while ((int64_t)chunk_w.size() < chunk_exp) chunk_w.push_back(3840);
        // Deterministic coprime stride permutation so expert widths are mixed inside each chunk.
        for (int64_t ci = 0; ci < nc; ++ci)
            for (int64_t el = 0; el < chunk_exp; ++el)
                w[(size_t)(ci * chunk_exp + el)] = chunk_w[(size_t)((el * 19 + ci * 7) % chunk_exp)];
    }
    return w;
}

static void bench_ragged_shape(const RkBenchShape& sh) {
    if (!PI.up_rk || !PI.dn_rk) {
        std::printf("\n%s: ragged rows missing\n", sh.name);
        return;
    }
    const int64_t nc = sh.ne / sh.chunk_exp;
    const std::vector<int32_t> W_exp = build_rk_bench_widths(sh.ne, sh.chunk_exp, sh.profile);
    int64_t max_W = 0, min_W = W_exp[0], sum_W = 0;
    for (int32_t w : W_exp) {
        if (w > max_W) max_W = w;
        if (w < min_W) min_W = w;
        sum_W += w;
    }
    const double avg_W = (double)sum_W / (double)sh.ne;

    RNG = 0x5A17FACE11000001ull ^ (uint64_t)(sh.profile * 131 + sh.D * 17 + sh.ne + sh.m_up * 7 + sh.m_dn);
    std::vector<Expert> ups((size_t)sh.ne), dns((size_t)sh.ne);
    const float gs = 12.f / std::sqrt((float)sh.D);
    for (int64_t e = 0; e < sh.ne; ++e) {
        const float ds = 12.f / std::sqrt((float)W_exp[(size_t)e]);
        ups[(size_t)e] = make_expert(sh.m_up, W_exp[(size_t)e], sh.D, false, gs);
        dns[(size_t)e] = make_expert(sh.m_dn, sh.D, W_exp[(size_t)e], false, ds);
    }
    if (BENCH_SHARED_SUH && sh.ne > 0) {
        for (int64_t e = 1; e < sh.ne; ++e) ups[(size_t)e].suh = ups[0].suh;
    }
    std::vector<RkHostBuf> up_h((size_t)nc), dn_h((size_t)nc);
    std::vector<int64_t> up_sh((size_t)(nc * 3)), dn_sh((size_t)(nc * 3));
    for (int64_t ci = 0; ci < nc; ++ci) {
        std::vector<int32_t> wc; std::vector<const Expert*> eu, ed;
        for (int64_t el = 0; el < sh.chunk_exp; ++el) {
            const int64_t e = ci * sh.chunk_exp + el;
            wc.push_back(W_exp[(size_t)e]); eu.push_back(&ups[(size_t)e]); ed.push_back(&dns[(size_t)e]);
        }
        up_h[(size_t)ci] = pack_rk_chunk(1, sh.D, sh.m_up, wc, eu, &up_sh[(size_t)(ci * 3)]);
        dn_h[(size_t)ci] = pack_rk_chunk(0, sh.D, sh.m_dn, wc, ed, &dn_sh[(size_t)(ci * 3)]);
    }

    Arena war;
    std::vector<void*> d_up((size_t)nc), d_dn((size_t)nc);
    for (int64_t ci = 0; ci < nc; ++ci) {
        d_up[(size_t)ci] = war.up(up_h[(size_t)ci].ptr, up_h[(size_t)ci].bytes);
        d_dn[(size_t)ci] = war.up(dn_h[(size_t)ci].ptr, dn_h[(size_t)ci].bytes);
    }

    char dt_up[16], dt_dn[16];
    ktqi_rate_str(sh.m_up, dt_up);
    ktqi_rate_str(sh.m_dn, dt_dn);
    std::printf("\n%s | up K%s dn K%s | E=%lld nc=%lld ce=%lld k=%lld ep=%d D=%lld W=[%lld..%lld avg %.1f] h_rot=%d\n",
                sh.name, dt_up, dt_dn, (long long)sh.ne, (long long)nc, (long long)sh.chunk_exp,
                (long long)sh.k, sh.ep_world, (long long)sh.D, (long long)min_W, (long long)max_W, avg_W, sh.h_rot);
    std::printf("%4s %5s %4s | %8s %8s %8s %8s %8s %9s | %8s %8s %8s %9s\n",
                "M", "rows", "live",
                "ch0_up", "ch0_dn", "ch0_rkg", "ch0_pair", "ch0_pg", "ch0_tok/s",
                "ch1_up", "ch1_dn", "ch1_pair", "ch1_tok/s");
    std::fflush(stdout);

    const std::vector<int64_t> toks = BENCH_TOKENS.empty()
        ? std::vector<int64_t>{1, 4, 5, 2048, 4096}
        : BENCH_TOKENS;
    for (int64_t ntok : toks) {
        RNG = 0x1234567ull + (uint64_t)ntok;
        Routing rt = make_ep_routing(ntok, sh.k, sh.ne, sh.ep_world, 0, 0);
        if (sh.ep_world > 1 && ntok == 1) {
            for (int tries = 0; tries < 32 && rt.off[(size_t)sh.ne] < 2; ++tries)
                rt = make_ep_routing(ntok, sh.k, sh.ne, sh.ep_world, 0, 0);
        }
        const int64_t T = rt.T;
        const int64_t active_rows = rt.off[(size_t)sh.ne];
        std::vector<Routing> rts;
        for (int c = 1; c < BENCH_COLD; ++c) rts.push_back(make_ep_routing(ntok, sh.k, sh.ne, sh.ep_world, 0, 0));
        std::vector<uint16_t> a((size_t)(ntok * sh.D));
        for (auto& x : a) x = f2bf(rndn());

        Arena ar;
        void* d_a = ar.up(a.data(), a.size() * 2);
        void* d_h = ar.get((size_t)(T * max_W) * 2);
        HIPCHECK(hipMemset(d_h, 0, (size_t)(T * max_W) * 2));
        void* d_y = ar.get((size_t)(T * sh.D) * 2);
        void* d_s = ar.up(rt.sorted.data(), (size_t)T * 4);
        void* d_o = ar.up(rt.off.data(), (size_t)(sh.ne + 1) * 4);
        const RadTensor tx = mat_t(d_a, RAD_BF16, ntok, sh.D);
        const RadTensor th = mat_t(d_h, RAD_F16, T, max_W);
        const RadTensor ty = mat_t(d_y, RAD_BF16, T, sh.D);
        const RadTensor ts = vec_t(d_s, RAD_I32, T);
        const RadTensor to = vec_t(d_o, RAD_I32, sh.ne + 1);

        DevOp du{}, dd{};
        du.p = { RAD_INT("M", ntok), RAD_INT("N", max_W), RAD_INT("K", sh.D), RAD_INT("n_expert", sh.ne),
                 RAD_INT("top_k", sh.k), RAD_INT("chunk_exp", sh.chunk_exp),
                 RAD_STR("dtype", dt_up), RAD_STR("codebook", "mad"),
                 RAD_INT("h_rot", sh.h_rot), RAD_STR("act", "relu2"), RAD_F64("limit", sh.limit) };
        dd.p = { RAD_INT("M", ntok), RAD_INT("N", sh.D), RAD_INT("K", max_W), RAD_INT("n_expert", sh.ne),
                 RAD_INT("top_k", sh.k), RAD_INT("chunk_exp", sh.chunk_exp),
                 RAD_STR("dtype", dt_dn), RAD_STR("codebook", "mad"), RAD_INT("h_rot", sh.h_rot) };
        du.t.assign(KTQI_UPRK_N_OPD, RadTensor{});
        du.t[KTQI_UPRK_A] = tx; du.t[KTQI_UPRK_SORTED] = ts; du.t[KTQI_UPRK_OFFSET] = to; du.t[KTQI_UPRK_H] = th;
        dd.t.assign(KTQI_DNRK_N_OPD, RadTensor{});
        dd.t[KTQI_DNRK_H] = th; dd.t[KTQI_DNRK_SORTED] = ts; dd.t[KTQI_DNRK_OFFSET] = to; dd.t[KTQI_DNRK_Y] = ty;
        for (int64_t ci = 0; ci < nc; ++ci) {
            du.t[KTQI_UPRK_UP(ci)] = mk_rk_t(d_up[(size_t)ci], &up_sh[(size_t)(ci * 3)]);
            if (sh.h_rot) du.t[KTQI_UPRK_DN(ci)] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
            dd.t[KTQI_DNRK_DN0 + ci] = mk_rk_t(d_dn[(size_t)ci], &dn_sh[(size_t)(ci * 3)]);
        }

        RadArgs au{}, ad{};
        au.p = du.p.data(); au.n_p = (int)du.p.size();
        ad.p = dd.p.data(); ad.n_p = (int)dd.p.size();
        du.scratch_bytes = PI.up_rk->scratch(&au);
        dd.scratch_bytes = PI.dn_rk->scratch(&ad);
        if (du.scratch_bytes < 0 || dd.scratch_bytes < 0) {
            std::printf("%4lld scratch failed\n", (long long)ntok);
            return;
        }
        du.scratch = ar.get((size_t)du.scratch_bytes);
        dd.scratch = ar.get((size_t)dd.scratch_bytes);

        int live = 0;
        for (int64_t e = 0; e < sh.ne; ++e) live += rt.off[(size_t)e + 1] > rt.off[(size_t)e];
        const int it = ntok <= 16 ? 200 : ntok <= 64 ? 60 : ntok <= 256 ? 30 : 6;

        std::vector<DevOp> us{du}, ds{dd};
        for (const Routing& r2 : rts) {
            DevOp u2 = du, d2 = dd;
            const RadTensor ts2 = vec_t(ar.up(r2.sorted.data(), (size_t)T * 4), RAD_I32, T);
            const RadTensor to2 = vec_t(ar.up(r2.off.data(), (size_t)(sh.ne + 1) * 4), RAD_I32, sh.ne + 1);
            u2.t[KTQI_UPRK_SORTED] = ts2; u2.t[KTQI_UPRK_OFFSET] = to2;
            d2.t[KTQI_DNRK_SORTED] = ts2; d2.t[KTQI_DNRK_OFFSET] = to2;
            us.push_back(u2); ds.push_back(d2);
        }
        size_t ci = 0;
        auto nxt = [&] { const size_t c = ci; ci = (ci + 1) % us.size(); return c; };
        const double tu0 = time_us([&] { if (launch(PI.up_rk, us[nxt()]) != RAD_OK) std::exit(3); }, it);
        const double td0 = time_us([&] { if (launch(PI.dn_rk, ds[nxt()]) != RAD_OK) std::exit(3); }, it);
        const double tp0 = time_us([&] { const size_t c = nxt(); if (launch(PI.up_rk, us[c]) != RAD_OK || launch(PI.dn_rk, ds[c]) != RAD_OK) std::exit(3); }, it);

        double trkg0 = 0.0, tpg0 = 0.0;
        if (PI.dn_rkg && ntok >= 65) {
            DevOp rkg{};
            rkg.p = { RAD_INT("n_expert", sh.ne), RAD_INT("n_chunks", nc), RAD_INT("chunk_exp", sh.chunk_exp),
                      RAD_INT("top_k", sh.k), RAD_INT("K", max_W), RAD_INT("N", sh.D), RAD_INT("m", sh.m_dn),
                      RAD_STR("codebook", "mad"), RAD_INT("h_rot", sh.h_rot), RAD_INT("hc_n", 0),
                      RAD_INT("gated", 0), RAD_INT("M", ntok) };
            rkg.t.assign(KTQI_DNRKG_N_OPD, RadTensor{});
            rkg.t[KTQI_DNRKG_X] = th; rkg.t[KTQI_DNRKG_SORTED] = ts; rkg.t[KTQI_DNRKG_OFF] = to;
            std::vector<float> ew_h((size_t)(ntok * sh.k), 0.1f);
            void* d_yg = ar.get((size_t)(ntok * sh.D) * 2);
            rkg.t[KTQI_DNRKG_EW] = mat_t(ar.up(ew_h.data(), ew_h.size() * 4), RAD_F32, ntok, sh.k);
            for (int64_t cj = 0; cj < nc; ++cj)
                rkg.t[KTQI_DNRKG_DN0 + cj] = mk_rk_t(d_dn[(size_t)cj], &dn_sh[(size_t)(cj * 3)]);
            rkg.t[KTQI_DNRKG_Y] = mat_t(d_yg, RAD_BF16, ntok, sh.D);
            RadArgs sr{}; sr.p = rkg.p.data(); sr.n_p = (int)rkg.p.size();
            rkg.scratch_bytes = PI.dn_rkg->scratch(&sr);
            if (rkg.scratch_bytes > 0) {
                rkg.scratch = ar.get((size_t)rkg.scratch_bytes);
                trkg0 = time_us([&] { if (launch(PI.dn_rkg, rkg) != RAD_OK) std::exit(3); }, it);
                tpg0 = time_us([&] { if (launch(PI.up_rk, du) != RAD_OK || launch(PI.dn_rkg, rkg) != RAD_OK) std::exit(3); }, it);
            }
        }
        char rkg_s[16], pg_s[16];
        if (trkg0 > 0.0) { std::snprintf(rkg_s, sizeof rkg_s, "%.1f", trkg0); std::snprintf(pg_s, sizeof pg_s, "%.1f", tpg0); }
        else { std::snprintf(rkg_s, sizeof rkg_s, "n/a"); std::snprintf(pg_s, sizeof pg_s, "n/a"); }

        if (ntok <= 64 && BENCH_COLD == 1) {
            DevOp u1 = du, d1 = dd;
            u1.p.push_back(RAD_INT("chain", 1));
            d1.p.push_back(RAD_INT("chain", 1));
            const double tu1 = time_us([&] { if (launch(PI.up_rk, u1) != RAD_OK) std::exit(3); }, it);
            const double td1 = time_us([&] { if (launch(PI.dn_rk, d1) != RAD_OK) std::exit(3); }, it);
            const double tp1 = time_us([&] { if (launch(PI.up_rk, u1) != RAD_OK || launch(PI.dn_rk, d1) != RAD_OK) std::exit(3); }, it);
            char c1u[16], c1d[16], c1p[16], c1t[16];
            std::snprintf(c1u, sizeof c1u, "%.1f", tu1);
            std::snprintf(c1d, sizeof c1d, "%.1f", td1);
            std::snprintf(c1p, sizeof c1p, "%.1f", tp1);
            std::snprintf(c1t, sizeof c1t, "%.0f", ntok * 1e6 / tp1);
            std::printf("%4lld %5lld %4d | %8.1f %8.1f %8s %8.1f %8s %9.0f | %8s %8s %8s %9s\n",
                        (long long)ntok, (long long)active_rows, live, tu0, td0, rkg_s, tp0, pg_s,
                        ntok * 1e6 / tp0, c1u, c1d, c1p, c1t);
        } else {
            std::printf("%4lld %5lld %4d | %8.1f %8.1f %8s %8.1f %8s %9.0f | %8s %8s %8s %9s\n",
                        (long long)ntok, (long long)active_rows, live, tu0, td0, rkg_s, tp0, pg_s,
                        ntok * 1e6 / tp0, "n/a", "n/a", "n/a", "n/a");
        }
        std::fflush(stdout);
    }
}

static void run_bench() {
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    const char* mode_env = std::getenv("KTQI_MOE_MODE");
    const char* ha8_env = std::getenv("KTQI_MOE_H_A8");
    const char* uprw_env = std::getenv("KTQI_MOE_UP_RW");
    std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);
    std::printf("KTQI_MOE_MODE: %s, KTQI_MOE_H_A8: %s, KTQI_MOE_UP_RW: %s\n",
                (mode_env && *mode_env) ? mode_env : "<unset (plugin default)>",
                (ha8_env && *ha8_env) ? ha8_env : "<unset (1)>",
                (uprw_env && *uprw_env) ? uprw_env : "<unset (64)>");
    std::printf("r4dchain: ch0 = chain=0 (unchained), ch1 = chain=1 (r4dchain for M <= 64, n/a above 64)\n");
    std::printf("timing: warmup >= 30 ms, 7 reps x iters (M<=16: 200, M=64: 60, M=256: 30, M=2048: 6), min rep (us)\n");
    std::printf("routings cycled a timed loop: %d%s, shared_suh: %s\n",
                BENCH_COLD, BENCH_COLD > 1 ? " (--cold)" : "", BENCH_SHARED_SUH ? "on" : "off");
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
        { "Ling 3.1/3.2 TP2 W384 E512 (K4.0)", 64, 64,  384, 2560, 512,  8, 1,  0.0 },
        { "Ling 3.1/3.2 TP2 W384 E512 (K3.5)", 56, 56,  384, 2560, 512,  8, 1,  0.0 },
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
        { "NemoChonk-95B TP2 (K3.5)",          56, 56, 2048,  768, 512, 10, 1, 16.0, true },
        // NemoChonk-Flash-422B (hidden 1536, ff 7168, 512 experts, top_k 10, ungated relu2, limit 16.0)
        { "NemoChonk-Flash-422B TP4 WS (K3.0)",       48, 48, 1792, 1536, 512, 10, 1, 16.0, true, 1 },
        { "NemoChonk-Flash-422B TP4 WS (K2.0)",       32, 32, 1792, 1536, 512, 10, 1, 16.0, true, 1 },
        { "NemoChonk-Flash-422B TP8 WS (K3.0)",       48, 48,  896, 1536, 512, 10, 1, 16.0, true, 1 },
        { "NemoChonk-Flash-422B TP8 WS (K4.0)",       64, 64,  896, 1536, 512, 10, 1, 16.0, true, 1 },
        { "NemoChonk-Flash-422B EP4 (K2.0)",          32, 32, 7168, 1536, 128, 10, 1, 16.0, true, 1 },
        { "NemoChonk-Flash-422B EP4 WS4 W7168 (K2.0)",32, 32, 7168, 1536, 128, 10, 1, 16.0, true, 4 },
        { "NemoChonk-Flash-422B EP8 (K3.0)",          48, 48, 7168, 1536,  64, 10, 1, 16.0, true, 1 },
    };
    for (const BenchShape& sh : shapes) {
        bool take = BENCH_SHAPES.empty();
        for (const std::string& f : BENCH_SHAPES) take = take || std::strstr(sh.name, f.c_str()) != nullptr;
        if (!take) continue;
        BenchShape s2 = sh;
        if (BENCH_RATE) s2.m_gu = s2.m_dn = BENCH_RATE;
        bench_shape(s2);
    }

    const RkBenchShape rk_shapes[] = {
        { "NemoChonk-Flash-422B EP4 L16 ragged (K2.0)",          32, 32, 1536, 128, 64, 10, 1, 16.0, 4, 0 },
        { "NemoChonk-Flash-422B EP4 L05..L30 avg ragged (K2.0)", 32, 32, 1536, 128, 64, 10, 1, 16.0, 4, 1 },
    };
    for (const RkBenchShape& sh : rk_shapes) {
        bool take = BENCH_SHAPES.empty();
        for (const std::string& f : BENCH_SHAPES) take = take || std::strstr(sh.name, f.c_str()) != nullptr;
        if (!take) continue;
        RkBenchShape s2 = sh;
        if (BENCH_RATE) s2.m_up = s2.m_dn = BENCH_RATE;
        bench_ragged_shape(s2);
    }
}

static void test_cub_suite() {
    std::printf("[CUB] testing KTQI_CB_CUB routed MoE (K4.5..K8.0, gated & ungated, lossless F16 decode & I8 prefill, chain=0/1)...\n");
    for (int m : { 72, 80, 92, 128 }) {
        for (bool ungated : { false, true }) {
            for (int n_tok : { 1, 8, 48, 128 }) {
                for (int h_rot : { 0, 1 }) {
                    Case c = make_case(m, 256, 512, 8, 2, n_tok, h_rot, 1, 0, 16, 1, true, ungated);
                    c.cb = KTQI_CB_CUB;
                    std::vector<uint16_t> rh, ry;
                    if (ref_pair(c, false, false, &rh, &ry) != RAD_OK) {
                        fail("cub ref_pair failed");
                        continue;
                    }
                    const DevRun d0 = run_dev(c, false, false, nullptr, false);
                    if (d0.rc != RAD_OK) {
                        fail(std::string("cub run_dev failed m=") + std::to_string(m) +
                             " n_tok=" + std::to_string(n_tok) + " rc=" + std::to_string(d0.rc));
                        continue;
                    }
                    const bool h_is_f16 = !case_uses_h_a8(c, "auto");
                    const Err eh = h_is_f16 ? cmp(d0.h, rh, c, c.W, false) : Err{};
                    const Err ey = cmp(d0.y, ry, c, c.D, true);
                    /* Decode (n_tok <= 8) stays lossless F16 (<0.004/0.008); prefill (n_tok >= 48) uses
                     * 1-pass fixed-grid cub->i8 (KTQI_CUB_A8_WS), matching mad I8 prefill tolerance.
                     * When h_a8 is active (h_rot == 1 prefill), h holds packed int8+scales so only y is compared. */
                    const double h_lim = n_tok <= 8 ? 0.004 : 0.04;
                    const double y_lim = n_tok <= 8 ? 0.008 : 0.06;
                    if ((h_is_f16 && (eh.nbad || eh.zbad || eh.rel_rms() > h_lim)) ||
                        ey.nbad || ey.zbad || ey.rel_rms() > y_lim) {
                        fail(std::string("cub parity mismatch vs moe_ref m=") + std::to_string(m) +
                             " n_tok=" + std::to_string(n_tok) +
                             " h_rot=" + std::to_string(h_rot) +
                             " eh=" + std::to_string(eh.rel_rms()) +
                             " ey=" + std::to_string(ey.rel_rms()));
                    }
                    if (n_tok <= 8) {
                        const DevRun d1 = run_dev(c, false, false, nullptr, true);
                        if (d1.rc != RAD_OK || d1.h != d0.h || d1.y != d0.y) {
                            fail("cub chain=1 != chain=0");
                        }
                    }
                }
            }
        }
    }
    /* Explicit KTQI_MOE_MODE=dot must be refused for cub with RAD_E_UNSUPPORTED. */
    {
        set_env_opt("KTQI_MOE_MODE", "dot");
        Case c = make_case(80, 256, 512, 8, 2, 4, 1);
        c.cb = KTQI_CB_CUB;
        const DevRun d = run_dev(c, false, false, nullptr, false);
        set_env_opt("KTQI_MOE_MODE", nullptr);
        if (d.rc != RAD_E_UNSUPPORTED) fail("cub dot mode should return RAD_E_UNSUPPORTED");
    }
    /* K4.0 (m=64) cub must be refused with RAD_E_DTYPE. */
    {
        Case bad = make_case(64, 256, 512, 4, 2, 2, 1);
        bad.cb = KTQI_CB_CUB;
        Arena ar;
        void* dx = ar.up(bad.a.data(), bad.a.size() * 2);
        void* dh = ar.get((size_t)(bad.rt.T * bad.W * 2));
        HostOp hg;
        const RadTensor tx = mat_t(dx, RAD_BF16, bad.rt.n_tok, bad.D);
        const RadTensor th = mat_t(dh, RAD_F16, bad.rt.T, bad.W);
        build_op(bad, KTQI_MOE_GATE_UP, false, false, tx, th, &hg);
        RadArgs a = args_of(hg);
        if (PI.gu->scratch(&a) >= 0) fail("cub K4.0 scratch should return < 0");
        if (PI.gu->launch(&a, nullptr) != RAD_E_DTYPE) fail("cub K4.0 launch should return RAD_E_DTYPE");
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_moe KTQI.so [--bench [--shapes SUBSTR,..] [--tokens N,..] [--rate K] [--cold N] [--shared-suh]] [--mode <f16|auto|dot|i8>]\n");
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
        } else if (!std::strcmp(argv[i], "--shared-suh")) {
            BENCH_SHARED_SUH = true;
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
        if (strict) {
            test_invariants_suite(true, active_mode.c_str(), true);
            test_one_row_sum();
        }
        test_refusals();
        if (active_mode == "i8") {
            test_i8_wide_units();
            test_shared_suh_suite();
            test_down_gather_suite();
        }
    } else {
        std::printf("mode: default multi-mode (f16 strict + auto/dot/i8 rel_rms)\n");
        set_env_opt("KTQI_MOE_MODE", "f16");
        test_values_suite(true, "f16");
        test_edge_cases_suite(true, "f16");
        test_invariants_suite(true, "f16");
        test_invariants_suite(true, "f16", true);
        test_one_row_sum();
        test_refusals();
        set_env_opt("KTQI_MOE_MODE", nullptr);
        test_multimode_suite();
        test_qwen4_suite();
        test_flash422b_suite();
        test_i8_wide_units();
        test_shared_suh_suite();
        test_down_gather_suite();
        test_cub_suite();
    }

    set_env_opt("KTQI_MOE_MODE", orig_mode.empty() ? nullptr : orig_mode.c_str());
    set_env_opt("KTQI_MOE_FORM", orig_form.empty() ? nullptr : orig_form.c_str());
    std::printf(FAILS ? "FAIL (%d)\n" : "PASS\n", FAILS);
    return FAILS ? 1 : 0;
}
