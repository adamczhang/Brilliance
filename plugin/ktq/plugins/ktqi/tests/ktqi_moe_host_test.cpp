// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (the ragged-blob buffers use _aligned_malloc).
// ktqi_moe_host_test.cpp -- the routed-expert ops' host reference (moe_ref.c) against an independent computation and
// its own invariants. No device.
//   A  the reference vs the weight decoded whole by the oracle (ktqi_decode_rows: diag(svh) H What H diag(suh)) applied
//      in double: h = silu(W_gate a) * (W_up a), y = W_down h. Tolerance: the contract rounds x * suh and the rotated
//      input to fp16 (two roundings of ~2^-11 relative each, over K terms) and the double oracle does not, so the bound
//      is max |err| <= max |ref| / 64; the measured maximum is printed.
//   B  bit-exact invariants: the stacked tables == the pointer tables; one class == two classes; the h_rot = 1 pair's y
//      == the h_rot = 0 pair's y, and h_rot = 1's h == down's step 1 of h_rot = 0's h; rows no expert owns (protected,
//      past the live count, dropped in a run) are zero and every other row is written.
//   C  refusals.
/*   D  the M axis: the same token's rows at M = 1 and inside M = 2 -- the reference's per-row */
//      order is fixed, so the routed-expert pair is pass-invariant; bit-identical expected.
//   E  the clip of the gated product (`limit`): one case a rate, each run without the key and with a limit, both
//      against the same double oracle; the limit clips the gate above and the up side on both sides before the
//      activation, as `swiglu_clamped` does.
/*   F  the four MoE families' op shapes: the n_expert / top_k extremes and each */
//      family's limit and activation (Gemma 4 26B-A4B runs gelu_tanh; the others silu), against the same double oracle
//      (the 1/64 bound).
//   G  glu: explicit "silu" is bit-identical to absent `glu`; "gelu_tanh" moves h and y and preserves the h_rot pair.
#include "moe_fixture.h"
#include "ktqi_ragged_abi.h"
#include <cstdlib>

using namespace moefx;

static int FAILS = 0;
static void fail(const char* what) { ++FAILS; std::fprintf(stderr, "FAIL: %s\n", what); }
static double gelu_tanh(double g) {
    return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
}

static std::vector<float> full_weight(const Expert& w, int m, int64_t N, int64_t K, bool stacked) {
    std::vector<float> W((size_t)(N * K));
    KtqiView v{};
    v.rows = N; v.cols = K; v.m = m; v.cb = KTQI_CB_MAD; v.record = w.rec.data(); v.suh = w.suh.data();
    v.suh1 = stacked ? w.suh1.data() : nullptr; v.svh = w.svh.data();
    if (ktqi_decode_rows(&v, 0, N, W.data()) != 0) { std::fprintf(stderr, "oracle decode failed\n"); std::exit(2); }
    return W;
}

static void test_values(int m, int64_t W, int64_t D, int64_t ne, int64_t k, int64_t ntok, double* worst,
                        const char* glu = nullptr) {
    Case c = make_case(m, W, D, ne, k, ntok, 0, 1, 2, 16, 2);
    c.glu = glu;
    const bool gelu = glu && std::strcmp(glu, "gelu_tanh") == 0;
    std::vector<uint16_t> h, y;
    if (ref_pair(c, false, false, &h, &y) != RAD_OK) { fail("A: the reference refused a valid case"); return; }
    double eh = 0, mh = 0, ey = 0, my = 0;
    for (int64_t e = 0; e < ne; ++e) {
        if (c.rt.off[e + 1] == c.rt.off[e]) continue;
        const std::vector<float> G = full_weight(c.gu[e], m, 2 * W, D, true), Dn = full_weight(c.dn[e], m, D, W, false);
        for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
            if (c.rt.sorted[i] < 0) continue;
            const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / k * D)];
            for (int64_t n = 0; n < W; ++n) {
                double g = 0, u = 0;
                for (int64_t kk = 0; kk < D; ++kk) {
                    const double x = bf2f(a[kk]);
                    g += (double)G[(size_t)(n * D + kk)] * x;
                    u += (double)G[(size_t)((W + n) * D + kk)] * x;
                }
                const double sl = gelu ? gelu_tanh(g) : g / (1.0 + std::exp(-g)), got = h2f(h[(size_t)(i * W + n)]);
                eh = std::max(eh, std::fabs(sl * u - got)); mh = std::max(mh, std::fabs(got));
            }
            for (int64_t n = 0; n < D; ++n) {
                double s = 0;
                for (int64_t kk = 0; kk < W; ++kk) s += (double)Dn[(size_t)(n * W + kk)] * h2f(h[(size_t)(i * W + kk)]);
                const double got = bf2f(y[(size_t)(i * D + n)]);
                ey = std::max(ey, std::fabs(s - got)); my = std::max(my, std::fabs(got));
            }
        }
    }
    char s[160];
    if (!(eh <= mh / 64) || !(ey <= my / 64) || mh == 0 || my == 0) {
        std::snprintf(s, sizeof s, "A m %d: h err %.3g of max %.3g, y err %.3g of max %.3g", m, eh, mh, ey, my);
        fail(s);
    }
    worst[0] = std::max(worst[0], eh / mh);
    worst[1] = std::max(worst[1], ey / my);
}

static void test_invariants(int m) {
    const int64_t W = 128, D = 256, ne = 9, k = 3, ntok = 7;   /* odd expert count: the classes hold 5 and 4 */
    Case c = make_case(m, W, D, ne, k, ntok, 0, 2, 3, 40, 2);   /* every second expert empty, protect 3, drops, holes */
    std::vector<uint16_t> h0, y0, h1, y1;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("B: refused"); return; }
    if (ref_pair(c, true, false, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("B: stacked tables != pointer tables");
    if (ref_pair(c, false, true, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("B: one class != two classes");
    c.h_rot = 1;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK) { fail("B: h_rot refused"); return; }
    if (y1 != y0) fail("B: the h_rot = 1 pair's y != the h_rot = 0 pair's");
    if (h1 == h0) fail("B: h_rot did not move gate_up's output (control)");
    /* the zero / untouched rule, and every owned row written */
    const int64_t T = c.rt.T;
    long zbad = 0, wbad = 0, zrows = 0;
    for (int64_t i = 0; i < T; ++i) {
        const bool untouched = i < c.rt.off[0];
        const bool zero = !untouched && (i >= c.rt.off[ne] || c.rt.sorted[i] < 0);
        zrows += untouched || zero;
        for (int64_t n = 0; n < W; ++n) {
            const uint16_t v = h0[(size_t)(i * W + n)];
            if (untouched) zbad += v != 0x7E00;
            else if (zero) zbad += v != 0;
            else wbad += v == 0x7E00;
        }
        for (int64_t n = 0; n < D; ++n) {
            const uint16_t v = y0[(size_t)(i * D + n)];
            if (untouched) zbad += v != 0x7FC0;
            else if (zero) zbad += v != 0;
            else wbad += v == 0x7FC0;
        }
    }
    if (zbad || wbad || zrows < 4) fail("B: the zero / untouched rule");
}

static void test_refusals() {
    Case c = make_case(64, 128, 128, 4, 2, 3, 1);
    std::vector<uint16_t> h((size_t)(c.rt.T * c.W)), y((size_t)(c.rt.T * c.D));
    const RadTensor xa = mat_t((void*)c.a.data(), RAD_BF16, c.rt.n_tok, c.D), th = mat_t(h.data(), RAD_F16, c.rt.T, c.W);
    auto run = [&](HostOp& o, int op) { RadArgs a = args_of(o); return ktqi_moe_ref_launch(&a, op); };
    HostOp o;
    build_op(c, KTQI_MOE_GATE_UP, false, false, xa, th, &o);
    if (run(o, KTQI_MOE_GATE_UP) != RAD_OK) fail("C: the base case");
    { HostOp q = o; q.p.erase(q.p.begin() + 7); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SCHEMA) fail("C: h_rot absent -> SCHEMA"); }
    { HostOp q = o; q.p[7] = RAD_INT("h_rot", 2); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: h_rot 2 -> INVAL"); }
    { HostOp q = o; q.p[6] = RAD_STR("codebook", "mul1"); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: codebook mul1 -> DTYPE"); }
    { HostOp q = o; q.p[5] = RAD_STR("dtype", "2.3"); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: rate 2.3 -> DTYPE"); }
    { HostOp q = o; q.p[5] = RAD_STR("dtype", "ktqk4"); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: dtype ktqk4 -> DTYPE"); }
    { HostOp q = o; q.p[8] = RAD_INT("a_rot", 1); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: a_rot 1 -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_INT("bi", 1)); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_UNSUPPORTED) fail("C: bi 1 -> UNSUPPORTED"); }
    { HostOp q = o; q.p.push_back(RAD_INT("xring", 4)); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_UNSUPPORTED) fail("C: xring 4 -> UNSUPPORTED"); }
    { HostOp q = o; q.p.push_back(RAD_INT("N_odd", 128)); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_UNSUPPORTED) fail("C: N_odd != N -> UNSUPPORTED"); }
    { HostOp q = o; q.p[1] = RAD_INT("N", (int64_t)0x100000100);
      /* 2^32 + 256: N and its half keep the 128s. The parse is asked alone, past every
       * table check, so nothing but the int32 bound can refuse. */
      RadArgs a = args_of(q);
      KtqiMoeGeom g;
      if (ktqi_moe_geom_parse(KTQI_MOE_GATE_UP, a.p, a.n_p, &g) != RAD_E_SHAPE)
          fail("C: N past int32 -> SHAPE"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 10.0));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_OK) fail("C: limit 10 -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 0.0));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_OK) fail("C: limit 0 -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", -1.0));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit -1 -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 65505.0));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit past f16 -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", INFINITY));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit inf -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", std::nan("")));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit nan -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "silu"));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_OK) fail("C: glu silu -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "gelu_tanh"));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_OK) fail("C: glu gelu_tanh -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "gelu"));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: glu gelu -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_INT("glu", 1));
      if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SCHEMA) fail("C: glu int -> SCHEMA"); }
    { HostOp q = o; q.t[KTQI_GU_SUH_ODD].data = nullptr; if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: odd tables partly absent -> INVAL"); }
    { HostOp q = o; q.t[KTQI_GU_DN_SUH].data = nullptr; if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("C: h_rot without dn_suh -> INVAL"); }
    { HostOp q = o; q.t[KTQI_GU_H].shape[1] = c.W + 16; if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: h width -> SHAPE"); }
    { HostOp q = o; q.t[KTQI_GU_H].dtype = RAD_BF16; if (run(q, KTQI_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: h bf16 -> DTYPE"); }
    { HostOp q = o; q.t[KTQI_GU_RECORD].shape[2] += 1; if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: record words -> SHAPE"); }
    { Case d = c; std::swap(d.rt.off[1], d.rt.off[2]); d.rt.off[1] += 1; HostOp q; build_op(d, KTQI_MOE_GATE_UP, false, false, xa, th, &q);
      if (d.rt.off[2] < d.rt.off[1] && run(q, KTQI_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: offsets not monotone -> SHAPE"); }
    { HostOp q = o; q.p[0] = RAD_INT("M", 0); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: M 0 -> SHAPE"); }
    { HostOp q = o; q.p[3] = RAD_INT("n_expert", 0); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: n_expert 0 -> SHAPE"); }
    { HostOp q = o; q.p[4] = RAD_INT("top_k", 0); if (run(q, KTQI_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: top_k 0 -> SHAPE"); }
    build_op(c, KTQI_MOE_DOWN, false, false, th, mat_t(y.data(), RAD_BF16, c.rt.T, c.D), &o);
    if (run(o, KTQI_MOE_DOWN) != RAD_OK) fail("C: the down base case");
    { HostOp q = o; q.t[KTQI_DN_H].dtype = RAD_BF16; if (run(q, KTQI_MOE_DOWN) != RAD_E_DTYPE) fail("C: down h bf16 -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 10.0));
      if (run(q, KTQI_MOE_DOWN) != RAD_E_INVAL) fail("C: limit on down -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "silu"));
      if (run(q, KTQI_MOE_DOWN) != RAD_E_INVAL) fail("C: glu on down -> INVAL"); }
    { HostOp q = o; q.t[KTQI_DN_H].shape[0] = c.rt.T - 1; if (run(q, KTQI_MOE_DOWN) != RAD_E_SHAPE) fail("C: down h rows -> SHAPE"); }
}

/* D  the M axis of the host reference (routed MoE): one row's value must not */
//    depend on how many other rows share the pass. The same experts, the same token-0 input row and
//    the same token-0 picks run a) as the pass's only token (M = 1) and b) inside a two-token pass
//    whose second token picks the same expert once and its slot is placed FIRST in that expert's run
//    (so token 0's sorted[] position moves within the run; a position-sensitive order would show).
//    The reference computes a row from its own operands in a fixed order: every token-0 slot's h and
//    y are bit-identical between the two passes (max |d| = 0). The dense op has no host row to check
//    -- its rows are RAD_DOMAIN_DEVICE (plugins/ktqi/rows.c) -- so the dense half of the task
//    is decided on the card: KTQI_DEC_DOT=0 pins T = 1 to the WMMA form, KTQI_MAD_GEMV=0 to nt_pass.
static void test_m_axis(int m) {
    const int64_t ne = 5, k = 2, W = 128, D = 256;
    RNG = 0xF00D1234u;                          /* the shared experts, once */
    const float gs = 12.f / std::sqrt((float)D), ds = 12.f / std::sqrt((float)W);
    std::vector<Expert> gu, dn;
    for (int64_t e = 0; e < ne; ++e) {
        gu.push_back(make_expert(m, 2 * W, D, true, gs));
        dn.push_back(make_expert(m, D, W, false, ds));
    }
    std::vector<uint16_t> a0((size_t)D), a1((size_t)D);
    for (auto& x : a0) x = f2bf(rndn());
    for (auto& x : a1) x = f2bf(rndn());
    const std::vector<int32_t> pick0 = {1, 3}, pick1 = {0, 1};   /* expert 1 shared */

    auto m_case = [&](int64_t n_tok, bool t1_first) {
        Case c{};
        c.m = m; c.h_rot = 1; c.W = W; c.D = D; c.a_bf16 = true;
        ktqi_rate_str(m, c.rate);
        c.rt.n_tok = n_tok; c.rt.top_k = k; c.rt.n_expert = ne; c.rt.T = n_tok * k;
        std::vector<std::vector<int32_t>> run((size_t)ne);
        for (int s = 0; s < k; ++s) run[(size_t)pick0[(size_t)s]].push_back(0 * (int32_t)k + s);
        if (n_tok == 2)
            for (int s = 0; s < k; ++s) {                 /* token 1's slot first in its run */
                auto& r = run[(size_t)pick1[(size_t)s]];
                r.insert(r.begin(), 1 * (int32_t)k + s);
            }
        c.rt.sorted.clear(); c.rt.off.assign((size_t)ne + 1, 0);
        for (int64_t e = 0; e < ne; ++e) {
            c.rt.off[(size_t)e] = (int32_t)c.rt.sorted.size();
            for (int32_t v : run[(size_t)e]) c.rt.sorted.push_back(v);
        }
        c.rt.off[(size_t)ne] = (int32_t)c.rt.sorted.size();
        c.gu = gu; c.dn = dn;
        c.a.assign((size_t)(n_tok * D), 0);
        std::copy(a0.begin(), a0.end(), c.a.begin());
        if (n_tok == 2) std::copy(a1.begin(), a1.end(), c.a.begin() + D);
        return c;
    };

    Case c1 = m_case(1, false), c2 = m_case(2, true);
    std::vector<uint16_t> h1, y1, h2, y2;
    if (ref_pair(c1, false, false, &h1, &y1) != RAD_OK) { fail("D: the M 1 reference refused a valid case"); return; }
    if (ref_pair(c2, false, false, &h2, &y2) != RAD_OK) { fail("D: the M 2 reference refused a valid case"); return; }
    const int32_t want[] = {0, 1};              /* token 0's slot ids */
    double dh = 0, dy = 0;
    for (int32_t id : want) {
        int64_t p1 = -1, p2 = -1;
        for (int64_t i = 0; i < c1.rt.T && p1 < 0; ++i) if (c1.rt.sorted[(size_t)i] == id) p1 = i;
        for (int64_t i = 0; i < c2.rt.T && p2 < 0; ++i) if (c2.rt.sorted[(size_t)i] == id) p2 = i;
        if (p1 < 0 || p2 < 0) { fail("D: a token-0 slot lost between the passes"); return; }
        if (std::memcmp(&h1[(size_t)(p1 * W)], &h2[(size_t)(p2 * W)], (size_t)W * 2) != 0 ||
            std::memcmp(&y1[(size_t)(p1 * D)], &y2[(size_t)(p2 * D)], (size_t)D * 2) != 0)
            { fail("D: the reference's row changed with the pass's M"); return; }
        for (int64_t n = 0; n < W; ++n)
            dh = std::max(dh, std::fabs((double)h2f(h1[(size_t)(p1 * W + n)]) - h2f(h2[(size_t)(p2 * W + n)])));
        for (int64_t n = 0; n < D; ++n)
            dy = std::max(dy, std::fabs((double)bf2f(y1[(size_t)(p1 * D + n)]) - bf2f(y2[(size_t)(p2 * D + n)])));
    }
    std::printf("D the M axis: rate %s, token 0's slots identical (max |d| h %.3g, y %.3g)\n", c1.rate, dh, dy);
}

// E  the clip of the gated product (`limit`, the shared stock schema). The gate is clipped above and the up side on both
//    sides BEFORE the activation, as `swiglu_clamped` does (radiance docs/OPS.md, libref/ref_glm.cpp). One case
//    a rate runs twice: without the key, and with a limit; the key at 0 must give the first run's bits. The limit is
//    half the largest |gate| the oracle measured in that case, so the clip bites in every case: measured here
//    max |gate| is 56.4 at rate 4 and 47.8 at rate 2.5 (the printed line carries the number), so Hy4's own value of 10
//    would bite here too -- a fixed constant would be a guess a changed fixture can stop satisfying. The clipped run
//    must move h and y and must clip at least one column: a limit that bites nothing tests nothing.
static void test_limit(int m, const char* glu = nullptr) {
    const int64_t W = 128, D = 256, ne = 6, k = 2, ntok = 5;
    RNG = 0xC1A0DE00ull + (uint64_t)m * 31u + 1u;
    Case c = make_case(m, W, D, ne, k, ntok, 0, 1, 2, 16, 2);
    c.glu = glu;
    const bool gelu = glu && std::strcmp(glu, "gelu_tanh") == 0;
    const int64_t T = c.rt.T;

    // the oracle: the gate and the up pre-activation of every owned column, in double
    std::vector<double> gv((size_t)(T * W)), uv((size_t)(T * W));
    std::vector<char> own((size_t)(T * W), 0);
    double gmax = 0;
    for (int64_t e = 0; e < ne; ++e) {
        if (c.rt.off[e + 1] == c.rt.off[e]) continue;
        const std::vector<float> G = full_weight(c.gu[e], m, 2 * W, D, true);
        for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
            if (c.rt.sorted[i] < 0) continue;
            const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / k * D)];
            for (int64_t n = 0; n < W; ++n) {
                double g = 0, u = 0;
                for (int64_t kk = 0; kk < D; ++kk) {
                    const double x = bf2f(a[kk]);
                    g += (double)G[(size_t)(n * D + kk)] * x;
                    u += (double)G[(size_t)((W + n) * D + kk)] * x;
                }
                gv[(size_t)(i * W + n)] = g; uv[(size_t)(i * W + n)] = u; own[(size_t)(i * W + n)] = 1;
                gmax = std::max(gmax, std::fabs(g));
            }
        }
    }
    const double lim = gmax / 2.0;

    std::vector<uint16_t> h0, y0, h1, y1, h2, y2;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("E: the reference refused the case without a limit"); return; }
    c.has_limit = 1; c.limit = lim;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK) { fail("E: the reference refused the case with a limit"); return; }
    c.limit = 0.0;
    if (ref_pair(c, false, false, &h2, &y2) != RAD_OK || h2 != h0 || y2 != y0) fail("E: a limit of 0 is not the absent key");

    double eh0 = 0, mh0 = 0, eh1 = 0, mh1 = 0;
    long nclip = 0;
    for (int64_t i = 0; i < T; ++i)
        for (int64_t n = 0; n < W; ++n) {
            if (!own[(size_t)(i * W + n)]) continue;
            const double g = gv[(size_t)(i * W + n)], u = uv[(size_t)(i * W + n)];
            const double gc = std::min(g, lim), uc = std::min(std::max(u, -lim), lim);
            nclip += (gc != g) + (uc != u);
            const double a0 = gelu ? gelu_tanh(g) : g / (1.0 + std::exp(-g));
            const double a1 = gelu ? gelu_tanh(gc) : gc / (1.0 + std::exp(-gc));
            const double r0 = h2f(h0[(size_t)(i * W + n)]), r1 = h2f(h1[(size_t)(i * W + n)]);
            eh0 = std::max(eh0, std::fabs(a0 * u - r0)); mh0 = std::max(mh0, std::fabs(r0));
            eh1 = std::max(eh1, std::fabs(a1 * uc - r1)); mh1 = std::max(mh1, std::fabs(r1));
        }
    char s[220];
    if (!(eh0 <= mh0 / 64) || !(eh1 <= mh1 / 64) || mh0 == 0 || mh1 == 0) {
        std::snprintf(s, sizeof s, "E m %d: h err %.3g of %.3g open, %.3g of %.3g clipped (bound 1/64)", m,
                      eh0, mh0, eh1, mh1);
        fail(s);
    }
    if (h1 == h0) fail("E: the limit did not move h (control)");
    if (y1 == y0) fail("E: the limit did not move y (control)");
    if (nclip < 1) {
        std::snprintf(s, sizeof s, "E m %d: the limit %.4g clipped no column (max |gate| %.4g)", m, lim, gmax);
        fail(s);
    }
    std::printf("E m %d (%s): max |gate| %.4g, limit %.4g clips %ld columns, clipped h err %.3g of %.3g\n",
                m, glu ? glu : "silu", gmax, lim, nclip, eh1, mh1);
}

/* F  the four MoE families' op shapes: the n_expert / top_k extremes */
//    (256 / 8 Ornith, 128 / 8 Gemma 4 26B, 512 / 16 Hy4-flash, 512 / 8 Ling) and each family's limit and glu.
//    W is an expert width the rows admit; D stays 256: the op's K is any multiple of 128, and the family's
//    hidden (3072 Hy4, 2816 Gemma) is the block's K, not a different op shape. Ling runs once with its limit
//    and once without (the per-layer list reaches the op as one scalar a launch).
struct Family {
    const char* name;
    int64_t ne, k, W;
    double limit;      // 0: the key absent
    const char* glu;   // null: the key absent
};

static void test_families() {
    const Family fams[] = {
        { "qwen35moe (Ornith 1.5 35B-A3B)", 256, 8, 256, 0.0,  nullptr },
        { "gemma4 26B-A4B",                  128, 8, 768, 0.0,  "gelu_tanh" },
        { "hy4-flash",                       512, 16, 128, 10.0, nullptr },
        { "ling 3.0 flash, limit 10",        512, 8, 128, 10.0, nullptr },
        { "ling 3.0 flash, no limit",        512, 8, 128, 0.0,  nullptr },
    };
    for (const Family& f : fams) {
        RNG = 0xFA4E0000ull + (uint64_t)f.ne * 131u + (uint64_t)f.k * 7u + (uint64_t)f.W + (f.limit > 0);
        const int64_t D = 256, ntok = 2;
        const int m = 64;
        Case c = make_case(m, f.W, D, f.ne, f.k, ntok, 0, 1, 2, 32, 2);
        if (f.limit > 0) { c.has_limit = 1; c.limit = f.limit; }
        c.glu = f.glu;
        const bool gelu = f.glu && std::strcmp(f.glu, "gelu_tanh") == 0;
        const int64_t T = c.rt.T;
        std::vector<uint16_t> h, y;
        if (ref_pair(c, false, false, &h, &y) != RAD_OK) { fail("F: the reference refused a family shape"); continue; }
        double eh = 0, mh = 0, ey = 0, my = 0;
        long zbad = 0;
        for (int64_t e = 0; e < f.ne; ++e) {
            if (c.rt.off[e + 1] == c.rt.off[e]) continue;
            const std::vector<float> G = full_weight(c.gu[e], m, 2 * f.W, D, true), Dn = full_weight(c.dn[e], m, D, f.W, false);
            for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
                if (c.rt.sorted[i] < 0) continue;
                const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / f.k * D)];
                for (int64_t n = 0; n < f.W; ++n) {
                    double g = 0, u = 0;
                    for (int64_t kk = 0; kk < D; ++kk) {
                        const double x = bf2f(a[kk]);
                        g += (double)G[(size_t)(n * D + kk)] * x;
                        u += (double)G[(size_t)((f.W + n) * D + kk)] * x;
                    }
                    const double gc = f.limit > 0 ? std::min(g, f.limit) : g;
                    const double uc = f.limit > 0 ? std::min(std::max(u, -f.limit), f.limit) : u;
                    const double want = (gelu ? gelu_tanh(gc) : gc / (1.0 + std::exp(-gc))) * uc;
                    const double got = h2f(h[(size_t)(i * f.W + n)]);
                    eh = std::max(eh, std::fabs(want - got)); mh = std::max(mh, std::fabs(got));
                }
                for (int64_t n = 0; n < D; ++n) {
                    double s = 0;
                    for (int64_t kk = 0; kk < f.W; ++kk) s += (double)Dn[(size_t)(n * f.W + kk)] * h2f(h[(size_t)(i * f.W + kk)]);
                    const double got = bf2f(y[(size_t)(i * D + n)]);
                    ey = std::max(ey, std::fabs(s - got)); my = std::max(my, std::fabs(got));
                }
            }
        }
        for (int64_t i = 0; i < T; ++i) {
            const bool untouched = i < c.rt.off[0];
            const bool zero = !untouched && (i >= c.rt.off[f.ne] || c.rt.sorted[i] < 0);
            for (int64_t n = 0; n < f.W; ++n) {
                zbad += untouched && h[(size_t)(i * f.W + n)] != 0x7E00;
                zbad += zero && h[(size_t)(i * f.W + n)] != 0;
            }
            for (int64_t n = 0; n < D; ++n) {
                zbad += untouched && y[(size_t)(i * D + n)] != 0x7FC0;
                zbad += zero && y[(size_t)(i * D + n)] != 0;
            }
        }
        char s[160];
        char lmbuf[16];
        if (f.limit > 0) std::snprintf(lmbuf, sizeof lmbuf, "%.4g", f.limit); else std::snprintf(lmbuf, sizeof lmbuf, "absent");
        if (zbad) { std::snprintf(s, sizeof s, "F %s: a row no expert owns is not zero", f.name); fail(s); }
        if (!(eh <= mh / 64) || !(ey <= my / 64) || mh == 0 || my == 0) {
            std::snprintf(s, sizeof s, "F %s: h err %.3g of %.3g, y err %.3g of %.3g", f.name, eh, mh, ey, my);
            fail(s);
        }
        std::printf("F %s: n_expert %lld top_k %lld W %lld limit %s glu %s -- h err %.3g of %.3g, y err %.3g of %.3g\n",
                    f.name, (long long)f.ne, (long long)f.k, (long long)f.W, lmbuf, f.glu ? f.glu : "silu",
                    eh, mh, ey, my);
    }
}

static void test_glu() {
    RNG = 0x6107A11Bull;
    Case c = make_case(64, 128, 256, 6, 2, 5, 0, 1, 2, 16, 2);
    std::vector<uint16_t> h_abs, y_abs, h_silu, y_silu, h_gelu, y_gelu, h_hr, y_hr;
    if (ref_pair(c, false, false, &h_abs, &y_abs) != RAD_OK) { fail("G: absent glu failed"); return; }
    c.glu = "silu";
    if (ref_pair(c, false, false, &h_silu, &y_silu) != RAD_OK) { fail("G: silu failed"); return; }
    if (h_silu != h_abs || y_silu != y_abs) fail("G: explicit glu silu != absent glu");
    c.glu = "gelu_tanh";
    if (ref_pair(c, false, false, &h_gelu, &y_gelu) != RAD_OK) { fail("G: gelu_tanh failed"); return; }
    if (h_gelu == h_abs || y_gelu == y_abs) fail("G: gelu_tanh == silu (control)");
    c.h_rot = 1;
    if (ref_pair(c, false, false, &h_hr, &y_hr) != RAD_OK) { fail("G: gelu_tanh h_rot 1 failed"); return; }
    if (y_hr != y_gelu || h_hr == h_gelu) fail("G: gelu_tanh h_rot pair mismatch");
    std::printf("G glu: silu == absent bit-for-bit, gelu_tanh != silu, gelu_tanh h_rot pair == h_rot 0\n");
}

static void test_values_up(int m, int64_t W, int64_t D, int64_t ne, int64_t k, int64_t ntok, double* worst,
                           bool a_bf16 = true) {
    Case c = make_case(m, W, D, ne, k, ntok, 0, 1, 2, 16, 2, a_bf16, true);
    std::vector<uint16_t> h, y;
    if (ref_pair(c, false, false, &h, &y) != RAD_OK) { fail("H: up reference refused a valid case"); return; }
    double eh = 0, mh = 0, ey = 0, my = 0;
    for (int64_t e = 0; e < ne; ++e) {
        if (c.rt.off[e + 1] == c.rt.off[e]) continue;
        const std::vector<float> U = full_weight(c.gu[e], m, W, D, false), Dn = full_weight(c.dn[e], m, D, W, false);
        for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
            if (c.rt.sorted[i] < 0) continue;
            const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / k * D)];
            for (int64_t n = 0; n < W; ++n) {
                double u = 0;
                for (int64_t kk = 0; kk < D; ++kk) {
                    const double x = a_bf16 ? bf2f(a[kk]) : h2f(a[kk]);
                    u += (double)U[(size_t)(n * D + kk)] * x;
                }
                const double r = u > 0.0 ? u : 0.0, want = r * r, got = h2f(h[(size_t)(i * W + n)]);
                eh = std::max(eh, std::fabs(want - got)); mh = std::max(mh, std::fabs(got));
            }
            for (int64_t n = 0; n < D; ++n) {
                double s = 0;
                for (int64_t kk = 0; kk < W; ++kk) s += (double)Dn[(size_t)(n * W + kk)] * h2f(h[(size_t)(i * W + kk)]);
                const double got = bf2f(y[(size_t)(i * D + n)]);
                ey = std::max(ey, std::fabs(s - got)); my = std::max(my, std::fabs(got));
            }
        }
    }
    char s[160];
    if (!(eh <= mh / 64) || !(ey <= my / 64) || mh == 0 || my == 0) {
        std::snprintf(s, sizeof s, "H up m %d: h err %.3g of max %.3g, y err %.3g of max %.3g", m, eh, mh, ey, my);
        fail(s);
    }
    worst[0] = std::max(worst[0], eh / mh);
    worst[1] = std::max(worst[1], ey / my);
}

static void test_invariants_up(int m) {
    const int64_t W = 384, D = 256, ne = 9, k = 3, ntok = 5;   /* W not % 256, odd expert count */
    Case c = make_case(m, W, D, ne, k, ntok, 0, 2, 3, 40, 2, true, true);
    std::vector<uint16_t> h0, y0, h1, y1;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("H inv: refused"); return; }
    if (ref_pair(c, true, false, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("H inv: stacked != pointer");
    if (ref_pair(c, false, true, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("H inv: one class != two");
    c.h_rot = 1;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK) { fail("H inv: h_rot refused"); return; }
    if (y1 != y0) fail("H inv: h_rot = 1 pair y != h_rot = 0 pair y");
    if (h1 == h0) fail("H inv: h_rot did not move up output");
    const int64_t T = c.rt.T;
    long zbad = 0, wbad = 0;
    for (int64_t i = 0; i < T; ++i) {
        const bool untouched = i < c.rt.off[0];
        const bool zero = !untouched && (i >= c.rt.off[ne] || c.rt.sorted[i] < 0);
        for (int64_t n = 0; n < W; ++n) {
            const uint16_t v = h0[(size_t)(i * W + n)];
            if (untouched) zbad += v != 0x7E00;
            else if (zero) zbad += v != 0;
            else wbad += v == 0x7E00;
        }
        for (int64_t n = 0; n < D; ++n) {
            const uint16_t v = y0[(size_t)(i * D + n)];
            if (untouched) zbad += v != 0x7FC0;
            else if (zero) zbad += v != 0;
            else wbad += v == 0x7FC0;
        }
    }
    if (zbad || wbad) fail("H inv: zero rule violated");
}

static void test_refusals_up() {
    Case c = make_case(64, 384, 256, 4, 2, 3, 1, 1, 0, 0, 0, true, true);
    std::vector<uint16_t> h((size_t)(c.rt.T * c.W)), y((size_t)(c.rt.T * c.D));
    const RadTensor xa = mat_t((void*)c.a.data(), RAD_BF16, c.rt.n_tok, c.D), th = mat_t(h.data(), RAD_F16, c.rt.T, c.W);
    auto run = [&](HostOp& o, int op) { RadArgs a = args_of(o); return ktqi_moe_ref_launch(&a, op); };
    HostOp o;
    build_op(c, KTQI_MOE_UP, false, false, xa, th, &o);
    if (run(o, KTQI_MOE_UP) != RAD_OK) fail("I: the up base case (W = 384)");
    { HostOp q = o; q.p.pop_back(); if (run(q, KTQI_MOE_UP) != RAD_E_SCHEMA) fail("I: act absent -> SCHEMA"); }
    { HostOp q = o; q.p.back() = RAD_INT("act", 1); if (run(q, KTQI_MOE_UP) != RAD_E_SCHEMA) fail("I: act int -> SCHEMA"); }
    { HostOp q = o; q.p.back() = RAD_STR("act", "silu"); if (run(q, KTQI_MOE_UP) != RAD_E_DTYPE) fail("I: act silu -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 16.0)); if (run(q, KTQI_MOE_UP) != RAD_OK) fail("I: limit 16.0 on up -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", -1.0)); if (run(q, KTQI_MOE_UP) != RAD_E_INVAL) fail("I: negative limit on up -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "silu")); if (run(q, KTQI_MOE_UP) != RAD_E_INVAL) fail("I: glu on up -> INVAL"); }
    { HostOp q = o; q.t[KTQI_UP_DN_SUH].data = nullptr; if (run(q, KTQI_MOE_UP) != RAD_E_INVAL) fail("I: up h_rot without dn_suh -> INVAL"); }
    { HostOp q = o; q.t[KTQI_UP_DN_SUH].shape[1] = c.W / 2; if (run(q, KTQI_MOE_UP) != RAD_E_SHAPE) fail("I: up dn_suh wrong len -> SHAPE"); }
    { HostOp q = o; q.p[1] = RAD_INT("N", 192); if (run(q, KTQI_MOE_UP) != RAD_E_SHAPE) fail("I: up N 192 -> SHAPE"); }
    {
        Case g = make_case(64, 128, 128, 4, 2, 3, 0);
        std::vector<uint16_t> gh((size_t)(g.rt.T * g.W)), gy((size_t)(g.rt.T * g.D));
        HostOp q;
        build_op(g, KTQI_MOE_GATE_UP, false, false, mat_t((void*)g.a.data(), RAD_BF16, g.rt.n_tok, g.D),
                 mat_t(gh.data(), RAD_F16, g.rt.T, g.W), &q);
        q.p.push_back(RAD_STR("act", "relu2"));
        if (run(q, KTQI_MOE_GATE_UP) != RAD_E_INVAL) fail("I: act on gate_up -> INVAL");
        build_op(g, KTQI_MOE_DOWN, false, false, mat_t(gh.data(), RAD_F16, g.rt.T, g.W),
                 mat_t(gy.data(), RAD_BF16, g.rt.T, g.D), &q);
        q.p.push_back(RAD_STR("act", "relu2"));
        if (run(q, KTQI_MOE_DOWN) != RAD_E_INVAL) fail("I: act on down -> INVAL");
    }
    /* Nemotron-H family shapes (ungated relu2, top_k 9, E in {240, 304, 496}, W in {128, 384}) */
    for (int64_t ne : { 240, 304, 496 }) {
        double nw[2] = { 0, 0 };
        test_values_up(64, ne == 304 ? 384 : 128, 256, ne, 9, 2, nw, true);
    }
}

static void test_cohorts() {
    RNG = 0xC040875Aull;
    const int64_t W = 128, D = 256, ne0 = 4, ne1 = 4, ne = ne0 + ne1, k = 3, ntok = 6;
    const int m0 = 64, m1 = 40;
    const Routing rt = make_routing(ntok, k, ne, 1, 0, 24, 3);
    Case c0{}, c1{};
    c0.m = m0; c0.W = W; c0.D = D; c0.a_bf16 = true; ktqi_rate_str(m0, c0.rate);
    c1.m = m1; c1.W = W; c1.D = D; c1.a_bf16 = true; ktqi_rate_str(m1, c1.rate);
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
    auto run_two = [&](int h_rot, std::vector<uint16_t>* h, std::vector<uint16_t>* y) -> int {
        const int64_t T = rt.T;
        h->assign((size_t)(T * W), 0x7E00);
        y->assign((size_t)(T * D), 0x7FC0);
        c0.h_rot = h_rot; c1.h_rot = h_rot;
        const RadTensor tx = mat_t((void*)c0.a.data(), RAD_BF16, ntok, D);
        const RadTensor th = mat_t(h->data(), RAD_F16, T, W);
        const RadTensor ty = mat_t(y->data(), RAD_BF16, T, D);
        HostOp gu0, gu1, dn0, dn1;
        build_op(c0, KTQI_MOE_GATE_UP, false, false, tx, th, &gu0);
        build_op(c1, KTQI_MOE_GATE_UP, false, false, tx, th, &gu1);
        build_op(c0, KTQI_MOE_DOWN, false, false, th, ty, &dn0);
        build_op(c1, KTQI_MOE_DOWN, false, false, th, ty, &dn1);
        for (std::pair<HostOp*, int> step : { std::make_pair(&gu0, KTQI_MOE_GATE_UP),
                                              std::make_pair(&gu1, KTQI_MOE_GATE_UP),
                                              std::make_pair(&dn0, KTQI_MOE_DOWN),
                                              std::make_pair(&dn1, KTQI_MOE_DOWN) }) {
            RadArgs a = args_of(*step.first);
            const int rc = ktqi_moe_ref_launch(&a, step.second);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    };
    std::vector<uint16_t> h0, y0, h1, y1;
    if (run_two(0, &h0, &y0) != RAD_OK) { fail("J: two-cohort h_rot=0 failed"); return; }
    if (run_two(1, &h1, &y1) != RAD_OK) { fail("J: two-cohort h_rot=1 failed"); return; }
    if (y1 != y0 || h1 == h0) fail("J: two-cohort h_rot=1 pair y != h_rot=0 pair y");
    double eh = 0, mh = 0, ey = 0, my = 0;
    long zbad = 0;
    for (int64_t e = 0; e < ne; ++e) {
        if (rt.off[(size_t)(e + 1)] == rt.off[(size_t)e]) continue;
        const bool second = e >= ne0;
        const int em = second ? m1 : m0;
        const Expert& eg = second ? c1.gu[(size_t)(e - ne0)] : c0.gu[(size_t)e];
        const Expert& ed = second ? c1.dn[(size_t)(e - ne0)] : c0.dn[(size_t)e];
        const std::vector<float> G = full_weight(eg, em, 2 * W, D, true);
        const std::vector<float> Dn = full_weight(ed, em, D, W, false);
        for (int64_t i = rt.off[(size_t)e]; i < rt.off[(size_t)(e + 1)]; ++i) {
            if (rt.sorted[(size_t)i] < 0) continue;
            const uint16_t* a = &c0.a[(size_t)(rt.sorted[(size_t)i] / k * D)];
            for (int64_t n = 0; n < W; ++n) {
                double g = 0, u = 0;
                for (int64_t kk = 0; kk < D; ++kk) {
                    const double x = bf2f(a[kk]);
                    g += (double)G[(size_t)(n * D + kk)] * x;
                    u += (double)G[(size_t)((W + n) * D + kk)] * x;
                }
                const double want = (g / (1.0 + std::exp(-g))) * u;
                const double got = h2f(h0[(size_t)(i * W + n)]);
                eh = std::max(eh, std::fabs(want - got)); mh = std::max(mh, std::fabs(got));
            }
            for (int64_t n = 0; n < D; ++n) {
                double s = 0;
                for (int64_t kk = 0; kk < W; ++kk)
                    s += (double)Dn[(size_t)(n * W + kk)] * h2f(h0[(size_t)(i * W + kk)]);
                const double got = bf2f(y0[(size_t)(i * D + n)]);
                ey = std::max(ey, std::fabs(s - got)); my = std::max(my, std::fabs(got));
            }
        }
    }
    for (int64_t i = 0; i < rt.T; ++i) {
        const bool zero = i >= rt.off[(size_t)ne] || rt.sorted[(size_t)i] < 0;
        for (int64_t n = 0; n < W; ++n) zbad += zero && h0[(size_t)(i * W + n)] != 0;
        for (int64_t n = 0; n < D; ++n) zbad += zero && y0[(size_t)(i * D + n)] != 0;
    }
    if (zbad || !(eh <= mh / 64) || !(ey <= my / 64) || mh == 0 || my == 0 || c1.rt.off[0] <= 0)
        fail("J: two-cohort sequential reference mismatch or overwrote earlier cohort rows");
    std::printf("J cohorts: 2-rate sequential (m=64 + m=40, off[4]=%d): h err %.3g of %.3g, y err %.3g of %.3g\n",
                c1.rt.off[0], eh, mh, ey, my);
}

static void rk_rows_to_tiles_test(const uint32_t* rows_rec, int64_t rows, int64_t cols, int m, uint32_t* out) {
    const int64_t nt = rows / 16, kt = cols / 16, tw = m / 2;
    for (int64_t t = 0; t < nt; ++t)
        for (int64_t k = 0; k < kt; ++k)
            std::memcpy(out + (k * nt + t) * tw, rows_rec + (t * kt + k) * tw, (size_t)tw * 4);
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

struct RkBlobBuf {
    uint8_t* ptr = nullptr;
    int64_t  shape[3] = { 0, 0, 0 };
    uint64_t bytes = 0;
    ~RkBlobBuf() { rk_aligned_free(ptr); }
    RkBlobBuf() = default;
    RkBlobBuf(const RkBlobBuf&) = delete;
    RkBlobBuf& operator=(const RkBlobBuf&) = delete;
    RkBlobBuf(RkBlobBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        std::memcpy(shape, o.shape, sizeof shape);
        o.ptr = nullptr;
    }
};

static RkBlobBuf pack_rk_chunk_test(int is_up, int64_t fixed_dim, int m,
                                    const std::vector<int32_t>& W_list,
                                    const std::vector<const Expert*>& exps) {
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
    /* RAD_U32 elements (4 bytes each): pass m * 4 so slice is exact U32 word extent. */
    const uint64_t total_b = ktqi_rk_padded_bytes(rec_off + rec_cur, m * 4, (int)max_W, &slice);

    RkBlobBuf out;
    out.bytes = total_b;
    out.shape[0] = m;
    out.shape[1] = (int64_t)(max_W / 128u);
    out.shape[2] = (int64_t)slice;
    void* mem = nullptr;
    if (!(mem = rk_aligned_alloc(KTQI_RK_ALIGN, (size_t)total_b))) std::abort();
    std::memset(mem, 0, (size_t)total_b);
    out.ptr = (uint8_t*)mem;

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
    std::memcpy(out.ptr, &hdr, sizeof hdr);
    std::memcpy(out.ptr + meta_off, meta.data(), (size_t)n_exp * sizeof(KtqiRkExp));
    for (uint32_t e = 0; e < n_exp; ++e) {
        const Expert* ex = exps[e];
        const int64_t W_e = W_list[e];
        if (is_up) {
            std::memcpy(out.ptr + suh_off + (size_t)e * (size_t)fixed_dim * 2u, ex->suh.data(), (size_t)fixed_dim * 2u);
            std::memcpy(out.ptr + svh_off + (size_t)meta[e].w_elem_off * 2u, ex->svh.data(), (size_t)W_e * 2u);
            rk_rows_to_tiles_test(ex->rec.data(), W_e, fixed_dim, m,
                                  (uint32_t*)(out.ptr + rec_off + meta[e].rec_byte_off));
        } else {
            std::memcpy(out.ptr + suh_off + (size_t)meta[e].w_elem_off * 2u, ex->suh.data(), (size_t)W_e * 2u);
            std::memcpy(out.ptr + svh_off + (size_t)e * (size_t)fixed_dim * 2u, ex->svh.data(), (size_t)fixed_dim * 2u);
            rk_rows_to_tiles_test(ex->rec.data(), fixed_dim, W_e, m,
                                  (uint32_t*)(out.ptr + rec_off + meta[e].rec_byte_off));
        }
    }
    return out;
}

static void test_ragged() {
    /* K: Ragged-KTQ-v1 (moe_ktq_up_ragged -> moe_ktq_down_ragged) bit-exact parity with standard
     * moe_ktq_up -> moe_ktq_down on mixed-width dead-neuron experts, mixed rates (m_up=32 K2.000,
     * m_dn=40 K2.500), 2 chunks (chunk_exp=3), clamped relu2 (limit=16.0), h_rot=0 and h_rot=1,
     * pitched h buffer (512 > max_W=384), dropped slots, and empty experts. */
    const int64_t D = 256, ne = 6, chunk_exp = 3, k = 2, ntok = 5;
    const int m_up = 32, m_dn = 40;
    const double lim = 16.0;
    const std::vector<int32_t> W_exp = { 128, 256, 384, 128, 384, 256 };
    const int64_t max_W = 384;
    const int64_t h_pitch = 512;  /* wider than max_W to verify shared-scratch pitch reuse */

    RNG = 0x9A66ED01ull;
    Case base = make_case(m_up, max_W, D, ne, k, ntok, 0, 1, 1, 20, 2, true, true);
    const int64_t T = base.rt.T;
    std::vector<Expert> ups(ne), dns(ne);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t W_e = W_exp[(size_t)e];
        Case cu = make_case(m_up, W_e, D, 1, 1, 1, 0, 1, 0, 0, 0, true, true);
        Case cd = make_case(m_dn, W_e, D, 1, 1, 1, 0, 1, 0, 0, 0, true, true);
        ups[(size_t)e] = std::move(cu.gu[0]);
        dns[(size_t)e] = std::move(cd.dn[0]);
    }

    std::vector<RkBlobBuf> up_chunks, dn_chunks;
    for (int ci = 0; ci < 2; ++ci) {
        std::vector<int32_t> wc;
        std::vector<const Expert*> eu, ed;
        for (int el = 0; el < chunk_exp; ++el) {
            const int e = ci * (int)chunk_exp + el;
            wc.push_back(W_exp[(size_t)e]);
            eu.push_back(&ups[(size_t)e]);
            ed.push_back(&dns[(size_t)e]);
        }
        up_chunks.push_back(pack_rk_chunk_test(1, D, m_up, wc, eu));
        dn_chunks.push_back(pack_rk_chunk_test(0, D, m_dn, wc, ed));
    }

    auto mk_blob_t = [](const RkBlobBuf& b) {
        RadTensor t{};
        t.data = b.ptr;
        t.dtype = RAD_U32;
        t.rank = 3;
        t.shape[0] = b.shape[0]; t.shape[1] = b.shape[1]; t.shape[2] = b.shape[2];
        t.stride[2] = 1; t.stride[1] = b.shape[2]; t.stride[0] = b.shape[1] * b.shape[2];
        return t;
    };
    auto T1 = [](void* p, uint32_t dt, int64_t n) {
        RadTensor t{};
        t.data = p; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
        return t;
    };
    auto T2 = [](void* p, uint32_t dt, int64_t r, int64_t c) {
        RadTensor t{};
        t.data = p; t.dtype = dt; t.rank = 2;
        t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1;
        return t;
    };
    auto Tptr = [](const void* const* pp, uint32_t dt, int64_t n, int64_t d1, int64_t d2 = 0) {
        RadTensor t{};
        t.data = (void*)pp; t.dtype = dt; t.stride[0] = 0; t.shape[0] = n;
        if (d2 > 0) {
            t.rank = 3; t.shape[1] = d1; t.shape[2] = d2; t.stride[1] = d2; t.stride[2] = 1;
        } else {
            t.rank = 2; t.shape[1] = d1; t.stride[1] = 1;
        }
        return t;
    };

    char dt_up[16], dt_dn[16];
    ktqi_rate_str(m_up, dt_up);
    ktqi_rate_str(m_dn, dt_dn);

    /* Ground truth: run standard ktqi_moe_ref_up + ktqi_moe_ref_down per individual expert at its W_e. */
    std::vector<uint16_t> y_std((size_t)(T * D), 0);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t r0 = base.rt.off[(size_t)e], r1 = base.rt.off[(size_t)(e + 1)];
        if (r1 == r0) continue;
        const int64_t W_e = W_exp[(size_t)e];
        std::vector<int32_t> off1 = { (int32_t)r0, (int32_t)r1 };
        std::vector<uint16_t> h1((size_t)(T * W_e), 0), y1((size_t)(T * D), 0);
        const void* u_rec[1] = { ups[(size_t)e].rec.data() };
        const void* u_suh[1] = { ups[(size_t)e].suh.data() };
        const void* u_svh[1] = { ups[(size_t)e].svh.data() };
        const void* d_rec[1] = { dns[(size_t)e].rec.data() };
        const void* d_suh[1] = { dns[(size_t)e].suh.data() };
        const void* d_svh[1] = { dns[(size_t)e].svh.data() };
        RadTensor ta = T2(base.a.data(), RAD_BF16, ntok, D);
        RadTensor ts = T1(base.rt.sorted.data(), RAD_I32, T);
        RadTensor to = T1(off1.data(), RAD_I32, 2);
        RadTensor th = T2(h1.data(), RAD_F16, T, W_e);
        RadTensor ty = T2(y1.data(), RAD_BF16, T, D);
        RadTensor tu_r = Tptr(u_rec, RAD_U32, 1, W_e / 16, ktqi_row_words(D, m_up));
        RadTensor tu_s = Tptr(u_suh, RAD_F16, 1, D);
        RadTensor tu_v = Tptr(u_svh, RAD_F16, 1, W_e);
        RadTensor td_r = Tptr(d_rec, RAD_U32, 1, D / 16, ktqi_row_words(W_e, m_dn));
        RadTensor td_s = Tptr(d_suh, RAD_F16, 1, W_e);
        RadTensor td_v = Tptr(d_svh, RAD_F16, 1, D);
        RadParam pu[] = {
            RAD_INT("M", ntok), RAD_INT("N", W_e), RAD_INT("K", D), RAD_INT("n_expert", 1),
            RAD_INT("top_k", k), RAD_STR("dtype", dt_up), RAD_STR("codebook", "mad"),
            RAD_INT("h_rot", 1), RAD_STR("act", "relu2"), RAD_F64("limit", lim)
        };
        RadTensor ops_u[KTQI_UP_N_OPD] = {};
        ops_u[KTQI_UP_A] = ta; ops_u[KTQI_UP_RECORD] = tu_r; ops_u[KTQI_UP_SUH] = tu_s;
        ops_u[KTQI_UP_SVH] = tu_v; ops_u[KTQI_UP_DN_SUH] = td_s; ops_u[KTQI_UP_SORTED] = ts;
        ops_u[KTQI_UP_OFFSET] = to; ops_u[KTQI_UP_H] = th;
        RadArgs au{}; au.p = pu; au.n_p = 10; au.t = ops_u; au.n_t = KTQI_UP_N_OPD;
        if (ktqi_moe_ref_up(&au, nullptr) != RAD_OK) { fail("K: std up failed"); return; }

        RadParam pd[] = {
            RAD_INT("M", ntok), RAD_INT("N", D), RAD_INT("K", W_e), RAD_INT("n_expert", 1),
            RAD_INT("top_k", k), RAD_STR("dtype", dt_dn), RAD_STR("codebook", "mad"),
            RAD_INT("h_rot", 1)
        };
        RadTensor ops_d[KTQI_DN_N_OPD] = {};
        ops_d[KTQI_DN_H] = th; ops_d[KTQI_DN_RECORD] = td_r; ops_d[KTQI_DN_SUH] = td_s;
        ops_d[KTQI_DN_SVH] = td_v; ops_d[KTQI_DN_SORTED] = ts; ops_d[KTQI_DN_OFFSET] = to;
        ops_d[KTQI_DN_Y] = ty;
        RadArgs ad{}; ad.p = pd; ad.n_p = 8; ad.t = ops_d; ad.n_t = KTQI_DN_N_OPD;
        if (ktqi_moe_ref_down(&ad, nullptr) != RAD_OK) { fail("K: std down failed"); return; }
        for (int64_t i = r0; i < r1; ++i)
            std::memcpy(&y_std[(size_t)(i * D)], &y1[(size_t)(i * D)], (size_t)D * 2);
    }

    for (int h_rot : { 0, 1 }) {
        std::vector<uint16_t> h_rk((size_t)(T * h_pitch), 0x7E00);
        std::vector<uint16_t> y_rk((size_t)(T * D), 0x7FC0);
        RadTensor ta = T2(base.a.data(), RAD_BF16, ntok, D);
        RadTensor ts = T1(base.rt.sorted.data(), RAD_I32, T);
        RadTensor to = T1(base.rt.off.data(), RAD_I32, ne + 1);
        RadTensor th = T2(h_rk.data(), RAD_F16, T, h_pitch);
        RadTensor ty = T2(y_rk.data(), RAD_BF16, T, D);
        RadTensor u0 = mk_blob_t(up_chunks[0]), u1 = mk_blob_t(up_chunks[1]);
        RadTensor d0 = mk_blob_t(dn_chunks[0]), d1 = mk_blob_t(dn_chunks[1]);

        RadParam pu[] = {
            RAD_INT("M", ntok), RAD_INT("N", max_W), RAD_INT("K", D), RAD_INT("n_expert", ne),
            RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
            RAD_STR("dtype", dt_up), RAD_STR("codebook", "mad"),
            RAD_INT("h_rot", h_rot), RAD_STR("act", "relu2"), RAD_F64("limit", lim)
        };
        RadTensor ops_u[KTQI_UPRK_N_OPD] = {};
        ops_u[KTQI_UPRK_A] = ta; ops_u[KTQI_UPRK_SORTED] = ts; ops_u[KTQI_UPRK_OFFSET] = to;
        ops_u[KTQI_UPRK_UP(0)] = u0; ops_u[KTQI_UPRK_UP(1)] = u1;
        if (h_rot) { ops_u[KTQI_UPRK_DN(0)] = d0; ops_u[KTQI_UPRK_DN(1)] = d1; }
        ops_u[KTQI_UPRK_H] = th;
        RadArgs au{}; au.p = pu; au.n_p = 11; au.t = ops_u; au.n_t = KTQI_UPRK_N_OPD;
        if (ktqi_moe_ref_up_rk(&au, nullptr) != RAD_OK) { fail("K: ragged up failed"); return; }

        RadParam pd[] = {
            RAD_INT("M", ntok), RAD_INT("N", D), RAD_INT("K", max_W), RAD_INT("n_expert", ne),
            RAD_INT("top_k", k), RAD_INT("chunk_exp", chunk_exp),
            RAD_STR("dtype", dt_dn), RAD_STR("codebook", "mad"), RAD_INT("h_rot", h_rot)
        };
        RadTensor ops_d[KTQI_DNRK_N_OPD] = {};
        ops_d[KTQI_DNRK_H] = th; ops_d[KTQI_DNRK_SORTED] = ts; ops_d[KTQI_DNRK_OFFSET] = to;
        ops_d[KTQI_DNRK_DN0] = d0; ops_d[KTQI_DNRK_DN1] = d1; ops_d[KTQI_DNRK_Y] = ty;
        RadArgs ad{}; ad.p = pd; ad.n_p = 9; ad.t = ops_d; ad.n_t = KTQI_DNRK_N_OPD;
        if (ktqi_moe_ref_dn_rk(&ad, nullptr) != RAD_OK) { fail("K: ragged down failed"); return; }

        long bad = 0;
        for (int64_t i = base.rt.off[0]; i < T; ++i)
            for (int64_t n = 0; n < D; ++n)
                if (y_rk[(size_t)(i * D + n)] != y_std[(size_t)(i * D + n)]) ++bad;
        if (bad) {
            char msg[128];
            std::snprintf(msg, sizeof msg, "K ragged h_rot=%d: %ld mismatched bf16 outputs vs standard ref", h_rot, bad);
            fail(msg);
        }
    }
    std::printf("K ragged: 2 chunks x 3 experts (W_e in {128,256,384}, m_up=32/m_dn=40, limit=16, h_rot=0/1, pitched h=512) == std bit-for-bit\n");
}

static void test_gather_refs() {
    /* L: host reference rows for moe_ktq_down_gather and moe_ktq_down_ragged_gather vs
     * moe_ktq_down / moe_ktq_down_ragged + host gather + shared + HyperConn. */
    const int64_t ne = 4, k = 2, D = 128, W = 128, M = 3;
    const int64_t T = M * k;
    Case c = make_case(48, W, D, ne, k, M, 1, 1, 0, 0, 0);
    std::vector<uint16_t> h((size_t)(T * W)), y_dn((size_t)(T * D));
    HostOp o_gu, o_dn;
    build_op(c, KTQI_MOE_GATE_UP, false, false, mat_t(c.a.data(), RAD_BF16, M, D), mat_t(h.data(), RAD_F16, T, W), &o_gu);
    RadArgs agu = args_of(o_gu);
    if (ktqi_moe_ref_gate_up(&agu, nullptr) != RAD_OK) { fail("L: gate_up ref failed"); return; }
    build_op(c, KTQI_MOE_DOWN, false, false, mat_t(h.data(), RAD_F16, T, W), mat_t(y_dn.data(), RAD_BF16, T, D), &o_dn);
    RadArgs adn = args_of(o_dn);
    if (ktqi_moe_ref_down(&adn, nullptr) != RAD_OK) { fail("L: down ref failed"); return; }

    std::vector<float> ew((size_t)(M * k), 0.35f);
    std::vector<uint16_t> sh((size_t)(M * D)), sg((size_t)M), inj((size_t)(M * 2)), hc_in((size_t)(M * 2 * D));
    for (auto& v : sh) v = f2bf(0.25f * rndn());
    for (auto& v : sg) v = f2bf(rndn());
    for (auto& v : inj) v = f2bf(0.3f * rndn());
    for (auto& v : hc_in) v = f2bf(0.2f * rndn());
    std::vector<uint16_t> hc_dng = hc_in, y_dng((size_t)(M * D), 0);

    std::vector<RadParam> pdng = o_dn.p;
    pdng.push_back(RAD_INT("hc", 2));
    pdng.push_back(RAD_STR("act", "sigmoid"));
    RadTensor tdng[KTQI_DNG_N_OPD] = {};
    tdng[KTQI_DNG_H] = mat_t(h.data(), RAD_F16, T, W);
    tdng[KTQI_DNG_RECORD] = o_dn.t[KTQI_DN_RECORD];
    tdng[KTQI_DNG_SUH] = o_dn.t[KTQI_DN_SUH];
    tdng[KTQI_DNG_SVH] = o_dn.t[KTQI_DN_SVH];
    tdng[KTQI_DNG_SORTED] = o_dn.t[KTQI_DN_SORTED];
    tdng[KTQI_DNG_OFFSET] = o_dn.t[KTQI_DN_OFFSET];
    tdng[KTQI_DNG_RECORD_ODD] = o_dn.t[KTQI_DN_RECORD_ODD];
    tdng[KTQI_DNG_SUH_ODD] = o_dn.t[KTQI_DN_SUH_ODD];
    tdng[KTQI_DNG_SVH_ODD] = o_dn.t[KTQI_DN_SVH_ODD];
    tdng[KTQI_DNG_EW] = mat_t(ew.data(), RAD_F32, M, k);
    tdng[KTQI_DNG_Y] = mat_t(y_dng.data(), RAD_BF16, M, D);
    tdng[KTQI_DNG_SH] = mat_t(sh.data(), RAD_BF16, M, D);
    tdng[KTQI_DNG_SG] = vec_t(sg.data(), RAD_BF16, M);
    tdng[KTQI_DNG_INJ] = mat_t(inj.data(), RAD_BF16, M, 2);
    tdng[KTQI_DNG_HC_H] = mat_t(hc_dng.data(), RAD_BF16, M, 2 * D);
    RadArgs adng{}; adng.p = pdng.data(); adng.n_p = (int)pdng.size(); adng.t = tdng; adng.n_t = KTQI_DNG_N_OPD;
    if (ktqi_moe_ref_dng(&adng, nullptr) != RAD_OK) { fail("L: ref_dng failed"); return; }

    /* Compare y_dng against ref_down + host gather + shared */
    double max_err = 0.0, max_ref = 0.0;
    for (int64_t tok = 0; tok < M; ++tok) {
        const float gate = 1.0f / (1.0f + std::exp(-bf2f(sg[(size_t)tok])));
        for (int64_t col = 0; col < D; ++col) {
            float sum = 0.0f;
            for (int64_t r = c.rt.off[0]; r < c.rt.off[(size_t)ne]; ++r) {
                const int32_t sl = c.rt.sorted[(size_t)r];
                if (sl >= 0 && sl / k == tok) sum += 0.35f * bf2f(y_dn[(size_t)(r * D + col)]);
            }
            const float p = bf2f(f2bf(bf2f(sh[(size_t)(tok * D + col)]) * gate));
            const float want = bf2f(f2bf(p + bf2f(f2bf(sum))));
            const float got = bf2f(y_dng[(size_t)(tok * D + col)]);
            max_err = std::max(max_err, (double)std::fabs(want - got));
            max_ref = std::max(max_ref, (double)std::fabs(want));
        }
    }
    if (max_ref == 0.0 || max_err > max_ref / 64.0) { fail("L: ref_dng mismatch vs ref_down gather"); return; }

    /* Ragged down_gather ref against ragged down */
    std::vector<int32_t> widths((size_t)ne, (int32_t)W);
    std::vector<const Expert*> ed_ptrs((size_t)ne);
    for (int64_t e = 0; e < ne; ++e) ed_ptrs[(size_t)e] = &c.dn[(size_t)e];
    RkBlobBuf rk_dn = pack_rk_chunk_test(0, D, 48, widths, ed_ptrs);
    RadTensor rk_dn_t{};
    rk_dn_t.data = rk_dn.ptr;
    rk_dn_t.dtype = RAD_U32;
    rk_dn_t.rank = 3;
    rk_dn_t.shape[0] = rk_dn.shape[0];
    rk_dn_t.shape[1] = rk_dn.shape[1];
    rk_dn_t.shape[2] = rk_dn.shape[2];
    rk_dn_t.stride[2] = 1;
    rk_dn_t.stride[1] = rk_dn.shape[2];
    rk_dn_t.stride[0] = rk_dn.shape[1] * rk_dn.shape[2];
    std::vector<uint16_t> hc_rkg = hc_in, y_rkg((size_t)(M * D), 0);
    RadParam prkg[] = {
        RAD_INT("n_expert", ne), RAD_INT("n_chunks", 1), RAD_INT("chunk_exp", ne),
        RAD_INT("top_k", k), RAD_INT("K", W), RAD_INT("N", D), RAD_INT("m", 48),
        RAD_STR("codebook", "mad"), RAD_INT("h_rot", 1), RAD_INT("hc_n", 2),
        RAD_INT("gated", 1), RAD_INT("M", M)
    };
    RadTensor trkg[KTQI_DNRKG_N_OPD] = {};
    trkg[KTQI_DNRKG_X] = mat_t(h.data(), RAD_F16, T, W);
    trkg[KTQI_DNRKG_SORTED] = o_dn.t[KTQI_DN_SORTED];
    trkg[KTQI_DNRKG_OFF] = o_dn.t[KTQI_DN_OFFSET];
    trkg[KTQI_DNRKG_EW] = mat_t(ew.data(), RAD_F32, M, k);
    trkg[KTQI_DNRKG_DN0] = rk_dn_t;
    trkg[KTQI_DNRKG_SOUT] = mat_t(sh.data(), RAD_BF16, M, D);
    trkg[KTQI_DNRKG_SGATE] = vec_t(sg.data(), RAD_BF16, M);
    trkg[KTQI_DNRKG_HC_INJ] = mat_t(inj.data(), RAD_BF16, M, 2);
    trkg[KTQI_DNRKG_Y] = mat_t(y_rkg.data(), RAD_BF16, M, D);
    trkg[KTQI_DNRKG_HC_H] = mat_t(hc_rkg.data(), RAD_BF16, M, 2 * D);
    RadArgs arkg{}; arkg.p = prkg; arkg.n_p = 12; arkg.t = trkg; arkg.n_t = KTQI_DNRKG_N_OPD;
    if (ktqi_moe_ref_dnrkg(&arkg, nullptr) != RAD_OK) { fail("L: ref_dnrkg failed"); return; }
    if (y_rkg != y_dng || hc_rkg != hc_dng) { fail("L: ref_dnrkg != ref_dng bit-for-bit"); return; }
    prkg[7] = RAD_STR("codebook", "cub");
    if (ktqi_moe_ref_dnrkg(&arkg, nullptr) != RAD_E_DTYPE) { fail("L: ref_dnrkg codebook cub -> DTYPE"); return; }
    std::printf("L gather refs: ref_dng and ref_dnrkg match ref_down + shared + HyperConn bit-for-bit\n");
}

int main() {
    double worst[2] = {0, 0};
    const int rates[] = {32, 48, 64, 80, 96, 40, 66, 8, 122};   /* K 2, 3, 4, 5, 6, 2.5, 4.125, 0.5, 7.625 */
    int n = 0;
    for (int m : rates) {
        test_values(m, 128, 256, 6, 2, 5, worst); ++n;
        test_invariants(m);
    }
    for (int m : {64, 40, 122}) { test_values(m, 128, 256, 6, 2, 5, worst, "gelu_tanh"); ++n; }
    test_m_axis(64); test_m_axis(40);   /* the M axis at an integer and a fractional rate */
    test_values(64, 256, 128, 4, 4, 3, worst); ++n;      /* W > D, every token to every expert */
    test_values(48, 128, 128, 16, 1, 9, worst); ++n;     /* top_k 1 */
    std::printf("A values: %d cases, max |err| / max |ref|: h %.3g, y %.3g (bound 1/64 = 0.0156)\n", n, worst[0], worst[1]);
    std::printf("B invariants: %zu rates (stacked == pointer, one class == two, the h_rot pair, the zero rule)\n",
                sizeof rates / sizeof rates[0]);
    test_refusals();
    std::printf("C refusals: 33\n");
    for (int m : {64, 40}) for (const char* glu : {(const char*)nullptr, "gelu_tanh"}) { test_limit(m, glu); }
    std::printf("E limit: 4 cases (rate 4 and 2.5 x {silu, gelu_tanh}, each open and clipped), limit 0 == absent, 5 limit refusals\n");
    test_families();
    std::printf("F families: 5 op shapes (256 / 8, 128 / 8 gelu_tanh, 512 / 16 with the limit, 512 / 8 with and without it)\n");
    test_glu();
    double up_worst[2] = {0, 0};
    int nu = 0;
    for (int m : rates) {
        test_values_up(m, 128, 256, 6, 2, 5, up_worst, true); ++nu;
        test_invariants_up(m);
    }
    test_values_up(64, 384, 256, 4, 2, 3, up_worst, false); ++nu;   /* f16 input a, W = 384 (not % 256) */
    test_values_up(40, 384, 128, 5, 3, 4, up_worst, true); ++nu;
    test_refusals_up();
    std::printf("H moe_ktq_up: %d cases + 3 Nemotron-H family shapes, max |err| / max |ref|: h %.3g, y %.3g (bound 1/64)\n",
                nu, up_worst[0], up_worst[1]);
    test_cohorts();
    test_ragged();
    test_gather_refs();
    std::printf(FAILS ? "FAIL (%d)\n" : "PASS\n", FAILS);
    return FAILS ? 1 : 0;
}
