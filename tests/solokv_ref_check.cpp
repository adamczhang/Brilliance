// SoloKV plugin operator reference checks (gfx1100): CPU double-precision reference vs the rows
// the plugin registers. Covers the encode row, paged decode (plain, shuffled block table with a
// partial final page, and a QSA selection subset with self gating), the multi-row causal
// verify/prefill row, and the QSA selection translation row. Deterministic inputs; every case
// prints its shape/coverage, worst absolute error, relative error and PASS/FAIL.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "device_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using rad_devtest::Device;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::tens;

namespace {

constexpr int64_t H = 16, G = 2, DR = 64, DN = 192, HD = 256, RR = 192, DA = 1856, W = RR + DA;
constexpr int64_t INR = G * DR, INN = G * DN, INV = G * HD;
constexpr float SCALE = 0.0625f;
constexpr int64_t BS = 4;
constexpr int64_t T = 37;       // past tokens: shuffled block table, last page partial (36 only)
constexpr int64_t NB = 12;      // physical pages in the shared slot
constexpr int64_t NLOG = 10;    // logical blocks covering T tokens

std::vector<uint16_t> genb(size_t n, float scale, std::mt19937& rng) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = rad_f32_to_bf16((float)((int)(rng() % 2001u) - 1000) * scale);
    return v;
}
std::vector<float> to_f(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = rad_bf16_to_f32(v[i]);
    return o;
}

struct Ref {
    std::vector<float> dkr, dkn, dv, far;   // BF16 values widened to f32
};

/* Reference for one query row: `past` shared cache rows ([W] = C_rope | C_abs), each weighted
 * through the absorbed query; then `self` rows (k, v [G*HD]) with the exact full-HD q.k score.
 * The group weights are exp(clamp(far, -1.5, 1.5)) * scale, as the kernel computes them. */
void ref_row(const Ref& r, const float* q, const std::vector<const float*>& past,
             const std::vector<const float*>& selfk, const std::vector<const float*>& selfv,
             float* out) {
    const int np = (int)past.size(), ns = (int)selfk.size();
    std::vector<double> sc((size_t)(np + ns)), p((size_t)(np + ns));
    for (int h = 0; h < H; ++h) {
        const int g = h / (H / G);
        const double fs = std::exp(std::min(std::max(r.far[g], -1.5f), 1.5f)) * SCALE;
        std::vector<double> qe(RR, 0), qt(DA, 0);
        for (int rr = 0; rr < RR; ++rr) {
            double s = 0;
            for (int d = 0; d < DR; ++d)
                s += (double)q[h * HD + d] * r.dkr[(g * DR + d) * RR + rr];
            qe[rr] = s * fs;
        }
        for (int a = 0; a < DA; ++a) {
            double s = 0;
            for (int d = 0; d < DN; ++d)
                s += (double)q[h * HD + DR + d] * r.dkn[(g * DN + d) * DA + a];
            qt[a] = s * fs;
        }
        for (int t = 0; t < np; ++t) {
            double s = 0;
            for (int rr = 0; rr < RR; ++rr) s += qe[rr] * (double)past[t][rr];
            for (int a = 0; a < DA; ++a) s += qt[a] * (double)past[t][RR + a];
            sc[t] = s;
        }
        for (int i = 0; i < ns; ++i) {
            double s = 0;
            for (int d = 0; d < HD; ++d)
                s += (double)q[h * HD + d] * selfk[i][g * HD + d];
            sc[np + i] = s * SCALE;
        }
        double mx = -1e300;
        for (double x : sc) mx = std::max(mx, x);
        double sum = 0;
        for (int i = 0; i < np + ns; ++i) { p[i] = std::exp(sc[i] - mx); sum += p[i]; }
        std::vector<double> cb(DA, 0);
        for (int t = 0; t < np; ++t) {
            const double w = p[t] / sum;
            for (int a = 0; a < DA; ++a) cb[a] += w * past[t][RR + a];
        }
        for (int d = 0; d < HD; ++d) {
            double o = 0;
            for (int i = 0; i < ns; ++i) o += p[np + i] / sum * selfv[i][g * HD + d];
            for (int a = 0; a < DA; ++a) o += cb[a] * r.dv[(g * HD + d) * DA + a];
            out[h * HD + d] = (float)o;
        }
    }
}

void errors(const std::vector<float>& got, const std::vector<float>& ref, double& mx, double& rel) {
    mx = 0;
    double mr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        mx = std::max(mx, (double)std::fabs((double)got[i] - (double)ref[i]));
        mr = std::max(mr, std::fabs((double)ref[i]));
    }
    rel = mr > 0 ? mx / mr : mx;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("solokv_ref_check start\n");
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s solokvk.dll\n", argv[0]);
        return 2;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    (void)hipSetDevice(0);
    KernelPlugin pl;
    if (!pl.open(argv[1])) { std::fprintf(stderr, "open failed\n"); return 1; }
    const RadKernelInfo* enc = pl.row("solokv_encode");
    const RadKernelInfo* paged = pl.row("solokv_attn_paged");
    const RadKernelInfo* multi = pl.row("solokv_attn_multi");
    const RadKernelInfo* selm = pl.row("solokv_sel_map");
    if (!enc || !paged || !multi || !selm) {
        std::fprintf(stderr, "rows missing (encode=%p paged=%p multi=%p sel_map=%p)\n",
                     (const void*)enc, (const void*)paged, (const void*)multi, (const void*)selm);
        return 1;
    }
    bool all_ok = true;

    std::mt19937 rng(20261231u);
    auto dkr_h = genb((size_t)INR * RR, 0.03f, rng);
    auto dkn_h = genb((size_t)INN * DA, 0.03f, rng);
    auto dv_h = genb((size_t)INV * DA, 0.03f, rng);
    Ref ref;
    ref.dkr = to_f(dkr_h); ref.dkn = to_f(dkn_h); ref.dv = to_f(dv_h);
    ref.far = { 0.5f, -0.3f };

    auto q_h = genb((size_t)H * HD, 0.3f, rng);
    auto k_h = genb((size_t)G * HD, 0.3f, rng);
    auto v_h = genb((size_t)G * HD, 0.3f, rng);
    auto kvh = genb((size_t)NB * BS * W, 0.3f, rng);
    std::vector<int32_t> bt = { 5, 2, 9, 0, 11, 7, 3, 10, 1, 6, 4, 8 };   // logical -> physical

    Device<uint16_t> dq(q_h), dk(k_h), dvs(v_h);
    Device<uint16_t> ddkr(dkr_h), ddkn(dkn_h), ddv(dv_h);
    Device<float> dfar(ref.far);
    std::vector<uint8_t> kvb(kvh.size() * 2);
    std::memcpy(kvb.data(), kvh.data(), kvb.size());
    Device<uint8_t> dkv(kvb);
    Device<int32_t> dbt(bt);
    Device<uint16_t> dout(std::vector<uint16_t>((size_t)H * HD, 0));

    // Cache rows as f32, indexed by logical token (through the block table).
    std::vector<std::vector<float>> rowf((size_t)T);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t phys = bt[(size_t)(t / BS)];
        const int64_t r = phys * BS + t % BS;
        rowf[(size_t)t].resize((size_t)W);
        for (int64_t c = 0; c < W; ++c)
            rowf[(size_t)t][(size_t)c] = rad_bf16_to_f32(kvh[(size_t)(r * W + c)]);
    }
    const float* qf = nullptr;
    const float* kf = nullptr;
    const float* vf = nullptr;
    std::vector<float> q_f = to_f(q_h), k_f = to_f(k_h), v_f = to_f(v_h);
    qf = q_f.data(); kf = k_f.data(); vf = v_f.data();

    const std::vector<RadParam> psp = {
        pint("M", 1), pf64("scale", SCALE), pint("max_seqs", 1), pint("max_ctx", 8192),
        pint("r_dim", RR), pint("d_abs", DA), pint("q_rope", 0), pint("q_abs", 0) };
    std::vector<int32_t> su = { (int32_t)T };
    Device<int32_t> dsu(su);

    auto run_paged = [&](bool selected) {
        const std::vector<int32_t> selv = { 0, 3, 5, 9 };
        Device<int32_t> dsel(selv), dns(std::vector<int32_t>{ (int32_t)selv.size() });
        std::vector<RadTensor> tp = {
            tens(dq.p, RAD_BF16, {1, H * HD}), tens(dk.p, RAD_BF16, {1, G * HD}),
            tens(dvs.p, RAD_BF16, {1, G * HD}),
            tens(dkv.p, RAD_U8, {NB, 1, BS, W * 2}), tens(dbt.p, RAD_I32, {1, NB}),
            tens(dsu.p, RAD_I32, {1}), tens(ddkr.p, RAD_BF16, {INR, RR}),
            tens(ddkn.p, RAD_BF16, {INN, DA}), tens(ddv.p, RAD_BF16, {INV, DA}),
            tens(dfar.p, RAD_F32, {G}), tens(dout.p, RAD_BF16, {1, H * HD}) };
        std::vector<const float*> past;
        if (selected) {
            tp.push_back(tens(dsel.p, RAD_I32, {1, (int64_t)selv.size()}));
            tp.push_back(tens(dns.p, RAD_I32, {1}));
            for (int32_t b : selv)
                for (int32_t t = b * (int32_t)BS; t < std::min<int32_t>(T, (b + 1) * (int32_t)BS); ++t)
                    past.push_back(rowf[(size_t)t].data());
        } else {
            for (int64_t t = 0; t < T; ++t) past.push_back(rowf[(size_t)t].data());
        }
        RadArgs a{};
        a.t = tp.data(); a.n_t = (int)tp.size();
        a.p = psp.data(); a.n_p = (int)psp.size();
        a.world_size = 1;
        const int64_t scb = paged->scratch ? paged->scratch(&a) : 0;
        Device<uint8_t> dscr(std::vector<uint8_t>((size_t)(scb > 0 ? scb : 0)));
        a.scratch = dscr.p;
        a.scratch_bytes = scb;
        const int rc = paged->launch(&a, nullptr);
        (void)hipDeviceSynchronize();
        const auto got = dout.get();
        std::vector<float> want((size_t)H * HD);
        ref_row(ref, qf, past, { kf }, { vf }, want.data());
        double mx = 0, rel = 0;
        errors(to_f(got), want, mx, rel);
        const bool ok = rc == RAD_OK && rel <= 1e-2;
        all_ok = all_ok && ok;
        if (selected)
            std::printf("paged QSA sel   M=1 T=37 blocks={0,3,5,9} partial page, self gated  "
                        "tol rel<=1e-2  maxabs %.3g rel %.3g | %s\n", mx, rel, ok ? "PASS" : "FAIL");
        else
            std::printf("paged plain     M=1 T=37 10 blocks shuffled, partial last page       "
                        "tol rel<=1e-2  maxabs %.3g rel %.3g | %s\n", mx, rel, ok ? "PASS" : "FAIL");
        return ok;
    };
    run_paged(false);
    run_paged(true);

    // Multi-row causal verify/prefill: n_seq=1, M=8, past=5 shared rows (tokens 0..4), self rows
    // 0..i for query i. Uniform q_len; cu_seqlens/spec_parent absent (zero descriptors).
    {
        const int64_t M = 8, PAST = 5;
        auto q8 = genb((size_t)M * H * HD, 0.3f, rng);
        auto k8 = genb((size_t)M * G * HD, 0.3f, rng);
        auto v8 = genb((size_t)M * G * HD, 0.3f, rng);
        Device<uint16_t> dq8(q8), dk8(k8), dv8(v8);
        Device<uint16_t> dout8(std::vector<uint16_t>((size_t)M * H * HD, 0));
        std::vector<int32_t> su8 = { (int32_t)(PAST + M) };
        Device<int32_t> dsu8(su8);
        RadTensor none{};
        std::vector<RadTensor> tm = {
            tens(dq8.p, RAD_BF16, {M, H * HD}), tens(dk8.p, RAD_BF16, {M, G * HD}),
            tens(dv8.p, RAD_BF16, {M, G * HD}),
            tens(dkv.p, RAD_U8, {NB, 1, BS, W * 2}), tens(dbt.p, RAD_I32, {1, NB}),
            tens(dsu8.p, RAD_I32, {1}), none, none, tens(ddkr.p, RAD_BF16, {INR, RR}),
            tens(ddkn.p, RAD_BF16, {INN, DA}), tens(ddv.p, RAD_BF16, {INV, DA}),
            tens(dfar.p, RAD_F32, {G}), tens(dout8.p, RAD_BF16, {M, H * HD}) };
        const std::vector<RadParam> pm = {
            pint("M", M), pint("max_rows", M), pint("max_ctx", 64), pint("r_dim", RR),
            pint("d_abs", DA), pint("q_rope", 0), pint("q_abs", 0), pint("qfull_rows", 0),
            pint("split_cap", 1), pf64("scale", SCALE) };
        RadArgs a{};
        a.t = tm.data(); a.n_t = (int)tm.size();
        a.p = pm.data(); a.n_p = (int)pm.size();
        a.world_size = 1;
        const int64_t scb = multi->scratch ? multi->scratch(&a) : 0;
        Device<uint8_t> dscr(std::vector<uint8_t>((size_t)(scb > 0 ? scb : 0)));
        a.scratch = dscr.p;
        a.scratch_bytes = scb;
        const int rc = multi->launch(&a, nullptr);
        (void)hipDeviceSynchronize();
        const auto got8 = to_f(dout8.get());
        const auto qf8 = to_f(q8), kf8 = to_f(k8), vf8 = to_f(v8);
        std::vector<float> want((size_t)M * H * HD);
        std::vector<const float*> past;
        for (int64_t t = 0; t < PAST; ++t) past.push_back(rowf[(size_t)t].data());
        for (int64_t i = 0; i < M; ++i) {
            std::vector<const float*> sk, sv;
            for (int64_t j = 0; j <= i; ++j) {
                sk.push_back(kf8.data() + (size_t)j * G * HD);
                sv.push_back(vf8.data() + (size_t)j * G * HD);
            }
            ref_row(ref, qf8.data() + (size_t)i * H * HD, past, sk, sv,
                    want.data() + (size_t)i * H * HD);
        }
        double mx = 0, rel = 0;
        errors(got8, want, mx, rel);
        const bool ok = rc == RAD_OK && rel <= 1e-2;
        all_ok = all_ok && ok;
        std::printf("multi-row causal M=8 n_seq=1 past=5 self=8 causal (full-HD self)   "
                    "tol rel<=1e-2  maxabs %.3g rel %.3g | %s   scratch=%lld\n",
                    mx, rel, ok ? "PASS" : "FAIL", (long long)scb);
    }

    // QSA selection translation: physical pages -> logical ids, unmatched -> -1.
    {
        const int64_t M = 3, P = 6;
        std::vector<int32_t> selv((size_t)M * P, -1), nselv = { 6, 4, 0 };
        std::vector<std::vector<int32_t>> rows = {
            { bt[0], bt[5], bt[9], bt[2], 999, 777 },
            { bt[7], bt[3], bt[1], bt[9] },
            {} };
        for (size_t i = 0; i < rows.size(); ++i)
            for (size_t j = 0; j < rows[i].size(); ++j) selv[i * P + j] = rows[i][j];
        Device<int32_t> dsel(selv), dns(nselv);
        Device<int32_t> doutm(std::vector<int32_t>((size_t)M * P, 0));
        RadTensor none{};
        std::vector<RadTensor> ts = {
            tens(dsel.p, RAD_I32, {M, P}), tens(dns.p, RAD_I32, {M}),
            tens(dbt.p, RAD_I32, {1, NB}), tens(dsu.p, RAD_I32, {1}), none,
            tens(doutm.p, RAD_I32, {M, P}) };
        const std::vector<RadParam> psm = { pint("M", M), pint("block_size", BS) };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = psm.data(); a.n_p = (int)psm.size();
        a.world_size = 1;
        const int rc = selm->launch(&a, nullptr);
        (void)hipDeviceSynchronize();
        const auto got = doutm.get();
        int64_t bad = 0;
        for (int64_t m = 0; m < M; ++m) {
            const int32_t nn = nselv[(size_t)m];
            for (int64_t j = 0; j < P; ++j) {
                int32_t want = -1;
                if (j < nn) {
                    for (int64_t l = 0; l < (T + BS - 1) / BS; ++l)
                        if (bt[(size_t)l] == rows[(size_t)m][(size_t)j]) { want = (int32_t)l; break; }
                }
                if (got[(size_t)(m * P + j)] != want) ++bad;
            }
        }
        const bool ok = rc == RAD_OK && bad == 0;
        all_ok = all_ok && ok;
        std::printf("sel_map         M=3 pitch=6 matched+unmatched+empty               "
                    "mismatches %lld | %s\n", (long long)bad, ok ? "PASS" : "FAIL");
    }

    // Encode: stage += projection with per-element BF16 rounding (reset=0 accumulation).
    {
        const int64_t M = 3;
        auto ke = genb((size_t)M * G * HD, 0.3f, rng);
        auto ve = genb((size_t)M * G * HD, 0.3f, rng);
        auto ekr = genb((size_t)RR * INR, 0.03f, rng);
        auto ekn = genb((size_t)DA * INN, 0.03f, rng);
        auto ev = genb((size_t)DA * INV, 0.03f, rng);
        auto sr0 = genb((size_t)M * RR, 0.2f, rng);
        auto sa0 = genb((size_t)M * DA, 0.2f, rng);
        Device<uint16_t> dke(ke), dve(ve), dekr(ekr), dekn(ekn), dev_(ev), dsr(sr0), dsa(sa0);
        std::vector<RadTensor> te = {
            tens(dke.p, RAD_BF16, {M, G * HD}), tens(dve.p, RAD_BF16, {M, G * HD}),
            tens(dekr.p, RAD_BF16, {RR, INR}), tens(dekn.p, RAD_BF16, {DA, INN}),
            tens(dev_.p, RAD_BF16, {DA, INV}), tens(dsr.p, RAD_BF16, {M, RR}),
            tens(dsa.p, RAD_BF16, {M, DA}) };
        const std::vector<RadParam> pe = { pint("M", M), pint("reset", 0) };
        RadArgs a{};
        a.t = te.data(); a.n_t = (int)te.size();
        a.p = pe.data(); a.n_p = (int)pe.size();
        a.world_size = 1;
        const int rc = enc->launch(&a, nullptr);
        (void)hipDeviceSynchronize();
        const auto sr_g = dsr.get(), sa_g = dsa.get();
        const auto kfe = to_f(ke), vfe = to_f(ve);
        const auto ekrf = to_f(ekr), eknf = to_f(ekn), evf = to_f(ev);
        const auto sr0f = to_f(sr0), sa0f = to_f(sa0);
        double er = 0, ea = 0;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t o = 0; o < RR; ++o) {
                double s = 0;
                for (int64_t g = 0; g < G; ++g)
                    for (int64_t d = 0; d < DR; ++d)
                        s += (double)kfe[(size_t)(m * G * HD + g * HD + d)] *
                             ekrf[(size_t)(o * INR + g * DR + d)];
                const double c = rad_bf16_to_f32(rad_f32_to_bf16((float)s));
                const double want = rad_bf16_to_f32(rad_f32_to_bf16((float)((double)sr0f[(size_t)(m * RR + o)] + c)));
                er = std::max(er, std::fabs((double)rad_bf16_to_f32(sr_g[(size_t)(m * RR + o)]) - want));
            }
            for (int64_t o = 0; o < DA; ++o) {
                double s = 0;
                for (int64_t g = 0; g < G; ++g) {
                    for (int64_t d = 0; d < DN; ++d)
                        s += (double)kfe[(size_t)(m * G * HD + g * HD + DR + d)] *
                             eknf[(size_t)(o * INN + g * DN + d)];
                    for (int64_t d = 0; d < HD; ++d)
                        s += (double)vfe[(size_t)(m * G * HD + g * HD + d)] *
                             evf[(size_t)(o * INV + g * HD + d)];
                }
                const double c = rad_bf16_to_f32(rad_f32_to_bf16((float)s));
                const double want = rad_bf16_to_f32(rad_f32_to_bf16((float)((double)sa0f[(size_t)(m * DA + o)] + c)));
                ea = std::max(ea, std::fabs((double)rad_bf16_to_f32(sa_g[(size_t)(m * DA + o)]) - want));
            }
        }
        const bool ok = rc == RAD_OK && er <= 2e-3 && ea <= 2e-3;
        all_ok = all_ok && ok;
        std::printf("encode          M=3 reset=0 (stage += layer), r=192 abs=1856       "
                    "C_rope maxabs %.3g C_abs maxabs %.3g | %s\n", er, ea, ok ? "PASS" : "FAIL");
    }

    std::printf("solokv_ref_check %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
