// SoloKV plugin operator reference checks (gfx1100): CPU double-precision reference vs the rows
// the plugin registers. Covers the paged-decode and multi-row rows for all four exposed tiers
// (bf16 / fp8 / int4_g64 / extreme), including the history-position RoPE rotation of the
// reconstructed pre-RoPE rope branch, the QSA selection translation row, and the encode row.
// Tier rows are packed by the plugin's own solokv_write_paged row and read back for the
// reference, so packing and decoding are both exercised. Deterministic inputs; every case prints
// its shape/coverage, worst absolute error, relative error and PASS/FAIL.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "device_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using rad_devtest::Device;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::tens;

namespace {

constexpr int64_t H = 16, G = 2, DR = 64, DN = 192, HD = 256, RR = 192, DA = 1856;
constexpr int64_t INR = G * DR, INN = G * DN, INV = G * HD;
constexpr float SCALE = 0.0625f;
constexpr int64_t BS = 4;
constexpr int64_t T = 37;       // past tokens: shuffled block table, last page partial (36 only)
constexpr int64_t NB = 12;      // physical pages in the shared slot
constexpr float THETA = 1e7f;   // Qwen4 rope_theta: makes the history rotation observable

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
uint16_t u16h(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
float e4m3_host(uint8_t b) {
    const int s = (b >> 7) & 1, e = (b >> 3) & 0xf, m = b & 7;
    float f;
    if (e == 0) f = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) f = NAN;
    else f = (1.0f + (float)m / 8.0f) * std::exp2((float)(e - 7));
    return s ? -f : f;
}
int64_t align16h(int64_t v) { return (v + 15) & ~int64_t(15); }

struct Ref {
    std::vector<float> dkr, dkn, dv, far;   // BF16 values widened to f32
    int64_t r_dim = RR, d_abs = DA;
    float theta = 0.f, rope_scale = 1.f;
};

/* Reference for one query row: `past` shared cache rows ([r_dim + d_abs] = C_rope | C_abs) at
 * absolute positions `past_pos`, each weighted through the absorbed query; then `self` rows
 * (k, v [G*HD]) with the exact full-HD q.k score. With theta > 0 the rope branch reconstructs
 * k_pre = D_k_rope C_rope and rotates it by the history position (NeoX half-split pairs), exactly
 * like the kernels; C_abs keeps the absorbed score. The group weights are
 * exp(clamp(far, -1.5, 1.5)) * scale, as the kernel computes them. */
void ref_row(const Ref& r, const float* q, const std::vector<const float*>& past,
             const std::vector<int>& past_pos, const std::vector<const float*>& selfk,
             const std::vector<const float*>& selfv, float* out) {
    const int np = (int)past.size(), ns = (int)selfk.size();
    const int64_t rrn = r.r_dim, dan = r.d_abs;
    std::vector<double> sc((size_t)(np + ns)), p((size_t)(np + ns));
    for (int h = 0; h < H; ++h) {
        const int g = h / (H / G);
        const double fs = std::exp(std::min(std::max(r.far[g], -1.5f), 1.5f)) * SCALE;
        std::vector<double> qt((size_t)dan, 0);
        for (int64_t a = 0; a < dan; ++a) {
            double s = 0;
            for (int d = 0; d < DN; ++d)
                s += (double)q[h * HD + DR + d] * r.dkn[(g * DN + d) * dan + a];
            qt[(size_t)a] = s * fs;
        }
        for (int t = 0; t < np; ++t) {
            double s = 0;
            if (r.theta > 0.f) {
                const double rs = (r.rope_scale != 0.f) ? (double)r.rope_scale : 1.0;
                for (int i = 0; i < DR / 2; ++i) {
                    double k0 = 0, k1 = 0;
                    for (int64_t rr = 0; rr < rrn; ++rr) {
                        const double c = (double)past[t][rr];
                        k0 += c * r.dkr[(g * DR + i) * rrn + rr];
                        k1 += c * r.dkr[(g * DR + i + DR / 2) * rrn + rr];
                    }
                    const double om = std::pow((double)r.theta, -2.0 * (double)i / (double)DR);
                    const double ang = (double)past_pos[t] / rs * om;
                    const double y0 = k0 * std::cos(ang) - k1 * std::sin(ang);
                    const double y1 = k0 * std::sin(ang) + k1 * std::cos(ang);
                    s += fs * ((double)q[h * HD + i] * y0 +
                               (double)q[h * HD + i + DR / 2] * y1);
                }
            } else {
                for (int64_t rr = 0; rr < rrn; ++rr) {
                    double qe = 0;
                    for (int d = 0; d < DR; ++d)
                        qe += (double)q[h * HD + d] * r.dkr[(g * DR + d) * rrn + rr];
                    s += qe * fs * (double)past[t][rr];
                }
            }
            for (int64_t a = 0; a < dan; ++a) s += qt[(size_t)a] * (double)past[t][rrn + a];
            sc[(size_t)t] = s;
        }
        for (int i = 0; i < ns; ++i) {
            double s = 0;
            for (int d = 0; d < HD; ++d)
                s += (double)q[h * HD + d] * selfk[i][g * HD + d];
            sc[(size_t)(np + i)] = s * SCALE;
        }
        double mx = -1e300;
        for (double x : sc) mx = std::max(mx, x);
        double sum = 0;
        for (int i = 0; i < np + ns; ++i) { p[(size_t)i] = std::exp(sc[(size_t)i] - mx); sum += p[(size_t)i]; }
        std::vector<double> cb((size_t)dan, 0);
        for (int t = 0; t < np; ++t) {
            const double w = p[(size_t)t] / sum;
            for (int64_t a = 0; a < dan; ++a) cb[(size_t)a] += w * (double)past[t][rrn + a];
        }
        for (int d = 0; d < HD; ++d) {
            double o = 0;
            for (int i = 0; i < ns; ++i) o += p[(size_t)(np + i)] / sum * (double)selfv[i][g * HD + d];
            for (int64_t a = 0; a < dan; ++a) o += cb[(size_t)a] * r.dv[(g * HD + d) * dan + a];
            out[h * HD + d] = (float)o;
        }
    }
}

void errors(const std::vector<float>& got, const std::vector<float>& ref, double& mx, double& rel) {
    mx = 0;
    double mr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { mx = mr = rel = INFINITY; return; }
        mx = std::max(mx, (double)std::fabs((double)got[i] - (double)ref[i]));
        mr = std::max(mr, std::fabs((double)ref[i]));
    }
    rel = mr > 0 ? mx / mr : mx;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("solokv_ref_check start\n");
    if (argc < 2) { std::fprintf(stderr, "usage: %s solokvk.dll\n", argv[0]); return 2; }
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
    const RadKernelInfo* writer = pl.row("solokv_write_paged");
    if (!enc || !paged || !multi || !selm || !writer) {
        std::fprintf(stderr, "rows missing (encode=%p paged=%p multi=%p sel_map=%p write_paged=%p)\n",
                     (const void*)enc, (const void*)paged, (const void*)multi,
                     (const void*)selm, (const void*)writer);
        return 1;
    }
    bool all_ok = true;
    std::mt19937 rng(20261231u);
    auto now = [](double& mx, double& rel, bool rc, double tol, const char* name) {
        const bool ok = rc && rel <= tol;
        std::printf("%-54s tol rel<=%.0e maxabs %.3g rel %.3g | %s\n", name, tol, mx, rel,
                    ok ? "PASS" : "FAIL");
        return ok;
    };

    /* Shared slot block table (shuffled; logical blocks 0..9 cover T=37 tokens). */
    std::vector<int32_t> bt = { 5, 2, 9, 0, 11, 7, 3, 10, 1, 6, 4, 8 };
    Device<int32_t> dbt(bt);

    struct TierCfg { const char* name; int64_t r_dim, d_abs; int qr, qa; };
    const TierCfg tiers[] = {
        { "bf16", RR, DA, 0, 0 },
        { "fp8", RR, DA, 0, 1 },
        { "int4", RR, DA, 1, 2 },
        { "extreme", 64, 960, 1, 2 },
    };

    for (const TierCfg& tc : tiers) {
        const int64_t r_dim = tc.r_dim, d_abs = tc.d_abs;
        const int qr = tc.qr, qa = tc.qa;
        const int64_t DH = r_dim + d_abs;
        /* Official SoloKVPagedLayout row slices (16-byte aligned). */
        const int64_t cr_b = qr == 0 ? r_dim * 2 : (qr == 1 ? r_dim : r_dim / 2);
        const int64_t ca_b = qa == 0 ? d_abs * 2 : (qa == 1 ? d_abs : d_abs / 2);
        const int64_t crs_b = qr == 0 ? 0 : (qr == 1 ? 2 : (r_dim / 64) * 2);
        const int64_t cas_b = qa == 0 ? 0 : (qa == 1 ? 2 : (d_abs / 64) * 2);
        const int64_t off_ca = align16h(cr_b);
        const int64_t off_crs = align16h(off_ca + ca_b);
        const int64_t off_cas = align16h(off_crs + crs_b);
        const int64_t row_bytes = align16h(off_cas + cas_b);

        auto dkr_h = genb((size_t)INR * r_dim, 0.03f, rng);
        auto dkn_h = genb((size_t)INN * d_abs, 0.03f, rng);
        auto dv_h = genb((size_t)INV * d_abs, 0.03f, rng);
        Ref ref;
        ref.r_dim = r_dim; ref.d_abs = d_abs;
        ref.dkr = to_f(dkr_h); ref.dkn = to_f(dkn_h); ref.dv = to_f(dv_h);
        ref.far = { 0.5f, -0.3f };
        Device<uint16_t> ddkr(dkr_h), ddkn(dkn_h), ddv(dv_h);
        Device<float> dfar(ref.far);

        /* Write the T history rows into the shared slot through the tier packer, then read the
         * tier bytes back and decode them on the host as the reference C values. */
        auto crv = genb((size_t)T * r_dim, 0.3f, rng);
        auto cav = genb((size_t)T * d_abs, 0.3f, rng);
        const uint8_t sentinel = 0x5a;
        std::vector<uint8_t> kv0((size_t)NB * BS * row_bytes, sentinel);
        Device<uint16_t> dcrv(crv), dcav(cav);
        Device<uint8_t> dkv(kv0);
        std::vector<int32_t> slots((size_t)T);
        for (int64_t t = 0; t < T; ++t) slots[(size_t)t] = bt[(size_t)(t / BS)] * BS + (int32_t)(t % BS);
        Device<int32_t> dsl(slots);
        std::vector<RadTensor> tw = {
            tens(dcrv.p, RAD_BF16, {T, r_dim}), tens(dcav.p, RAD_BF16, {T, d_abs}),
            tens(dkv.p, RAD_U8, {NB, 1, BS, row_bytes}), tens(dsl.p, RAD_I32, {T}) };
        const std::vector<RadParam> pw = { pint("M", T), pint("q_rope", qr), pint("q_abs", qa) };
        RadArgs aw{};
        aw.t = tw.data(); aw.n_t = (int)tw.size();
        aw.p = pw.data(); aw.n_p = (int)pw.size();
        aw.world_size = 1;
        const int rcw = writer->launch(&aw, nullptr);
        (void)hipDeviceSynchronize();
        const auto hadrv = dkv.get();
        std::printf("tier %-8s write_paged rc=%d row_bytes=%lld\n", tc.name, rcw,
                    (long long)row_bytes);
        std::vector<std::vector<float>> rowf((size_t)T);
        for (int64_t t = 0; t < T; ++t) {
            const uint8_t* rp = hadrv.data() + (size_t)slots[(size_t)t] * (size_t)row_bytes;
            rowf[(size_t)t].resize((size_t)DH);
            for (int64_t rr = 0; rr < r_dim; ++rr) {
                if (qr == 0) rowf[(size_t)t][(size_t)rr] = rad_bf16_to_f32(u16h(rp + 2 * rr));
                else rowf[(size_t)t][(size_t)rr] =
                    e4m3_host(rp[rr]) * rad_f16_to_f32(u16h(rp + off_crs));
            }
            for (int64_t a = 0; a < d_abs; ++a) {
                float v;
                if (qa == 0) v = rad_bf16_to_f32(u16h(rp + off_ca + 2 * a));
                else if (qa == 1) v = e4m3_host(rp[off_ca + a]) * rad_f16_to_f32(u16h(rp + off_cas));
                else {
                    const int64_t g = a / 64, k = a % 64;
                    const uint8_t byte = rp[off_ca + g * 32 + (k < 32 ? k : k - 32)];
                    const int nib = k < 32 ? (byte & 15) : (byte >> 4);
                    v = (float)(nib - 8) * rad_f16_to_f32(u16h(rp + off_cas + 2 * g));
                }
                rowf[(size_t)t][(size_t)(r_dim + a)] = v;
            }
        }

        auto q_h = genb((size_t)H * HD, 0.3f, rng);
        auto k_h = genb((size_t)G * HD, 0.3f, rng);
        auto v_h = genb((size_t)G * HD, 0.3f, rng);
        Device<uint16_t> dq(q_h), dk(k_h), dvs(v_h);
        Device<uint16_t> dout(std::vector<uint16_t>((size_t)H * HD, 0));
        const auto qf = to_f(q_h), kf = to_f(k_h), vf = to_f(v_h);

        std::vector<int32_t> su = { (int32_t)T };
        Device<int32_t> dsu(su);

        auto run_paged = [&](bool selected, float theta) {
            const std::vector<int32_t> selv = { 0, 3, 5, 9 };
            Device<int32_t> dsel(selv), dns(std::vector<int32_t>{ (int32_t)selv.size() });
            std::vector<RadTensor> tp = {
                tens(dq.p, RAD_BF16, {1, H * HD}), tens(dk.p, RAD_BF16, {1, G * HD}),
                tens(dvs.p, RAD_BF16, {1, G * HD}),
                tens(dkv.p, RAD_U8, {NB, 1, BS, row_bytes}), tens(dbt.p, RAD_I32, {1, NB}),
                tens(dsu.p, RAD_I32, {1}), tens(ddkr.p, RAD_BF16, {INR, r_dim}),
                tens(ddkn.p, RAD_BF16, {INN, d_abs}), tens(ddv.p, RAD_BF16, {INV, d_abs}),
                tens(dfar.p, RAD_F32, {G}), tens(dout.p, RAD_BF16, {1, H * HD}) };
            std::vector<const float*> past;
            std::vector<int> pos;
            if (selected) {
                tp.push_back(tens(dsel.p, RAD_I32, {1, (int64_t)selv.size()}));
                tp.push_back(tens(dns.p, RAD_I32, {1}));
                for (int32_t b : selv)
                    for (int32_t t = b * (int32_t)BS;
                         t < std::min<int32_t>((int32_t)T, (b + 1) * (int32_t)BS); ++t) {
                        past.push_back(rowf[(size_t)t].data());
                        pos.push_back(t);
                    }
            } else {
                for (int64_t t = 0; t < T; ++t) {
                    past.push_back(rowf[(size_t)t].data());
                    pos.push_back((int)t);
                }
            }
            const std::vector<RadParam> psp = {
                pint("M", 1), pf64("scale", SCALE), pint("max_seqs", 1), pint("max_ctx", 8192),
                pint("r_dim", r_dim), pint("d_abs", d_abs), pint("q_rope", qr), pint("q_abs", qa),
                pf64("theta", theta), pf64("rope_scale", 1.0) };
            RadArgs a{};
            a.t = tp.data(); a.n_t = (int)tp.size();
            a.p = psp.data(); a.n_p = (int)psp.size();
            a.world_size = 1;
            const int64_t scb = paged->scratch ? paged->scratch(&a) : 0;
            Device<uint8_t> dscr(std::vector<uint8_t>((size_t)(scb > 0 ? scb : 0)));
            a.scratch = dscr.p; a.scratch_bytes = scb;
            const int rc = paged->launch(&a, nullptr);
            (void)hipDeviceSynchronize();
            const auto got = to_f(dout.get());
            ref.theta = theta;
            std::vector<float> want((size_t)H * HD);
            ref_row(ref, qf.data(), past, pos, { kf.data() }, { vf.data() }, want.data());
            double mx = 0, rel = 0;
            errors(got, want, mx, rel);
            if (rel > 2e-2 || !std::isfinite(mx)) {
                float rmax = 0;
                for (const auto& row : rowf)
                    for (float x : row) rmax = std::max(rmax, std::fabs(x));
                std::printf("  dbg rc=%d got[0..2]=%.4g %.4g %.4g want=%.4g %.4g %.4g "
                            "rowf_max=%.4g\n", rc, got[0], got[1], got[2], want[0], want[1],
                            want[2], rmax);
            }
            char name[128];
            std::snprintf(name, sizeof name, "paged %-8s %-6s theta=%g T=37",
                          tc.name, selected ? "sel" : "plain", (double)theta);
            all_ok = now(mx, rel, rc == RAD_OK, 2e-2, name) && all_ok;
        };
        run_paged(false, 0.f);
        run_paged(false, THETA);
        run_paged(true, THETA);
        if (rcw != RAD_OK) all_ok = false;

        /* Multi-row causal verify: n_seq=1, M=8, past=5 shared rows (tokens 0..4), self rows 0..i
         * for query i. Exercises the cbar small-M band (qfull_rows > M). */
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
                tens(dkv.p, RAD_U8, {NB, 1, BS, row_bytes}), tens(dbt.p, RAD_I32, {1, NB}),
                tens(dsu8.p, RAD_I32, {1}), none, none, tens(ddkr.p, RAD_BF16, {INR, r_dim}),
                tens(ddkn.p, RAD_BF16, {INN, d_abs}), tens(ddv.p, RAD_BF16, {INV, d_abs}),
                tens(dfar.p, RAD_F32, {G}), tens(dout8.p, RAD_BF16, {M, H * HD}) };
            const std::vector<RadParam> pm = {
                pint("M", M), pint("max_rows", M), pint("max_ctx", 64), pint("r_dim", r_dim),
                pint("d_abs", d_abs), pint("q_rope", qr), pint("q_abs", qa),
                pint("qfull_rows", 32), pint("split_cap", 1), pf64("scale", SCALE),
                pf64("theta", (double)THETA), pf64("rope_scale", 1.0) };
            RadArgs a{};
            a.t = tm.data(); a.n_t = (int)tm.size();
            a.p = pm.data(); a.n_p = (int)pm.size();
            a.world_size = 1;
            const int64_t scb = multi->scratch ? multi->scratch(&a) : 0;
            Device<uint8_t> dscr(std::vector<uint8_t>((size_t)(scb > 0 ? scb : 0)));
            a.scratch = dscr.p; a.scratch_bytes = scb;
            const int rc = multi->launch(&a, nullptr);
            (void)hipDeviceSynchronize();
            const auto got8 = to_f(dout8.get());
            const auto qf8 = to_f(q8), kf8 = to_f(k8), vf8 = to_f(v8);
            ref.theta = THETA;
            std::vector<float> want((size_t)M * H * HD);
            std::vector<const float*> past;
            std::vector<int> pos;
            for (int64_t t = 0; t < PAST; ++t) {
                past.push_back(rowf[(size_t)t].data());
                pos.push_back((int)t);
            }
            for (int64_t i = 0; i < M; ++i) {
                std::vector<const float*> sk, sv;
                for (int64_t j = 0; j <= i; ++j) {
                    sk.push_back(kf8.data() + (size_t)j * G * HD);
                    sv.push_back(vf8.data() + (size_t)j * G * HD);
                }
                ref_row(ref, qf8.data() + (size_t)i * H * HD, past, pos, sk, sv,
                        want.data() + (size_t)i * H * HD);
            }
            double mx = 0, rel = 0;
            errors(got8, want, mx, rel);
            if (rel > 2e-2 || !std::isfinite(mx))
                std::printf("  dbg multi rc=%d got[0..2]=%.4g %.4g %.4g want=%.4g %.4g %.4g\n",
                            rc, got8[0], got8[1], got8[2], want[0], want[1], want[2]);
            char name[128];
            std::snprintf(name, sizeof name, "multi %-8s causal theta=%g M=8 past=5", tc.name,
                          (double)THETA);
            all_ok = now(mx, rel, rc == RAD_OK, 2e-2, name) && all_ok;
        }

        if (std::strcmp(tc.name, "int4") == 0) {
            auto setenvv = [](const char* n, const char* v) {
#ifdef _WIN32
                _putenv_s(n, v);
#else
                setenv(n, v, 1);
#endif
            };
            /* Focused coverage of the remaining decode bands on the quantized tier:
             * the M > qfull_rows WMMA and scalar absorbed paths, the opt-in merge-groups variant,
             * the scalar cbar band, and the paged kernel with WMMA decode disabled. */
            auto run_multi_case = [&](int64_t M, const char* label, const char* en, const char* ev) {
                const int64_t PAST = 5;
                auto qm = genb((size_t)M * H * HD, 0.3f, rng);
                auto km = genb((size_t)M * G * HD, 0.3f, rng);
                auto vm = genb((size_t)M * G * HD, 0.3f, rng);
                Device<uint16_t> dqm(qm), dkm(km), dvm(vm);
                Device<uint16_t> doutm(std::vector<uint16_t>((size_t)M * H * HD, 0));
                std::vector<int32_t> sum = { (int32_t)(PAST + M) };
                Device<int32_t> dsum(sum);
                RadTensor none{};
                std::vector<RadTensor> tm = {
                    tens(dqm.p, RAD_BF16, {M, H * HD}), tens(dkm.p, RAD_BF16, {M, G * HD}),
                    tens(dvm.p, RAD_BF16, {M, G * HD}),
                    tens(dkv.p, RAD_U8, {NB, 1, BS, row_bytes}), tens(dbt.p, RAD_I32, {1, NB}),
                    tens(dsum.p, RAD_I32, {1}), none, none,
                    tens(ddkr.p, RAD_BF16, {INR, r_dim}), tens(ddkn.p, RAD_BF16, {INN, d_abs}),
                    tens(ddv.p, RAD_BF16, {INV, d_abs}), tens(dfar.p, RAD_F32, {G}),
                    tens(doutm.p, RAD_BF16, {M, H * HD}) };
                const std::vector<RadParam> pm = {
                    pint("M", M), pint("max_rows", M), pint("max_ctx", 64),
                    pint("r_dim", r_dim), pint("d_abs", d_abs), pint("q_rope", qr),
                    pint("q_abs", qa), pint("qfull_rows", 32), pint("split_cap", 1),
                    pf64("scale", SCALE), pf64("theta", (double)THETA), pf64("rope_scale", 1.0) };
                RadArgs a{};
                a.t = tm.data(); a.n_t = (int)tm.size();
                a.p = pm.data(); a.n_p = (int)pm.size();
                a.world_size = 1;
                const int64_t scb = multi->scratch ? multi->scratch(&a) : 0;
                Device<uint8_t> dscr(std::vector<uint8_t>((size_t)(scb > 0 ? scb : 0)));
                a.scratch = dscr.p; a.scratch_bytes = scb;
                if (en) setenvv(en, ev);
                const int rc = multi->launch(&a, nullptr);
                (void)hipDeviceSynchronize();
                if (en) setenvv(en, "");
                const auto gotm = to_f(doutm.get());
                const auto qfm = to_f(qm), kfm = to_f(km), vfm = to_f(vm);
                ref.theta = THETA;
                std::vector<float> want((size_t)M * H * HD);
                std::vector<const float*> past;
                std::vector<int> pos;
                for (int64_t t = 0; t < PAST; ++t) {
                    past.push_back(rowf[(size_t)t].data());
                    pos.push_back((int)t);
                }
                for (int64_t i = 0; i < M; ++i) {
                    std::vector<const float*> sk, sv;
                    for (int64_t j = 0; j <= i; ++j) {
                        sk.push_back(kfm.data() + (size_t)j * G * HD);
                        sv.push_back(vfm.data() + (size_t)j * G * HD);
                    }
                    ref_row(ref, qfm.data() + (size_t)i * H * HD, past, pos, sk, sv,
                            want.data() + (size_t)i * H * HD);
                }
                double mx = 0, rel = 0;
                errors(gotm, want, mx, rel);
                char name[128];
                std::snprintf(name, sizeof name, "multi %-8s %-15s theta=%g M=%lld",
                              tc.name, label, (double)THETA, (long long)M);
                all_ok = now(mx, rel, rc == RAD_OK, 2e-2, name) && all_ok;
            };
            run_multi_case(40, "wmma", nullptr, nullptr);
            run_multi_case(40, "scalar", "RADIANCE_SOLOKV_WMMA", "0");
            run_multi_case(40, "merge-groups", "RADIANCE_SOLOKV_ABSORBED_MERGE_GROUPS", "1");
            run_multi_case(8, "cbar-scalar", "RADIANCE_SOLOKV_WMMA_DECODE", "0");
            setenvv("RADIANCE_SOLOKV_WMMA_DECODE", "0");
            run_paged(false, THETA);
            setenvv("RADIANCE_SOLOKV_WMMA_DECODE", "");
        }
    }

    /* QSA selection translation: physical pages -> logical ids, unmatched -> -1. */
    {
        const int64_t M = 3, P = 6;
        const int64_t NT = 37;
        std::vector<int32_t> su1 = { (int32_t)NT };
        Device<int32_t> dsu1(su1);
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
            tens(dbt.p, RAD_I32, {1, NB}), tens(dsu1.p, RAD_I32, {1}), none,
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

    /* Encode: stage += projection with per-element BF16 rounding (reset=0 accumulation). */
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
