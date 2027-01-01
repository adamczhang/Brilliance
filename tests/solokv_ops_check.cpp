// Functional check of the solokvk plugin: dense vs paged shared-KV attention on gfx1100.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "device_test_util.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using rad_devtest::Device;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::tens;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("solokv_ops_check start\n");
    if (argc < 2) { std::fprintf(stderr, "usage: %s solokvk.dll\n", argv[0]); return 2; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) return 77;
    (void)hipSetDevice(0);   /* make a device current before the runtime's first allocation */
    KernelPlugin pl;
    if (!pl.open(argv[1])) { std::fprintf(stderr, "open failed\n"); return 1; }
    std::printf("plugin loaded\n");
    const RadKernelInfo* dense = pl.row("solokv_attn_dense");
    const RadKernelInfo* paged = pl.row("solokv_attn_paged");
    const RadKernelInfo* writer = pl.row("solokv_write");
    if (!dense || !paged) { std::fprintf(stderr, "rows missing\n"); return 1; }
    std::mt19937 rng(20261231u);
    auto gen = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = rad_f32_to_bf16(((int)(rng() % 2001u) - 1000) * scale);
        return v;
    };
    const int64_t H = 16, G = 2, DR = 64, DN = 192, HD = 256, RR = 192, DA = 1856, W = RR + DA;
    const int64_t T = 8, BS = 4, NB = 2;
    auto qr = gen(H * DR, 0.3f), qn = gen(H * DN, 0.3f), krs = gen(G * DR, 0.3f);
    auto vs = gen(G * HD, 0.3f), dkr = gen(G * DR * RR, 0.03f);
    auto dkn = gen(G * DN * DA, 0.03f), dv = gen(G * HD * DA, 0.03f);
    // The arch's q/k layout: per head, the rope DR dims then the nope DN dims (k: rope DR + nope).
    std::vector<uint16_t> qf((size_t)H * HD, 0), kf((size_t)G * HD, 0);
    for (int h = 0; h < (int)H; ++h) {
        for (int d = 0; d < (int)DR; ++d) qf[(size_t)h * HD + d] = qr[(size_t)h * DR + d];
        for (int d = 0; d < (int)DN; ++d)
            qf[(size_t)h * HD + DR + d] = qn[(size_t)h * DN + d];
    }
    for (int g = 0; g < (int)G; ++g)
        for (int d = 0; d < (int)DR; ++d) kf[(size_t)g * HD + d] = krs[(size_t)g * DR + d];
    auto paged_c = gen((size_t)NB * BS * W, 0.3f);
    std::vector<uint16_t> dense_c((size_t)T * W);
    const std::vector<int32_t> bt = { 1, 0 }, su = { (int32_t)T };
    for (int64_t t = 0; t < T; ++t) {
        const int32_t page = bt[(size_t)(t / BS)];
        for (int64_t c = 0; c < W; ++c)
            dense_c[(size_t)(t * W + c)] = paged_c[(size_t)((page * BS + t % BS) * W + c)];
    }
    std::vector<float> far = { 0.1f, -0.2f };
    Device<uint16_t> dq(qf), dk(kf), dvs(vs), ddkr(dkr), ddkn(dkn), ddv(dv);
    Device<uint16_t> dkv(paged_c), ddc(dense_c), dout(std::vector<uint16_t>((size_t)H * HD, 0));
    /* The paged group's rows are the tier's uint8 layout; the BF16 tier's 4096-byte row is the
     * same bytes as [192 bf16 | 1856 bf16]. */
    std::vector<uint8_t> paged_u8(paged_c.size() * 2);
    std::memcpy(paged_u8.data(), paged_c.data(), paged_u8.size());
    Device<uint8_t> dkv8(paged_u8);
    Device<int32_t> dbt(bt), dsu(su);
    Device<float> dfar(far);
    std::vector<RadTensor> td = {
        tens(dq.p, RAD_BF16, {1, H * HD}), tens(dk.p, RAD_BF16, {1, G * HD}),
        tens(dvs.p, RAD_BF16, {1, G * HD}),
        tens(ddc.p, RAD_BF16, {T, W}), tens(ddkr.p, RAD_BF16, {G * DR, RR}),
        tens(ddkn.p, RAD_BF16, {G * DN, DA}), tens(ddv.p, RAD_BF16, {G * HD, DA}),
        tens(dfar.p, RAD_F32, {G}), tens(dout.p, RAD_BF16, {1, H * HD}),
    };
    std::vector<RadTensor> tp = {
        tens(dq.p, RAD_BF16, {1, H * HD}), tens(dk.p, RAD_BF16, {1, G * HD}),
        tens(dvs.p, RAD_BF16, {1, G * HD}),
        tens(dkv8.p, RAD_U8, {NB, 1, BS, W * 2}), tens(dbt.p, RAD_I32, {1, 2}),
        tens(dsu.p, RAD_I32, {1}), tens(ddkr.p, RAD_BF16, {G * DR, RR}),
        tens(ddkn.p, RAD_BF16, {G * DN, DA}), tens(ddv.p, RAD_BF16, {G * HD, DA}),
        tens(dfar.p, RAD_F32, {G}), tens(dout.p, RAD_BF16, {1, H * HD}),
    };
    std::vector<RadParam> ps = { pint("M", 1), pf64("scale", 0.0625) };
    /* The paged op is split-KV: its scratch is sized by the row's hook from the static
     * max_seqs/max_ctx, so the test sizes and passes it the way the core does. */
    std::vector<RadParam> psp = { pint("M", 1), pf64("scale", 0.0625), pint("max_seqs", 1),
                                  pint("max_ctx", 8192), pint("r_dim", 192), pint("d_abs", 1856),
                                  pint("q_rope", 0), pint("q_abs", 0) };
    std::printf("data allocated\n");
    RadArgs a{};
    a.p = ps.data(); a.n_p = (int)ps.size(); a.world_size = 1;
    a.t = td.data(); a.n_t = (int)td.size();
    const int rc1 = dense->launch(&a, nullptr);
    std::printf("dense rc=%d\n", rc1);
    const auto got_d = dout.get();
    a.t = tp.data(); a.n_t = (int)tp.size();
    a.p = psp.data(); a.n_p = (int)psp.size();
    const int64_t scb = paged->scratch ? paged->scratch(&a) : 0;
    Device<uint8_t> dscratch(std::vector<uint8_t>((size_t)(scb > 0 ? scb : 0)));
    a.scratch = dscratch.p;
    a.scratch_bytes = scb;
    std::printf("paged scratch=%lld\n", (long long)scb);
    const int rc2 = paged->launch(&a, nullptr);
    std::printf("paged rc=%d\n", rc2);
    (void)hipDeviceSynchronize();
    const auto got_p = dout.get();
    double max_err = 0;
    for (size_t i = 0; i < got_d.size(); ++i) {
        const double e = std::fabs((double)rad_bf16_to_f32(got_d[i]) - rad_bf16_to_f32(got_p[i]));
        if (e > max_err) max_err = e;
    }
    const bool ok = rc1 == RAD_OK && rc2 == RAD_OK && max_err <= 1e-4;
    std::printf("solokv_ops_test dense=%d paged=%d max|diff|=%.3g %s\n",
                rc1, rc2, max_err, ok ? "PASS" : "FAIL");
    if (!writer) { std::fprintf(stderr, "solokv_write missing\n"); return 1; }
    auto wr16 = gen(RR, 0.3f), wa16 = gen(DA, 0.3f), wc = gen(5 * W, 0.2f);
    std::vector<float> wr(RR), wa(DA);
    for (int64_t i = 0; i < RR; ++i) wr[(size_t)i] = rad_bf16_to_f32(wr16[(size_t)i]);
    for (int64_t i = 0; i < DA; ++i) wa[(size_t)i] = rad_bf16_to_f32(wa16[(size_t)i]);
    Device<float> dsr(wr), dsa(wa);
    Device<uint16_t> dc(wc);
    std::vector<RadTensor> tw = {
        tens(dsr.p, RAD_F32, {1, RR}), tens(dsa.p, RAD_F32, {1, DA}),
        tens(dc.p, RAD_BF16, {5, W}),
    };
    std::vector<RadParam> pw = { pint("M", 1), pint("row0", 2) };
    RadArgs aw{};
    aw.t = tw.data(); aw.n_t = (int)tw.size(); aw.p = pw.data(); aw.n_p = (int)pw.size();
    aw.world_size = 1;
    const int rcw = writer->launch(&aw, nullptr);
    (void)hipDeviceSynchronize();
    const auto got_w = dc.get();
    bool wok = rcw == RAD_OK;
    for (int i = 0; i < RR && wok; ++i) wok = got_w[2 * W + i] == rad_f32_to_bf16(wr[i]);
    for (int i = 0; i < DA && wok; ++i) wok = got_w[2 * W + RR + i] == rad_f32_to_bf16(wa[i]);
    std::printf("solokv_write rc=%d %s\n", rcw, wok ? "PASS" : "FAIL");
    const RadKernelInfo* wp = pl.row("solokv_write_paged");
    if (!wp) { std::fprintf(stderr, "solokv_write_paged missing\n"); return 1; }
    const int64_t BL = 3, BSP = 4, M2 = 2;
    const uint8_t sentinel = 0x5a;
    auto wr2_16 = gen(M2 * RR, 0.3f), wa2_16 = gen(M2 * DA, 0.3f);
    std::vector<float> wr2(M2 * RR), wa2(M2 * DA);
    for (int64_t i = 0; i < M2 * RR; ++i) wr2[(size_t)i] = rad_bf16_to_f32(wr2_16[(size_t)i]);
    for (int64_t i = 0; i < M2 * DA; ++i) wa2[(size_t)i] = rad_bf16_to_f32(wa2_16[(size_t)i]);
    /* BF16-tier row bytes: [192 bf16 | 1856 bf16] = 4096 B (official SoloKVPagedLayout). */
    const size_t RB = (size_t)W * 2, OFF_A = (size_t)RR * 2;
    std::vector<uint8_t> kv0((size_t)BL * BSP * RB, sentinel);
    Device<float> dsr2(wr2), dsa2(wa2);
    Device<uint8_t> dkvw(kv0);
    std::vector<int32_t> slots = {5, 9};
    Device<int32_t> dsl(slots);
    std::vector<RadTensor> twp = {
        tens(dsr2.p, RAD_F32, {M2, RR}), tens(dsa2.p, RAD_F32, {M2, DA}),
        tens(dkvw.p, RAD_U8, {BL, 1, BSP, (int64_t)RB}), tens(dsl.p, RAD_I32, {M2}),
    };
    std::vector<RadParam> pwp = { pint("M", M2), pint("q_rope", 0), pint("q_abs", 0) };
    RadArgs awp{};
    awp.t = twp.data(); awp.n_t = (int)twp.size(); awp.p = pwp.data(); awp.n_p = (int)pwp.size();
    awp.world_size = 1;
    const int rcwp = wp->launch(&awp, nullptr);
    (void)hipDeviceSynchronize();
    const auto got_kv = dkvw.get();
    bool wpok = rcwp == RAD_OK;
    for (int d = 0; d < 2 && wpok; ++d) {
        const size_t base = ((size_t)(slots[d] / BSP) * BSP + (size_t)(slots[d] % BSP)) * RB;
        for (int i = 0; i < RR && wpok; ++i) {
            const uint16_t v = rad_f32_to_bf16(wr2[(size_t)d * RR + i]);
            wpok = got_kv[base + 2 * i] == (uint8_t)(v & 0xff) &&
                   got_kv[base + 2 * i + 1] == (uint8_t)(v >> 8);
        }
        for (int i = 0; i < DA && wpok; ++i) {
            const uint16_t v = rad_f32_to_bf16(wa2[(size_t)d * DA + i]);
            wpok = got_kv[base + OFF_A + 2 * i] == (uint8_t)(v & 0xff) &&
                   got_kv[base + OFF_A + 2 * i + 1] == (uint8_t)(v >> 8);
        }
    }
    // Rows the slots do not name must be untouched (slot 0, block 1 offset 0, block 2 offset 0).
    for (int slot : {0, 4, 8}) {
        const size_t base = ((size_t)(slot / BSP) * BSP + (size_t)(slot % BSP)) * RB;
        for (size_t i = 0; i < RB && wpok; ++i) wpok = got_kv[base + i] == sentinel;
    }
    std::printf("solokv_write_paged rc=%d %s\n", rcwp, wpok ? "PASS" : "FAIL");
    return ok && wok && wpok ? 0 : 1;
}
