/* Video sparse attention on the card: libr3d's h64 vsa_select and attn_vsa rows against
 * libref's launch of the same ops. The NABLA cases use head_dim 64, 1 x 8 x 8 tiles, with and
 * without the window and with a prefix. The selection is compared whole and exactly; the
 * attention over libref's selection is compared within a relative L2 of 1e-2. Pass libr3d.dll
 * and libref.dll; exits 77 with no card. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::tens;

struct Case {
    const char* name;
    int hd, bt, bh, bw, F, H, W, prefix, nh;
    double cdf, sparsity;   /* one of the two; the other negative */
    int sta[3];
};

/* Every operand of one case on the host: q, k and v at a fused projection's pitch, each tile's
 * q and k rows sharing a direction so the selection varies from tile to tile. */
struct Data {
    int R, width, pitch, P, V, N, kc;
    std::vector<uint16_t> qkv;
    std::vector<int32_t> segs, geom;
    std::vector<RadParam> sel_params, attn_params;
};

Data make(const Case& c) {
    Data d;
    d.R = c.prefix + c.F * c.H * c.W;
    d.width = c.nh * c.hd;
    d.pitch = 3 * d.width + 8;
    const int nb = (c.H + c.bh - 1) / c.bh, nc = (c.W + c.bw - 1) / c.bw;
    d.P = (c.prefix + 63) / 64;
    d.V = (c.F + c.bt - 1) / c.bt * nb * nc;
    d.N = d.P + d.V;
    d.kc = c.cdf > 0 ? d.V + 1 : (int)std::ceil((1.0 - c.sparsity) * d.V) + 1;
    std::mt19937 rng(17 + c.hd + c.F);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dir((size_t)d.N * d.width * 2);
    for (auto& x : dir) x = 1.5f * nd(rng);
    d.qkv.resize((size_t)d.R * d.pitch);
    for (int r = 0; r < d.R; ++r) {
        int tile = r / 64;
        if (r >= c.prefix) {
            const int v = r - c.prefix, t = v / (c.H * c.W), h = v / c.W % c.H, w = v % c.W;
            tile = d.P + (t / c.bt * nb + h / c.bh) * nc + w / c.bw;
        }
        for (int j = 0; j < 3 * d.width; ++j) {
            const float base = j < 2 * d.width ? dir[(size_t)tile * 2 * d.width + j] : 0.0f;
            d.qkv[(size_t)r * d.pitch + j] = rad_f32_to_bf16(base + nd(rng));
        }
    }
    d.segs = c.prefix ? std::vector<int32_t>{ 0, c.prefix, d.R } : std::vector<int32_t>{ 0, d.R };
    d.geom.assign(RAD_VGEOM_N, 1000);
    d.geom[RAD_VGEOM_LAT_FRAMES] = c.F;
    d.geom[RAD_VGEOM_LAT_H] = c.H;
    d.geom[RAD_VGEOM_LAT_W] = c.W;
    d.attn_params = { pint("M", d.R), pint("head_dim", c.hd), pint("tile_t", c.bt), pint("tile_h", c.bh),
                      pint("tile_w", c.bw), pint("patch", 1) };
    d.sel_params = d.attn_params;
    if (c.cdf > 0) {
        d.sel_params.push_back(pf64("cdf", c.cdf));
    } else {
        d.sel_params.push_back(pf64("sparsity", c.sparsity));
        d.attn_params.push_back(pf64("sparsity", c.sparsity));
    }
    if (c.sta[0]) {
        d.sel_params.push_back(pint("sta_t", c.sta[0]));
        d.sel_params.push_back(pint("sta_h", c.sta[1]));
        d.sel_params.push_back(pint("sta_w", c.sta[2]));
    }
    return d;
}

/* One launch of vsa_select (`attn` false) or attn_vsa over buffers at the case's layout. */
int launch(const Case& c, const Data& d, int (*fn)(const RadArgs*, RadStream), bool attn,
           const uint16_t* qkv, const int32_t* segs, const int32_t* geom, int32_t* sel,
           uint16_t* out, int out_pitch, void* scratch = nullptr, int64_t scratch_bytes = 0) {
    auto opd = [&](int part) {
        return tens((void*)(qkv + part * d.width), RAD_BF16, { d.R, d.width }, { d.pitch, 1 });
    };
    RadTensor t[12] = { opd(0), opd(1), attn ? opd(2) : RadTensor{},
                        tens((void*)segs, RAD_I32, { (int64_t)d.segs.size() }),
                        tens((void*)geom, RAD_I32, { RAD_VGEOM_N }),
                        tens(sel, RAD_I32, { c.nh, d.N + 1, d.kc }), {}, {},
                        attn ? tens(out, RAD_BF16, { d.R, d.width }, { out_pitch, 1 }) : RadTensor{},
                        {}, {}, {} };
    const std::vector<RadParam>& ps = attn ? d.attn_params : d.sel_params;
    RadArgs a{};
    a.t = t; a.n_t = attn ? 12 : 7;
    a.p = ps.data(); a.n_p = (int)ps.size();
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, nullptr);
}

int fails = 0;

void check(bool ok, const char* name, const char* what, double value = 0.0) {
    std::printf("  %s %s: %s %g\n", ok ? "ok  " : "FAIL", name, what, value);
    fails += !ok;
}

double rel_l2(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int rows, int width, int pitch) {
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < width; ++j) {
            const double x = rad_bf16_to_f32(a[(size_t)r * pitch + j]);
            const double y = rad_bf16_to_f32(b[(size_t)r * pitch + j]);
            num += (x - y) * (x - y);
            den += y * y;
        }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

void run(const Case& c, const KernelPlugin& r4d, const KernelPlugin& ref) {
    const Data d = make(c);
    const bool nabla = c.hd == 64;
    const RadKernelInfo* rs = ref.row("ref_vsa_select");
    const RadKernelInfo* ra = ref.row("ref_attn_vsa");
    const RadKernelInfo* ds = r4d.row(nabla ? "vsa_select_cdf_h64_bf16" : "vsa_select_h128_bf16");
    const RadKernelInfo* da = r4d.row(nabla ? "attn_vsa_h64_bf16" : "attn_vsa_h128_bf16");
    if (!rs || !ra || !ds || !da) { check(false, c.name, "rows present"); return; }
    auto scratch_fn = ds ? ds->scratch : nullptr;
    const int op = d.width + 24;
    std::vector<int32_t> sel_ref((size_t)c.nh * (d.N + 1) * d.kc, -7);
    std::vector<uint16_t> out_ref((size_t)d.R * op, 0x7fc0);
    check(launch(c, d, rs->launch, false, d.qkv.data(), d.segs.data(), d.geom.data(), sel_ref.data(),
                 nullptr, 0) == RAD_OK, c.name, "libref vsa_select");
    check(launch(c, d, ra->launch, true, d.qkv.data(), d.segs.data(), d.geom.data(), sel_ref.data(),
                 out_ref.data(), op) == RAD_OK, c.name, "libref attn_vsa");

    Device<uint16_t> dqkv(d.qkv), dout(std::vector<uint16_t>((size_t)d.R * op, 0x7fc0));
    Device<int32_t> dsegs(d.segs), dgeom(d.geom), dsel(std::vector<int32_t>(sel_ref.size(), -7));
    Device<int32_t> dsel_ref(sel_ref);
    RadArgs probe{};
    probe.p = d.sel_params.data(); probe.n_p = (int)d.sel_params.size();
    const int64_t sb = scratch_fn ? scratch_fn(&probe) : 0;
    void* scratch = nullptr;
    hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    check(launch(c, d, ds->launch, false, dqkv.p, dsegs.p, dgeom.p, dsel.p, nullptr, 0, scratch, sb) == RAD_OK,
          c.name, "r4d vsa_select");
    check(launch(c, d, da->launch, true, dqkv.p, dsegs.p, dgeom.p, dsel_ref.p, dout.p, op) == RAD_OK,
          c.name, "r4d attn_vsa");
    hipcheck(hipDeviceSynchronize(), "sync");
    (void)hipFree(scratch);
    const std::vector<int32_t> sel_dev = dsel.get();
    size_t diff = 0, kept = 0;
    for (size_t i = 0; i < sel_ref.size(); ++i) {
        diff += sel_ref[i] != sel_dev[i];
        kept += sel_ref[i] >= 0;
    }
    check(diff == 0, c.name, "selection entries that differ", (double)diff);
    std::printf("       %zu of %lld (head, query tile, video tile) pairs kept\n", kept,
                (long long)c.nh * d.V * d.V);
    const std::vector<uint16_t> out_dev = dout.get();
    const double attn_rel = rel_l2(out_dev, out_ref, d.R, d.width, op);
    check(attn_rel < 1e-2, c.name, "attention rel_l2", attn_rel);
    std::printf("selected rows: vsa_select_cdf_h64_bf16, attn_vsa_h64_bf16; "
                "head_dim=%d F=%d H=%d W=%d rows=%d heads=%d width=%d; "
                "selection exact, attention tolerance rel_l2<1e-2, worst=%.3g\n",
                c.hd, c.F, c.H, c.W, d.R, c.nh, d.width, attn_rel);
    bool gap = true;
    for (int r = 0; r < d.R; ++r)
        for (int j = d.width; j < op; ++j) gap &= out_dev[(size_t)r * op + j] == 0x7fc0;
    check(gap, c.name, "columns past the heads untouched");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s libr3d.dll libref.dll\n", argv[0]); return 2; }
    if (const int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;
        const Case cases[] = {
        { "NABLA cdf 0.8, window 11 x 7 x 7", 64, 1, 8, 8, 13, 32, 48, 0, 4, 0.8, -1, { 11, 7, 7 } },
        { "NABLA cdf 0.5, no window", 64, 1, 8, 8, 5, 32, 48, 0, 4, 0.5, -1, { 0, 0, 0 } },
        { "NABLA cdf 0.8, a prefix, edge tiles", 64, 1, 8, 8, 3, 20, 44, 130, 3, 0.8, -1, { 3, 1, 3 } },
    };
    for (const Case& c : cases) run(c, r4d, ref);
    std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "ok", fails);
    return fails ? 1 : 0;
}
