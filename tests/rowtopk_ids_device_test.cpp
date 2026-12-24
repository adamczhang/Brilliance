/* row_topk over f32 on the card: libgeneric's exported launcher against a plain scan, bit for bit,
 * with and without an `ids` table (upstream #1596). The cases: tests/rowtopk_f32_cases.h.
 * Pass the path of libgeneric. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"
#include "rowtopk_f32_cases.h"

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::tens;

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s libgeneric\n", argv[0]); return 77; }
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin plug;
    if (!plug.open_raw(argv[1])) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    auto fn = plug.sym<int (*)(const RadArgs*, RadStream)>("gen_rad_rowtopk_f32");
    auto size = plug.sym<int64_t (*)(const RadArgs*)>("gen_rad_rowtopk_f32_scratch");
    if (!fn || !size) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    std::mt19937 rng(1596);
    int fails = 0, n = 0;
    for (const rowtopk_cases::Case& c : rowtopk_cases::cases()) {
        const rowtopk_cases::Data d = rowtopk_cases::make(c, rng);
        const size_t k = (size_t)c.M * c.R;
        Device<float> x(d.x), ov(std::vector<float>(k, -7.25f)), op(std::vector<float>(2 * k, -7.25f));
        Device<int32_t> ids(d.ids), oi(std::vector<int32_t>(k, -77));
        RadTensor t[5] = { tens(x.p, RAD_F32, { c.M, c.N }), tens(oi.p, RAD_I32, { c.M, c.R }),
                           tens(ov.p, RAD_F32, { c.M, c.R }),
                           c.pairs ? tens(op.p, RAD_F32, { c.M, c.R, 2 }) : RadTensor{},
                           c.ids ? tens(ids.p, RAD_I32, { c.N }) : RadTensor{} };
        RadParam p[5] = { pint("M", c.M), pint("N", c.N), pint("R", c.R), pint("vocab_off", c.off),
                          pstr("dtype", "f32") };
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 5;
        const int64_t need = size(&a);
        Device<unsigned long long> scratch(std::vector<unsigned long long>(need > 0 ? (size_t)need / 8 + 1 : 1));
        a.scratch = scratch.p;
        a.scratch_bytes = need;
        const int rc = need < 0 ? (int)need : fn(&a, nullptr);
        hipcheck(hipDeviceSynchronize());
        ++n;
        fails += !rowtopk_cases::same(c, d, rc, oi.get(), ov.get(), op.get());
    }
    std::printf("row_topk f32 on the card: %d cases, %d failure(s)\n", n, fails);
    return fails != 0;
}
