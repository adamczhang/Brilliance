/* tests/r4d_emu: row_topk over f32 (gen_rowtopk_bf16.hip) on the host SIMT emulator, against a plain
 * scan bit for bit. The cases and what they are for: tests/rowtopk_f32_cases.h. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "gen_plugin.h"
#include "../rowtopk_f32_cases.h"

static RadTensor tensor(void* p, uint32_t dtype, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dtype;
    for (int64_t d : shape) t.shape[t.rank++] = d;
    int64_t acc = 1;
    for (int i = (int)t.rank - 1; i >= 0; --i) { t.stride[i] = acc; acc *= t.shape[i]; }
    return t;
}

int main() {
    std::mt19937 rng(1596);
    int fails = 0, n = 0;
    for (const rowtopk_cases::Case& c : rowtopk_cases::cases()) {
        rowtopk_cases::Data d = rowtopk_cases::make(c, rng);
        const size_t k = (size_t)c.M * c.R;
        std::vector<int32_t> oi(k, -77);
        std::vector<float> ov(k, -7.25f), op(2 * k, -7.25f);
        RadTensor t[5]{};
        t[0] = tensor(d.x.data(), RAD_F32, { c.M, c.N });
        t[1] = tensor(oi.data(), RAD_I32, { c.M, c.R });
        t[2] = tensor(ov.data(), RAD_F32, { c.M, c.R });
        if (c.pairs) t[3] = tensor(op.data(), RAD_F32, { c.M, c.R, 2 });
        if (c.ids) t[4] = tensor(d.ids.data(), RAD_I32, { c.N });
        RadParam p[5]{};
        p[0] = { "M", RAD_P_INT, c.M };
        p[1] = { "N", RAD_P_INT, c.N };
        p[2] = { "R", RAD_P_INT, c.R };
        p[3] = { "vocab_off", RAD_P_INT, c.off };
        p[4].key = "dtype";
        p[4].kind = RAD_P_STR;
        p[4].sval = "f32";
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 5;
        const int64_t need = gen_rad_rowtopk_f32_scratch(&a);
        std::vector<unsigned long long> scratch(need > 0 ? (size_t)need / 8 + 1 : 1);
        a.scratch = scratch.data();
        a.scratch_bytes = need;
        const int rc = need < 0 ? (int)need : gen_rad_rowtopk_f32(&a, nullptr);
        ++n;
        fails += !rowtopk_cases::same(c, d, rc, oi, ov, op);
    }
    std::printf("row_topk f32: %d cases, %d failure(s)\n", n, fails);
    return fails != 0;
}
