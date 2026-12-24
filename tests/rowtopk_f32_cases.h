/* rowtopk_f32_cases.h -- the cases row_topk over f32 is held to, shared by the emulated kernels
 * (tests/r4d_emu/test_rowtopk.cpp) and the card (tests/rowtopk_ids_device_test.cpp).
 *
 * One row with R = 8 and `pairs` takes a kernel pair of its own (dsp8_s1 and dsp8_s2); every other
 * shape takes the general pair. Both must report ids[c] for column c when the call carries an `ids`
 * table (a shortlist head's token ids) and c + vocab_off when it does not (upstream #1596). */
#ifndef RAD_TEST_ROWTOPK_F32_CASES_H
#define RAD_TEST_ROWTOPK_F32_CASES_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace rowtopk_cases {

struct Case {
    int  M, N, R;
    bool ids, pairs;
    int  off;
    bool ties;
};

inline std::vector<Case> cases() {
    std::vector<Case> v;
    /* One row, R = 8, pairs: the single-row form, on both sides of a 1024-column chunk, at a
     * rank's half of a 49152-id shortlist and at the form's widest row. */
    for (int N : { 8, 9, 1000, 1024, 1025, 24576, 65536 })
        for (bool ids : { true, false })
            for (bool ties : { false, true }) v.push_back({ 1, N, 8, ids, true, ids ? 0 : 131072, ties });
    /* A table stands in place of the offset, whatever the offset is. */
    v.push_back({ 1, 1025, 8, true, true, 131072, false });
    /* The general form beside it: several rows, no pairs, another R, a row past the widest. */
    v.push_back({ 3, 1025, 8, true, true, 0, true });
    v.push_back({ 1, 1025, 8, true, false, 0, false });
    v.push_back({ 1, 1025, 4, true, true, 0, false });
    v.push_back({ 1, 65537, 8, true, true, 0, false });
    v.push_back({ 1, 5, 8, true, true, 0, false });
    return v;
}

struct Data {
    std::vector<float>   x;
    std::vector<int32_t> ids;
};

inline Data make(const Case& c, std::mt19937& rng) {
    Data d;
    d.x.resize((size_t)c.M * c.N);
    for (float& f : d.x)
        f = c.ties ? (float)(int)(rng() % 5) - 2.0f : std::ldexp((float)(int)(rng() % 2000001) - 1e6f, -12);
    /* Signed zeros tie, and the value reported keeps its own sign. */
    for (size_t i = 0; c.ties && i < d.x.size(); ++i)
        if (d.x[i] == 0.0f && (rng() & 1)) d.x[i] = -0.0f;
    /* Ascending token ids with gaps, as a shortlist is stored: never the column itself. */
    d.ids.resize((size_t)c.N);
    int32_t id = 100;
    for (int32_t& t : d.ids) t = (id += 1 + (int32_t)(rng() % 4));
    return d;
}

/* The R largest by a plain scan: ties to the lower column, unfilled slots -1 and -inf. */
inline void model(const Case& c, const Data& d, std::vector<int32_t>* oi, std::vector<float>* ov) {
    oi->assign((size_t)c.M * c.R, -1);
    ov->assign((size_t)c.M * c.R, -INFINITY);
    std::vector<char> used;
    for (int m = 0; m < c.M; ++m) {
        const float* const row = &d.x[(size_t)m * c.N];
        used.assign((size_t)c.N, 0);
        for (int r = 0; r < c.R && r < c.N; ++r) {
            int best = -1;
            for (int j = 0; j < c.N; ++j)
                if (!used[(size_t)j] && (best < 0 || row[j] > row[best])) best = j;
            used[(size_t)best] = 1;
            (*oi)[(size_t)m * c.R + r] = c.ids ? d.ids[(size_t)best] : best + c.off;
            (*ov)[(size_t)m * c.R + r] = row[best];
        }
    }
}

/* Whether the three outputs are the model's, bit for bit. Prints the first difference. */
inline bool same(const Case& c, const Data& d, int rc, const std::vector<int32_t>& oi,
                 const std::vector<float>& ov, const std::vector<float>& op) {
    std::vector<int32_t> wi;
    std::vector<float> wv;
    model(c, d, &wi, &wv);
    int bad = -1;
    for (int k = 0; rc == 0 && bad < 0 && k < c.M * c.R; ++k) {
        bool ok = oi[(size_t)k] == wi[(size_t)k] && !std::memcmp(&ov[(size_t)k], &wv[(size_t)k], 4);
        if (c.pairs)
            ok = ok && !std::memcmp(&op[2 * (size_t)k], &wi[(size_t)k], 4) &&
                 !std::memcmp(&op[2 * (size_t)k + 1], &wv[(size_t)k], 4);
        if (!ok) bad = k;
    }
    if (rc == 0 && bad < 0) return true;
    std::printf("FAIL row_topk f32 M=%d N=%d R=%d%s%s off=%d%s: ", c.M, c.N, c.R, c.ids ? " ids" : "",
                c.pairs ? " pairs" : "", c.off, c.ties ? " ties" : "");
    if (rc) std::printf("launch %d\n", rc);
    else std::printf("slot %d is id %d value %g, not id %d value %g\n", bad, oi[(size_t)bad],
                     ov[(size_t)bad], wi[(size_t)bad], wv[(size_t)bad]);
    return false;
}

}  /* namespace rowtopk_cases */

#endif
