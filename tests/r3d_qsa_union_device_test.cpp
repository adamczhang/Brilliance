/* QSA union prefill on the RX 7900 XT: the same QSA selections at a selection pitch
 * of 513 (the R3D g8 union form) and 600 (the independent per-row form), for overlapping
 * selections and disjoint/unrelated rows, sharp queries at causal/partial-page boundaries.
 * Both forms are R3D rows; no gfx12 instruction is involved. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "device_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::tens;

static RadParam PI(const char* k, int64_t v) { return pint(k, v); }
static RadParam PS(const char* k, const char* v) { return pstr(k, v); }

static uint32_t st_mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
static float h_bf16(uint16_t h) { return rad_bf16_to_f32(h); }
static uint16_t h_to_bf16(float f) { return rad_f32_to_bf16(f); }
static uint16_t st_rand_bf16(uint32_t i) {
    const uint32_t x = st_mix32(i);
    return h_to_bf16(((x & 0x00ffffffu) / 16777215.0f) * 2.0f - 1.0f);
}

static std::vector<void*> g_alloc;
static void* dalloc(size_t bytes) {
    void* p = nullptr; hipcheck(hipMalloc(&p, bytes), "malloc"); g_alloc.push_back(p); return p;
}
static void dfree_all() { for (void* p : g_alloc) (void)hipFree(p); g_alloc.clear(); }
template <class T> static void* dput(const std::vector<T>& v) {
    void* p = dalloc(v.size() * sizeof(T) + 1);
    if (!v.empty()) hipcheck(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "h2d");
    return p;
}
static void st_memcpy(void* d, const void* s, size_t n, hipMemcpyKind k) {
    hipcheck(hipMemcpy(d, s, n, k), "memcpy");
}
static RadTensor T(void* data, uint32_t dt, std::initializer_list<int64_t> shape,
                   std::initializer_list<int64_t> stride = {}) {
    return tens(data, dt, shape, stride);
}
static RadTensor TI32(std::initializer_list<int64_t> shape, const std::vector<int32_t>& v) {
    return tens(dput(v), RAD_I32, shape);
}
static RadArgs make_args(std::vector<RadTensor>& ts, std::vector<RadParam>& ps) {
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size();
    a.world_size = 1;
    return a;
}
struct UselOut { std::vector<uint8_t> o, q; std::vector<float> s; int rc = 0; };
struct UselWork {
    int64_t NR = 0, W = 513, pages = 0;
    std::vector<int32_t> table, used;       /* [NR, W] page ids, -1 padded; [NR] keys */
    std::vector<int32_t> page;              /* block -> page id */
};
static UselWork usel_work(int64_t NR, int64_t ctx, int kind, uint32_t scramble, int64_t grp = 16) {
    const int64_t W = 513, topk = 512, bs = 4;
    UselWork w;
    w.NR = NR; w.W = W;
    const int64_t own2 = grp > 16 ? std::min<int64_t>(grp, topk) : 40;   /* kind 2: pages a row */
    const int64_t nblk = kind == 2 ? NR * own2 : (ctx + bs - 1) / bs;
    w.pages = nblk + 5;
    w.page.resize((size_t)w.pages);
    for (int64_t b = 0; b < w.pages; ++b) w.page[(size_t)b] = (int32_t)b;
    uint32_t st = 0x51f15e5du ^ scramble;
    for (int64_t b = w.pages - 1; b > 0; --b) {
        st = st * 1664525u + 1013904223u;
        std::swap(w.page[(size_t)b], w.page[(size_t)((st >> 8) % (uint32_t)(b + 1))]);
    }
    w.table.assign((size_t)(NR * W), -1);
    w.used.assign((size_t)NR, 0);
    auto h01 = [](uint32_t a, uint32_t b) {
        return (float)(st_mix32(a * 0x9e3779b1u + st_mix32(b + 0x7f4a7c15u)) >> 8) / 16777216.0f;
    };
    std::vector<std::pair<float, int32_t>> sc;
    for (int64_t i = 0; i < NR; ++i) {
        int32_t* row = &w.table[(size_t)(i * W)];
        if (kind == 2) {
            for (int64_t j = 0; j < own2; ++j) row[j] = w.page[(size_t)(i * own2 + j)];
            w.used[(size_t)i] = (int32_t)(own2 * bs - ((i / 16) % 2 ? i % 4 : 0));
            continue;
        }
        const int64_t is = kind == 1 ? i - i % grp : i;      /* the row whose list this one takes */
        if (kind == 0 && (i == 5 || i == NR - 3)) continue;   /* padded */
        const int64_t p = ctx - NR + is, own = (p + 1) / bs;
        int64_t n = 0;
        if (own <= topk) {
            for (int64_t b = 0; b < own; ++b) row[n++] = w.page[(size_t)b];
        } else {
            sc.clear();
            const uint32_t ep = (uint32_t)(is / 24);
            const float fr = (float)(is % 24) / 24.0f;
            for (int64_t b = 0; b < own; ++b) {
                const float drift = (1.0f - fr) * h01((uint32_t)b, 2 + ep) + fr * h01((uint32_t)b, 3 + ep);
                const float near = own - b <= 48 ? 4.0f : 0.0f;
                sc.push_back({ h01((uint32_t)b, 1) + 0.9f * drift + 0.12f * h01((uint32_t)b, 1000 + (uint32_t)is) + near,
                               (int32_t)b });
            }
            std::nth_element(sc.begin(), sc.begin() + topk, sc.end(),
                             [](const auto& x, const auto& y) { return x.first > y.first; });
            std::vector<int32_t> blk;
            for (int64_t k = 0; k < topk; ++k) blk.push_back(sc[(size_t)k].second);
            std::sort(blk.begin(), blk.end());
            for (int32_t b : blk) row[n++] = w.page[(size_t)b];
        }
        int32_t used = (int32_t)(n * bs);
        const bool whole = kind == 1 && (is / grp) % 2 == 0;
        if ((p + 1) % bs != 0 && !whole) { row[n] = w.page[(size_t)own]; used += (int32_t)(p % bs) + 1; }
        w.used[(size_t)i] = used;
    }
    return w;
}
struct RowCase { const char* rn; bool i8; bool i4r; bool i6r; };
static int run_row(const KernelPlugin& pl, const RowCase& row) {
    const RadKernelInfo* r = pl.row(row.rn);
    if (!r) { std::printf("FAIL %s: row absent\n", row.rn); return 1; }
    const int64_t nq = 16, nkv = 2, hd = 256, bs = 4;
    const bool i8 = row.i8;
    const bool i4r = row.i4r;
    const bool i6r = row.i6r;
    const bool rot = i4r || i6r;
    const bool bytes = i8 || rot;
    const int64_t rowb = i6r ? (hd * 3) / 2 + 4 : i4r ? hd + 4 : i8 ? 2 * hd + 4 : 4 * hd;
    std::printf("selected row: %s; shape head_dim=%lld q_heads=%lld kv_heads=%lld "
                "block_size=%lld rows=64,300 selection_pitch=513(union)/600(per-row); "
                "tolerance rel<=2e-2, int8 codes within 1\n", row.rn, (long long)hd,
                (long long)nq, (long long)nkv, (long long)bs);
    int failures = 0;
    for (const int64_t NR : {64, 300}) {
        // Kind 0 walks consecutive positions. At 3000 the last page is full;
        // with 300 rows the last group sees that page both partial and full.
        // At 64 rows the last group contains just one query.
        for (const auto& [kind, ctx] : {std::pair{0, 3000}, {1, 3000}, {2, 3000},
                                       {0, 3001}, {0, 3002}, {0, 3003}}) {
            const UselWork w = usel_work(NR, ctx, kind, (uint32_t)NR);
            std::vector<uint8_t> kv((size_t)(w.pages * nkv * bs * rowb));
            for (size_t i = 0; i < kv.size(); i += (bytes ? 1 : 2)) {
                const uint32_t x = st_mix32((uint32_t)i ^ 0x2468ace1u);
                if (bytes) kv[i] = (uint8_t)(((int)(x % 255u) - 127) & 0xff);
                else {
                    const uint16_t b = h_to_bf16((((float)(x & 0xffffffu) / 16777215.0f) * 2.0f - 1.0f) * 1.5f);
                    std::memcpy(&kv[i], &b, 2);
                }
            }
            auto rowp = [&](int64_t page, int64_t h, int64_t t) {
                return &kv[(size_t)(((page * nkv + h) * bs + t) * rowb)];
            };
            if (bytes) for (int64_t pg = 0; pg < w.pages; ++pg)
                for (int64_t h = 0; h < nkv; ++h) for (int64_t t = 0; t < bs; ++t) {
                    const _Float16 ks = (_Float16)(0.012f), vs = (_Float16)(0.01f);
                    std::memcpy(rowp(pg, h, t) + rowb - 4, &ks, 2);
                    std::memcpy(rowp(pg, h, t) + rowb - 2, &vs, 2);
                }
            // Only the physical tail beyond the last query is unwritten. Poison
            // V alone, using one head each for quiet NaN and positive infinity.
            if (ctx % bs) {
                const int32_t pg = w.page[ctx / bs];
                for (int64_t h = 0; h < nkv; ++h) {
                    const uint16_t poison = bytes ? (h ? 0x7c00 : 0x7e00) : (h ? 0x7f80 : 0x7fc0);
                    for (int64_t t = ctx % bs; t < bs; ++t) {
                        uint8_t* rp = rowp(pg, h, t);
                        for (int64_t off = bytes ? rowb - 2 : 2 * hd; off < rowb; off += 2)
                            std::memcpy(rp + off, &poison, 2);
                    }
                }
            }
            auto kf = [&](int64_t page, int64_t h, int64_t t, int64_t e) -> float {
                const uint8_t* rp = rowp(page, h, t);
                if (i8) { _Float16 sc; std::memcpy(&sc, rp + 2 * hd, 2); return (float)(int8_t)rp[e] * (float)sc; }
                uint16_t b; std::memcpy(&b, rp + 2 * e, 2); return h_bf16(b);
            };
            for (int outside = 0; outside < 2; ++outside) {
                std::vector<uint16_t> hq((size_t)(NR * nq * hd), 0);
                std::vector<uint16_t> hqg((size_t)(NR * nq * 2 * hd));
                std::vector<int32_t> tpage((size_t)(NR * nq), -1);
                std::vector<int32_t> tslot((size_t)(NR * nq), -1);
                std::vector<int32_t> tpart((size_t)(NR * nq), -1);
                std::vector<int32_t> tused((size_t)(NR * nq), -1);
                for (size_t i = 0; i < hqg.size(); ++i) hqg[i] = st_rand_bf16((uint32_t)i ^ 0x13579bdfu);
                for (int64_t rw = 0; rw < NR; ++rw) {
                    const int32_t used = w.used[(size_t)rw];
                    const int64_t n = (used + 3) / 4, last = used - 4 * (n - 1);
                    const int32_t* tb = &w.table[(size_t)(rw * w.W)];
                    for (int64_t h = 0; h < nq; ++h) {
                        const uint32_t rnd = st_mix32((uint32_t)(rw * nq + h) ^ 0x5eed1234u);
                        int64_t page = -1, slot = 0;
                        if (used > 0 && !outside) {
                            const int64_t k = (h % 3 == 0) ? used - 1 : (int64_t)(rnd % (uint32_t)used);
                            page = tb[k / 4]; slot = k % 4;
                        } else if (used > 0) {
                            if (h % 2 == 0 && last < 4) { page = tb[n - 1]; slot = last; }
                            else {
                                const int64_t mate = (rw ^ 1) < NR ? (rw ^ 1) : rw;
                                const int64_t nm = (w.used[(size_t)mate] + 3) / 4;
                                for (int64_t j = (int64_t)(rnd % 97u); j < nm && page < 0; ++j) {
                                    const int32_t cand = w.table[(size_t)(mate * w.W + j)];
                                    if (std::find(tb, tb + n, cand) == tb + n) page = cand;
                                }
                                slot = (int64_t)(rnd >> 8) % 4;
                            }
                        }
                        if (rot) page = -1;   /* the rotated query is not built from model-basis K */
                        for (int64_t e = 0; e < hd; ++e)
                            hq[(size_t)((rw * nq + h) * hd + e)] =
                                page < 0 ? st_rand_bf16((uint32_t)((rw * nq + h) * hd + e))
                                         : h_to_bf16(kf(page, h / (nq / nkv), slot, e) * 3.3f);
                        tpage[(size_t)(rw * nq + h)] = page;
                        tslot[(size_t)(rw * nq + h)] = slot;
                        tpart[(size_t)(rw * nq + h)] = (outside && h % 2 == 0 && last < 4) ? 1 : 0;
                        tused[(size_t)(rw * nq + h)] = used;
                    }
                }
                UselOut out[2];
                for (int form = 0; form < 2; ++form) {
                    const int64_t W = form ? 600 : w.W;
                    std::vector<int32_t> tab((size_t)(NR * W), -1);
                    for (int64_t rw = 0; rw < NR; ++rw)
                        std::copy(&w.table[(size_t)(rw * w.W)], &w.table[(size_t)(rw * w.W)] + w.W,
                                  &tab[(size_t)(rw * W)]);
                    const size_t ob = (size_t)(NR * nq * hd) * 2, q8b = (size_t)(NR * nq * hd);
                    const size_t sb = (size_t)(NR * nq * (hd / 128)) * 4;
                    void* d_q = dput(hq), *d_qg = dput(hqg), *d_c = dput(kv), *d_o = dalloc(ob);
                    void* d_q8 = dalloc(q8b), *d_s = dalloc(sb);
                    RadTensor gate = T((uint8_t*)d_qg + hd * 2, RAD_BF16, {NR, nq, hd});
                    gate.stride[0] = nq * 2 * hd; gate.stride[1] = 2 * hd;
                    std::vector<RadTensor> ts = {
                        T(d_q, RAD_BF16, {NR, nq, hd}),
                        i6r ? T(d_c, RAD_I6R, {w.pages, nkv, bs, rowb})
                            : i4r ? T(d_c, RAD_I4R, {w.pages, nkv, bs, rowb})
                                  : i8 ? T(d_c, RAD_I8, {w.pages, nkv, bs, rowb})
                                       : T(d_c, RAD_BF16, {w.pages, nkv, bs, 2 * hd}),
                        TI32({NR, W}, tab), TI32({NR}, w.used), RadTensor{}, RadTensor{}, RadTensor{},
                        T(d_o, RAD_BF16, {NR, nq * hd}), gate,
                        T(d_q8, RAD_I8, {NR, nq * hd}), T(d_s, RAD_F32, {NR, nq * hd / 128})};
                    std::vector<RadParam> ps = {PI("q_len", 1), PI("head_dim", hd), PI("gqa", nq / nkv),
                        PI("block_size", bs), PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                        PS("kv_dtype", i6r ? "i6r" : i4r ? "i4r" : i8 ? "i8" : "bf16"), PI("n_head", nq), PI("max_seqs", NR),
                        PI("max_ctx", W * bs), PI("group", 128), PS("act", "sigmoid")};
                    RadArgs a = make_args(ts, ps);
                    if (r->scratch) {
                        const int64_t need = r->scratch(&a);
                        if (need > 0) {
                            a.scratch = dalloc((size_t)need); a.scratch_bytes = need;
                            const std::vector<uint8_t> ones((size_t)need, 0xff);
                            st_memcpy(a.scratch, ones.data(), (size_t)need, hipMemcpyHostToDevice);
                        }
                    }
                    out[form].rc = r->launch(&a, nullptr);
                    hipcheck(hipDeviceSynchronize(), "QSA union comparison");
                    if (out[form].rc != RAD_OK) {
                        std::fprintf(stderr, "FAIL %s pitch %lld launch rc=%d\n",
                                     row.rn, (long long)W, out[form].rc);
                        dfree_all();
                        return 1;
                    }
                    // The plan follows one split of partials. If both launches silently
                    // used per-row attention, the first page would still be the sentinel.
                    if (!form) {
                        const size_t off = (NR * nq * (hd * 2 + 8) + 255) & ~size_t(255);
                        int first = -1;
                        if (a.scratch && a.scratch_bytes >= (int64_t)(off + sizeof(first)))
                            st_memcpy(&first, (uint8_t*)a.scratch + off, sizeof(first), hipMemcpyDeviceToHost);
                        if (first != w.table[0]) {
                            std::fprintf(stderr, "FAIL %s union plan not observed\n", row.rn);
                            dfree_all();
                            return 1;
                        }
                    }
                    out[form].o.resize(ob); out[form].q.resize(q8b);
                    st_memcpy(out[form].o.data(), d_o, ob, hipMemcpyDeviceToHost);
                    st_memcpy(out[form].q.data(), d_q8, q8b, hipMemcpyDeviceToHost);
                    out[form].s.resize(sb / sizeof(float));
                    st_memcpy(out[form].s.data(), d_s, sb, hipMemcpyDeviceToHost);
                    dfree_all();
                    for (float scale : out[form].s) {
                        if (!std::isfinite(scale) || scale <= 0) {
                            std::fprintf(stderr, "FAIL %s ctx=%d pitch=%lld invalid output scale\n",
                                         row.rn, ctx, (long long)W);
                            return 1;
                        }
                    }
                }
                double worst = 0.0; int64_t qdiff = 0, live = 0; int printed = 0;
                if (out[0].rc == RAD_OK && out[1].rc == RAD_OK) {
                    for (int64_t rh = 0; rh < NR * nq; ++rh) {
                        float top = 0, dm = 0;
                        for (int64_t e = 0; e < hd; ++e) {
                            uint16_t ua, ub;
                            std::memcpy(&ua, &out[0].o[(size_t)((rh * hd + e) * 2)], 2);
                            std::memcpy(&ub, &out[1].o[(size_t)((rh * hd + e) * 2)], 2);
                            const float fa = h_bf16(ua), fb = h_bf16(ub);
                            if (!std::isfinite(fa) || !std::isfinite(fb)) {
                                std::fprintf(stderr, "FAIL %s ctx=%d row=%lld h=%lld non-finite output\n",
                                             row.rn, ctx, (long long)(rh / nq), (long long)(rh % nq));
                                return 1;
                            }
                            top = std::max(top, std::max(std::fabs(fa), std::fabs(fb)));
                            dm = std::max(dm, std::fabs(fa - fb));
                            live += ua != 0;
                        }
                        if (top > 0) {
                            const double rel = (double)dm / (double)top;
                            worst = std::max(worst, rel);
                            if (rel > 2e-2 && printed < 8) {
                                std::printf("      bad row=%lld h=%lld rel=%.3g target_page=%d slot=%d partial=%d used=%d\n",
                                            (long long)(rh / nq), (long long)(rh % nq), rel,
                                            tpage[(size_t)rh], tslot[(size_t)rh],
                                            tpart[(size_t)rh], tused[(size_t)rh]);
                                ++printed;
                            }
                        }
                    }
                    for (size_t i = 0; i < out[0].q.size(); ++i) {
                        const int d = (int)(int8_t)out[0].q[i] - (int)(int8_t)out[1].q[i];
                        qdiff += d > 1 || d < -1;
                    }
                }
                const bool ok = out[0].rc == RAD_OK && out[1].rc == RAD_OK && worst < 2e-2 &&
                                qdiff == 0 && live > 0;
                std::printf("  %s  %s kind=%d ctx=%d NR=%lld outside=%d worst_rel=%.3g qdiff=%lld live=%lld rc=%d/%d\n",
                            ok ? "ok  " : "FAIL", row.rn, kind, ctx, (long long)NR, outside, worst,
                            (long long)qdiff, (long long)live, out[0].rc, out[1].rc);
                if (!ok) ++failures;
            }
        }
    }
    std::printf("  %s: %d failure(s) (union pitch 513 vs per-row pitch 600; tolerance rel<=2e-2, int8 codes within 1)\n",
                row.rn, failures);
    return failures;
}

int run_qsa_score_test(const KernelPlugin& r3d) {
    const auto* r = r3d.row("qsa_score_bf16");
    if (!r || !r->launch) {
        std::fprintf(stderr, "FAIL qsa_score_bf16: row missing\n");
        return 1;
    }
    int failures = 0;
    const int heads_list[] = {1, 2, 4};
    const int m_list[] = {1, 4, 16, 23};
    for (int heads : heads_list) {
        for (int M : m_list) {
            const int n = 128, nb = 97, pages = 120;
            const int nseq = M >= 4 ? 2 : 1;
            const int q_ld = heads * n, bk_ld = (M == 23 ? n + 2 : n), bt_ld = nb, out_ld = nb;
            std::vector<int32_t> cu(nseq + 1, 0);
            if (nseq == 1) { cu[1] = M; }
            else { cu[1] = M / 3 + 1; cu[2] = M; }
            std::vector<int32_t> nc(nseq);
            nc[0] = 71;
            if (nseq > 1) nc[1] = 89;
            std::vector<int32_t> bt((size_t)(nseq * bt_ld), -1);
            for (int s = 0; s < nseq; ++s) {
                for (int b = 0; b < nc[s]; ++b) {
                    const uint32_t h = st_mix32((uint32_t)(s * 1009 + b * 37 + heads * 7 + M));
                    bt[(size_t)(s * bt_ld + b)] = (b % 19 == 7) ? -1 : (int32_t)(h % (uint32_t)pages);
                }
            }
            std::vector<uint16_t> hq((size_t)(M * q_ld));
            std::vector<uint16_t> hbk((size_t)(pages * bk_ld), 0);
            for (size_t i = 0; i < hq.size(); ++i)
                hq[i] = st_rand_bf16((uint32_t)i ^ (uint32_t)(heads * 0x9e3779b1u + M));
            for (int p = 0; p < pages; ++p)
                for (int e = 0; e < n; ++e)
                    hbk[(size_t)(p * bk_ld + e)] = st_rand_bf16((uint32_t)(p * 131 + e) ^ 0x51a7c3d5u);
            std::vector<float> hout((size_t)(M * out_ld), -1234.0f);
            void* d_q = dput(hq);
            void* d_bk = dput(hbk);
            void* d_out = dput(hout);
            RadTensor t_bk = T(d_bk, RAD_BF16, {pages, n});
            t_bk.stride[0] = bk_ld;
            std::vector<RadTensor> ts = {
                T(d_q, RAD_BF16, {M, q_ld}),
                t_bk,
                TI32({nseq, bt_ld}, bt),
                TI32({nseq + 1}, cu),
                TI32({nseq}, nc),
                T(d_out, RAD_F32, {M, out_ld}),
            };
            std::vector<RadParam> ps = {
                PI("M", M), PI("n", n), PI("heads", heads), PI("blocks", nb),
                PI("seqs", nseq), PS("dtype", "bf16"), PI("ratio", 4),
            };
            RadArgs a = make_args(ts, ps);
            const int rc = r->launch(&a, nullptr);
            hipcheck(hipDeviceSynchronize(), "qsa_score_bf16");
            st_memcpy(hout.data(), d_out, hout.size() * sizeof(float), hipMemcpyDeviceToHost);
            dfree_all();
            if (rc != RAD_OK) {
                std::fprintf(stderr, "FAIL qsa_score_bf16 H=%d M=%d rc=%d\n", heads, M, rc);
                ++failures;
                continue;
            }
            const float inv = 1.0f / std::sqrt((float)n);
            double max_err = 0.0;
            int bad = 0;
            for (int s = 0; s < nseq; ++s) {
                for (int m = cu[s]; m < cu[s + 1]; ++m) {
                    for (int b = 0; b < nc[s]; ++b) {
                        const int pg = bt[(size_t)(s * bt_ld + b)];
                        const float got = hout[(size_t)(m * out_ld + b)];
                        if (pg < 0) {
                            if (!(std::isinf(got) && got < 0.0f)) ++bad;
                            continue;
                        }
                        double sum = 0.0;
                        for (int h = 0; h < heads; ++h) {
                            double dot = 0.0;
                            for (int e = 0; e < n; ++e)
                                dot += (double)h_bf16(hq[(size_t)(m * q_ld + h * n + e)]) *
                                       (double)h_bf16(hbk[(size_t)(pg * bk_ld + e)]);
                            if (dot > 0.0) sum += dot;
                        }
                        const double ref = sum * (double)inv;
                        const double err = std::fabs((double)got - ref);
                        max_err = std::max(max_err, err);
                        if (!std::isfinite(got) || err > 1e-3 * (1.0 + std::fabs(ref))) ++bad;
                    }
                }
            }
            std::printf("  %s  qsa_score_bf16 H=%d M=%d bk_ld=%d max_err=%.3g bad=%d\n",
                        bad == 0 ? "ok  " : "FAIL", heads, M, bk_ld, max_err, bad);
            if (bad) ++failures;
        }
    }
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s libr3d.dll libref.dll|--catalogue-only\n", argv[0]); return 2; }
    const bool catalogue = !std::strcmp(argv[2], "--catalogue-only");
    if (!catalogue) {
        if (const int skip = rad_devtest::require_hip_device(argv[1])) return skip;
#ifdef _WIN32
        // The Windows RDNA3 build ships only the gfx1100 code object.
        hipDeviceProp_t device{};
        hipcheck(hipGetDeviceProperties(&device, 0), "device properties");
        if (std::strncmp(device.gcnArchName, "gfx1100", 7) != 0) {
            std::printf("card %s is not gfx1100: skipped\n", device.gcnArchName);
            return 77;
        }
#endif
    }
    KernelPlugin r3d;
    if (!r3d.open(argv[1], false)) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    const RowCase rows[] = {
        {"attn_decode_ghq_h256_gqa8_bs4_bf16kv", false, false, false},
        {"attn_decode_ghq_h256_gqa8_bs4_i8", true, false, false},
        {"attn_decode_ghq_h256_gqa8_bs4_i4r", false, true, false},
        {"attn_decode_ghq_h256_gqa8_bs4_i6r", false, false, true},
    };
    // Exercise the real DLL's declaration-only scratch hooks even on hosts without gfx11.
    for (const char* name : {"attn_kv_sink_h256", "vsa_select_cdf_h64_bf16",
                             "attn_vsa_h64_bf16", "attn_dense_rope_h64_bf16"}) {
        if (!r3d.row(name)) { std::fprintf(stderr, "missing %s\n", name); return 1; }
    }
    for (const int n : {63, 64, 300}) {
        std::vector<RadParam> ps = {PI("n_head", 16), PI("gqa", 8), PI("max_seqs", n),
                                    PI("q_len", 1), PI("max_ctx", 2052), PI("block_size", 4)};
        RadArgs a{};
        a.p = ps.data();
        a.n_p = (int)ps.size();
        const auto bytes = [&](const char* name) -> int64_t {
            const auto* r = r3d.row(name);
            return r && r->scratch ? r->scratch(&a) : -1;
        };
        const int64_t base = bytes("attn_decode_h256_gqa8_bs4_bf16kv");
        const int64_t groups = (n + 6) / 7;
        const int64_t plan = ((n * 16 * 520 + 255) & ~255) +
                             4 * (groups * (2 * 7 * 520 + 2) + 1 + n);
        if (base <= 0 || (n >= 64 && base >= plan)) return 1;
        for (const auto& row : rows) {
            if (bytes(row.rn) != (n < 64 ? base : plan)) {
                std::fprintf(stderr, "FAIL %s scratch at %d rows\n", row.rn, n);
                return 1;
            }
        }
    }
    if (catalogue) return 0;
    int failures = 0;
    for (const RowCase& row : rows) failures += run_row(r3d, row);
    failures += run_qsa_score_test(r3d);
    return failures ? 1 : 0;
}
