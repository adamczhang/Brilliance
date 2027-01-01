#include "solokv_weights.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <limits>

namespace solokv {
namespace {
struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};

bool find_tensor(const std::string& h, const char* name, Tensor& t, std::string& err) {
    t = Tensor{};
    const std::string key = std::string("\"") + name + "\"";
    size_t p = h.find(key);
    if (p == std::string::npos) { err = std::string("missing tensor ") + name; return false; }
    p = h.find('{', p + key.size());
    if (p == std::string::npos) { err = std::string("bad tensor ") + name; return false; }
    const size_t q = h.find("\"dtype\"", p);
    if (q == std::string::npos) { err = std::string("no dtype ") + name; return false; }
    const size_t d0 = h.find('"', q + 7);
    const size_t d1 = d0 == std::string::npos ? d0 : h.find('"', d0 + 1);
    if (d0 == std::string::npos || d1 == std::string::npos) { err = std::string("bad dtype ") + name; return false; }
    t.dtype = h.substr(d0 + 1, d1 - d0 - 1);
    const size_t sp = h.find("\"shape\"", p);
    if (sp == std::string::npos) { err = std::string("no shape ") + name; return false; }
    size_t s = h.find('[', sp), e = s == std::string::npos ? s : h.find(']', s);
    if (s == std::string::npos || e == std::string::npos) { err = std::string("bad shape ") + name; return false; }
    size_t i = s + 1;
    while (i < e) {
        while (i < e && (h[i] == ' ' || h[i] == ',' || h[i] == '\n' || h[i] == '\r' || h[i] == '\t')) ++i;
        if (i >= e) break;
        char* endp = nullptr;
        const long long v = std::strtoll(h.c_str() + i, &endp, 10);
        if (endp == h.c_str() + i) { err = std::string("bad shape number ") + name; return false; }
        t.shape.push_back((int64_t)v);
        i = (size_t)(endp - h.c_str());
    }
    const size_t op = h.find("\"data_offsets\"", p);
    if (op == std::string::npos) { err = std::string("no offsets ") + name; return false; }
    const size_t b0 = h.find('[', op);
    if (b0 == std::string::npos) { err = std::string("bad offsets ") + name; return false; }
    char* endp = nullptr;
    t.begin = (uint64_t)std::strtoull(h.c_str() + b0 + 1, &endp, 10);
    const size_t c = h.find(',', b0);
    t.end = (uint64_t)std::strtoull(h.c_str() + c + 1, &endp, 10);
    return true;
}

bool all_of(const std::vector<int64_t>& a, std::initializer_list<int64_t> b) {
    if (a.size() != b.size()) return false;
    size_t i = 0; for (int64_t x : b) if (a[i++] != x) return false;
    return true;
}

bool read_floats(std::ifstream& f, const Tensor& t, uint64_t base, int64_t n, bool fp32,
                 std::vector<float>& out, std::string& err, const char* name) {
    const uint64_t bytes = (uint64_t)n * (fp32 ? 4 : 2);
    if (t.end < t.begin || t.end - t.begin != bytes) {
        err = std::string("size mismatch ") + name + ": file " + std::to_string(t.end - t.begin) +
              " expected " + std::to_string(bytes);
        return false;
    }
    f.seekg((std::streamoff)(base + t.begin), std::ios::beg);
    if (!f) { err = std::string("seek ") + name; return false; }
    out.resize((size_t)n);
    if (fp32) {
        f.read((char*)out.data(), (std::streamsize)bytes);
        if (!f) { err = std::string("read ") + name; return false; }
        return true;
    }
    std::vector<uint16_t> buf(std::min<size_t>((size_t)n, size_t(1) << 20));
    int64_t done = 0;
    while (done < n) {
        const size_t m = std::min<size_t>(buf.size(), (size_t)(n - done));
        f.read((char*)buf.data(), (std::streamsize)(m * 2));
        if (!f) { err = std::string("read ") + name; return false; }
        for (size_t i = 0; i < m; ++i) {
            const uint32_t u = (uint32_t)buf[i] << 16;
            float v; std::memcpy(&v, &u, 4);
            out[(size_t)(done + i)] = v;
        }
        done += (int64_t)m;
    }
    return true;
}

bool read_raw16(std::ifstream& f, const Tensor& t, uint64_t base, int64_t n,
                std::vector<uint16_t>& out, std::string& err, const char* name) {
    const uint64_t bytes = (uint64_t)n * 2;
    if (t.end < t.begin || t.end - t.begin != bytes) {
        err = std::string("size mismatch ") + name + ": file " + std::to_string(t.end - t.begin) +
              " expected " + std::to_string(bytes);
        return false;
    }
    f.seekg((std::streamoff)(base + t.begin), std::ios::beg);
    if (!f) { err = std::string("seek ") + name; return false; }
    out.resize((size_t)n);
    f.read((char*)out.data(), (std::streamsize)bytes);
    if (!f) { err = std::string("read ") + name; return false; }
    return true;
}
/* Metadata of a solokv_v2 safetensors header: a simple `"key":"value"` pair (values are short
 * strings; extra_json is an escaped nested object, so its keys do not match this pattern). */
bool meta_str(const std::string& h, const char* key, std::string& out) {
    const std::string k = std::string("\"") + key + "\":\"";
    size_t p = h.find(k);
    if (p == std::string::npos) return false;
    p += k.size();
    size_t e = h.find('"', p);
    if (e == std::string::npos) return false;
    out = h.substr(p, e - p);
    return true;
}
int meta_int(const std::string& h, const char* key, int dflt) {
    std::string v;
    if (!meta_str(h, key, v)) return dflt;
    return std::atoi(v.c_str());
}
/* L_fa is the number of full-attention layers the sidecar was fitted for. Fall back to the
 * far_k_log_scale tensor's leading dimension, then to the historical default of 10. */
bool header_layers(const std::string& h, int& layers, std::string& err) {
    layers = meta_int(h, "L_fa", -1);
    if (layers <= 0) {
        Tensor t;
        std::string e2;
        if (find_tensor(h, "far_k_log_scale", t, e2) && t.shape.size() == 2 && t.shape[0] > 0)
            layers = (int)t.shape[0];
        else
            layers = L;
    }
    if (layers < 1 || layers > 128) {
        err = "unsupported L_fa in SoloKV sidecar metadata";
        return false;
    }
    return true;
}
}  // namespace

bool load_bf16_safetensors(const std::string& path, Weights& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char lenb[8];
    f.read(lenb, 8);
    if (!f) { err = "short file"; return false; }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= (uint64_t)(uint8_t)lenb[i] << (8 * i);
    if (hlen < 2 || hlen > (1ull << 28)) { err = "bad header length"; return false; }
    std::string header((size_t)hlen, '\0');
    f.read(header.data(), (std::streamsize)hlen);
    if (!f) { err = "short header"; return false; }
    const uint64_t base = 8 + hlen;
    int layers = 0;
    if (!header_layers(header, layers, err)) return false;
    out.layers = layers;
    Tensor t;
    auto get = [&](const char* name, std::vector<float>& v, int64_t n, bool fp32,
                   std::initializer_list<int64_t> shape) {
        if (!find_tensor(header, name, t, err)) return false;
        if (t.dtype != (fp32 ? "F32" : "BF16") || !all_of(t.shape, shape)) {
            err = std::string("dtype/shape mismatch ") + name + " dtype=" + t.dtype + " shape=";
            for (int64_t x : t.shape) err += std::to_string(x) + ",";
            return false;
        }
        return read_floats(f, t, base, n, fp32, v, err, name);
    };
    if (!get("far_k_log_scale", out.far_k_log_scale, (int64_t)layers * G, true, {layers, G}))
        return false;
    if (!get("E_k_rope", out.e_k_rope, (int64_t)layers * RR * INR, false, {layers, RR, INR}))
        return false;
    if (!get("D_k_rope", out.d_k_rope, (int64_t)layers * INR * RR, false, {layers, INR, RR}))
        return false;
    if (!get("E_k_nope", out.e_k_nope, (int64_t)layers * DA * INN, false, {layers, DA, INN}))
        return false;
    if (!get("D_k_nope", out.d_k_nope, (int64_t)layers * INN * DA, false, {layers, INN, DA}))
        return false;
    if (!get("E_v", out.e_v, (int64_t)layers * DA * INV, false, {layers, DA, INV})) return false;
    if (!get("D_v", out.d_v, (int64_t)layers * INV * DA, false, {layers, INV, DA})) return false;
    for (const auto* v : {&out.far_k_log_scale, &out.e_k_rope, &out.d_k_rope, &out.e_k_nope,
                          &out.d_k_nope, &out.e_v, &out.d_v})
        for (float x : *v) if (!std::isfinite(x)) { err = "non-finite weight"; return false; }
    return true;
}

bool load_tier_raw(const std::string& path, int tier_hint, RawWeights& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    char lenb[8];
    f.read(lenb, 8);
    if (!f) { err = "short file"; return false; }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= (uint64_t)(uint8_t)lenb[i] << (8 * i);
    if (hlen < 2 || hlen > (1ull << 28)) { err = "bad header length"; return false; }
    std::string header((size_t)hlen, '\0');
    f.read(header.data(), (std::streamsize)hlen);
    if (!f) { err = "short header"; return false; }
    const uint64_t base = 8 + hlen;
    int layers = 0;
    if (!header_layers(header, layers, err)) return false;
    out.layers = layers;
    std::string tier_s, qmode, qrope_s, qabs_s;
    meta_str(header, "tier", tier_s);
    meta_str(header, "quant_mode", qmode);
    meta_str(header, "quant_rope", qrope_s);
    meta_str(header, "quant_abs", qabs_s);
    const int md_r = meta_int(header, "block_rope_dims", -1);
    const int md_a = meta_int(header, "d_abs", -1);
    const int md_s = meta_int(header, "d_slot", -1);
    int tier = tier_hint;
    if (tier < 0) {
        if (!tier_s.empty()) tier = tier_from_name(tier_s.c_str());
        else if (qmode == "fp8_e4m3") tier = TIER_FP8;
        else if (qmode == "int4_g64") tier = (md_r == 64 || md_a == 960) ? TIER_EXTREME : TIER_INT4;
        else tier = TIER_BF16;
    }
    if (tier < 0 || tier >= N_TIERS) { err = "unknown SoloKV tier"; return false; }
    const TierShape want = tier_shape(tier);
    if (md_r > 0 && md_r != want.r_dim) { err = "block_rope_dims does not match tier"; return false; }
    if (md_a > 0 && md_a != want.d_abs) { err = "d_abs does not match tier"; return false; }
    if (md_s > 0 && md_s != want.r_dim + want.d_abs) { err = "d_slot does not match tier"; return false; }
    auto qid = [](const std::string& s, int dflt) {
        if (s.empty()) return dflt;
        if (s == "bf16") return (int)Q_BF16;
        if (s == "fp8_e4m3") return (int)Q_FP8;
        if (s == "int4_g64") return (int)Q_INT4;
        return -1;
    };
    const int qr = qid(qrope_s, want.q_rope);
    const int qa = qid(qabs_s, want.q_abs);
    if (qr < 0 || qa < 0) { err = "unknown quant mode in metadata"; return false; }
    if (qr != want.q_rope || qa != want.q_abs) {
        err = "metadata quant modes do not match tier geometry";
        return false;
    }
    /* the filename/metadata tier must agree with the quantisation the file carries */
    const char* expect_mode = tier == TIER_BF16 ? "bf16" : (tier == TIER_FP8 ? "fp8_e4m3" : "int4_g64");
    if (!qmode.empty() && qmode != expect_mode) {
        err = "quant_mode '" + qmode + "' is not the requested tier's '" + expect_mode + "'";
        return false;
    }
    out.tier = tier; out.r_dim = want.r_dim; out.d_abs = want.d_abs;
    out.q_rope = want.q_rope; out.q_abs = want.q_abs;
    Tensor t;
    auto get = [&](const char* name, std::vector<uint16_t>& v, int64_t n,
                   std::initializer_list<int64_t> shape) {
        if (!find_tensor(header, name, t, err)) return false;
        if (t.dtype != "BF16" || !all_of(t.shape, shape)) {
            err = std::string("dtype/shape mismatch ") + name + " dtype=" + t.dtype + " shape=";
            for (int64_t x : t.shape) err += std::to_string(x) + ",";
            return false;
        }
        return read_raw16(f, t, base, n, v, err, name);
    };
    const int64_t R = want.r_dim, A = want.d_abs;
    if (!get("E_k_rope", out.e_k_rope, (int64_t)layers * R * INR, {layers, R, INR})) return false;
    if (!get("D_k_rope", out.d_k_rope, (int64_t)layers * INR * R, {layers, INR, R})) return false;
    if (!get("E_k_nope", out.e_k_nope, (int64_t)layers * A * INN, {layers, A, INN})) return false;
    if (!get("D_k_nope", out.d_k_nope, (int64_t)layers * INN * A, {layers, INN, A})) return false;
    if (!get("E_v", out.e_v, (int64_t)layers * A * INV, {layers, A, INV})) return false;
    if (!get("D_v", out.d_v, (int64_t)layers * INV * A, {layers, INV, A})) return false;
    {
        if (!find_tensor(header, "far_k_log_scale", t, err)) return false;
        if (t.dtype != "F32" || !all_of(t.shape, {layers, G})) {
            err = "dtype/shape mismatch far_k_log_scale dtype=" + t.dtype;
            return false;
        }
        if (!read_floats(f, t, base, (int64_t)layers * G, true, out.far_k_log_scale, err,
                         "far_k_log_scale"))
            return false;
        for (float x : out.far_k_log_scale)
            if (!std::isfinite(x)) { err = "non-finite weight"; return false; }
    }
    return true;
}

bool load_bf16_raw(const std::string& path, RawWeights& out, std::string& err) {
    return load_tier_raw(path, TIER_BF16, out, err);
}

}  // namespace solokv
