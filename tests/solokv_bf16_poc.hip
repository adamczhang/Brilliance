// SoloKV (DELOS) BF16 shared-KV math PoC for Qwen4-35B-A3B on gfx1100.
// Standalone: synthetic weights of the official SoloKV shapes, CPU reference vs HIP.
// Geometry: 10 full-attention layers, H=16, G=2, hd=256, d_rot=64, d_nope=192,
// r_dim=192, d_abs=1856 (BF16 tier row = 192+1856 = 2048 values).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <random>
#include <vector>
#include "solokv_weights.h"

static void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e)); std::exit(1); }
}

namespace {
constexpr int L = 10, H = 16, G = 2, HD = 256, DR = 64, DN = 192, RR = 192, DA = 1856, T = 32;
constexpr int INR = G * DR, INN = G * DN, INV = G * HD;
constexpr float SCALE = 0.0625f;

__host__ __device__ inline float bf16_round(float f) {
    union { float f; uint32_t u; } x;
    x.f = f;
    const uint32_t u = x.u;
    uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    r &= 0xffff0000u;
    x.u = r;
    return x.f;
}

__global__ void encode_current(const float* ekr, const float* ekn, const float* ev,
                               const float* kself, const float* vself,
                               float* crot, float* cabs) {
    const int tid = (int)threadIdx.x;
    float* cr = crot + (size_t)T * RR;
    float* ca = cabs + (size_t)T * DA;
    for (int o = tid; o < RR; o += blockDim.x) {
        float row = 0.f;
        for (int l = 0; l < L; ++l) {
            const float* kk = kself + (size_t)l * G * HD;
            const float* e = ekr + ((size_t)l * RR + o) * INR;
            float s = 0.f;
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < DR; ++d) s += kk[g * HD + d] * e[g * DR + d];
            row = bf16_round(row + bf16_round(s));
        }
        cr[o] = row;
    }
    for (int o = tid; o < DA; o += blockDim.x) {
        float row = 0.f;
        for (int l = 0; l < L; ++l) {
            const float* kk = kself + (size_t)l * G * HD;
            const float* vv = vself + (size_t)l * G * HD;
            const float* en = ekn + ((size_t)l * DA + o) * INN;
            const float* evr = ev + ((size_t)l * DA + o) * INV;
            float s = 0.f;
            for (int g = 0; g < G; ++g) {
                for (int d = 0; d < DN; ++d) s += kk[g * HD + DR + d] * en[g * DN + d];
                for (int d = 0; d < HD; ++d) s += vv[g * HD + d] * evr[g * HD + d];
            }
            row = bf16_round(row + bf16_round(s));
        }
        ca[o] = row;
    }
}

__global__ void decode_layer(const float* crot, const float* cabs,
                             const float* dkr, const float* dkn, const float* dv,
                             const float* far, const float* qrot, const float* qnope,
                             const float* krotself, const float* vself, float* out) {
    const int l = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int g = h / (H / G);
    __shared__ float qeff[RR];
    __shared__ float qt[DA];
    __shared__ float cbar[DA];
    __shared__ float sc[T + 1];
    __shared__ float pr[T + 1];
    const float fs = far[l * G + g];
    const float* qr = qrot + ((size_t)l * H + h) * DR;
    const float* qn = qnope + ((size_t)l * H + h) * DN;
    const float* dkrl = dkr + ((size_t)l * G + g) * DR * RR;
    const float* dknl = dkn + ((size_t)l * G + g) * DN * DA;
    const float* dvl = dv + ((size_t)l * G + g) * HD * DA;
    for (int r = tid; r < RR; r += blockDim.x) {
        float s = 0.f;
        for (int d = 0; d < DR; ++d) s += qr[d] * dkrl[d * RR + r];
        qeff[r] = s * SCALE * fs;
    }
    for (int a = tid; a < DA; a += blockDim.x) {
        float s = 0.f;
        for (int d = 0; d < DN; ++d) s += qn[d] * dknl[d * DA + a];
        qt[a] = s * SCALE * fs;
    }
    __syncthreads();
    if (tid < T) {
        float s = 0.f;
        const float* cr = crot + (size_t)tid * RR;
        const float* ca = cabs + (size_t)tid * DA;
        for (int r = 0; r < RR; ++r) s += qeff[r] * cr[r];
        for (int a = 0; a < DA; ++a) s += qt[a] * ca[a];
        sc[tid] = s;
    }
    if (tid == T) {
        const float* kr = krotself + ((size_t)l * G + g) * DR;
        float s = 0.f;
        for (int d = 0; d < DR; ++d) s += qr[d] * kr[d];
        sc[T] = s * SCALE;
    }
    __syncthreads();
    if (tid == 0) {
        float m = -INFINITY;
        for (int i = 0; i <= T; ++i) m = fmaxf(m, sc[i]);
        float sum = 0.f;
        for (int i = 0; i <= T; ++i) { pr[i] = __expf(sc[i] - m); sum += pr[i]; }
        const float inv = 1.f / sum;
        for (int i = 0; i <= T; ++i) pr[i] *= inv;
    }
    __syncthreads();
    for (int a = tid; a < DA; a += blockDim.x) {
        float s = 0.f;
        for (int t = 0; t < T; ++t) s += pr[t] * cabs[(size_t)t * DA + a];
        cbar[a] = s;
    }
    __syncthreads();
    const float* vs = vself + ((size_t)l * G + g) * HD;
    for (int d = tid; d < HD; d += blockDim.x) {
        float s = pr[T] * vs[d];
        const float* row = dvl + (size_t)d * DA;
        for (int a = 0; a < DA; ++a) s += cbar[a] * row[a];
        out[((size_t)l * H + h) * HD + d] = s;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("solokv poc: start\n");
    int ndev = 0;
    hipError_t he = hipGetDeviceCount(&ndev);
    std::printf("hipGetDeviceCount rc=%d ndev=%d\n", (int)he, ndev);
    if (he != hipSuccess || ndev < 1) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    (void)hipSetDevice(0);   /* make a device current before the runtime's first allocation */
    std::mt19937 rng(20261231u);
    auto fill = [&](std::vector<float>& v, size_t n, float scale) {
        std::uniform_real_distribution<float> d(-scale, scale);
        v.resize(n);
        for (auto& x : v) x = d(rng);
    };
    std::vector<float> ekr, ekn, ev, dkr, dkn, dv, kself, vself, qrot, qnope, krots;
    fill(ekr, (size_t)L * RR * INR, 0.05f);
    fill(ekn, (size_t)L * DA * INN, 0.05f);
    fill(ev,  (size_t)L * DA * INV, 0.05f);
    fill(dkr, (size_t)L * INR * RR, 0.05f);
    fill(dkn, (size_t)L * INN * DA, 0.05f);
    fill(dv,  (size_t)L * INV * DA, 0.05f);
    fill(kself, (size_t)L * G * HD, 0.5f);
    fill(vself, (size_t)L * G * HD, 0.5f);
    fill(qrot, (size_t)L * H * DR, 0.5f);
    fill(qnope, (size_t)L * H * DN, 0.5f);
    fill(krots, (size_t)L * G * DR, 0.5f);
    std::vector<float> far(std::max(1, L * G));
    for (int i = 0; i < L * G; ++i)
        far[i] = std::exp(std::clamp(0.5f * ((float)(rng() % 1000) / 500.f - 1.f), -1.5f, 1.5f));
    if (argc > 1) {
        solokv::Weights sw;
        std::string serr;
        if (solokv::load_bf16_safetensors(argv[1], sw, serr)) {
            for (int i = 0; i < L * G; ++i)
                far[i] = std::exp(std::clamp(sw.far_k_log_scale[(size_t)i], -1.5f, 1.5f));
            ekr = std::move(sw.e_k_rope);
            dkr = std::move(sw.d_k_rope);
            ekn = std::move(sw.e_k_nope);
            dkn = std::move(sw.d_k_nope);
            ev = std::move(sw.e_v);
            dv = std::move(sw.d_v);
            std::printf("weights: official BF16 calibration (safetensors loader, f32 arithmetic)\n");
        } else {
            std::ifstream in(argv[1], std::ios::binary);
            if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
            std::vector<float> farraw((size_t)L * G);
            in.read((char*)farraw.data(), farraw.size() * sizeof(float));
            for (int i = 0; i < L * G; ++i)
                far[i] = std::exp(std::clamp(farraw[i], -1.5f, 1.5f));
            auto load = [&](std::vector<float>& v, size_t n) {
                v.resize(n);
                std::vector<uint16_t> buf(std::min<size_t>(n, size_t(1) << 20));
                size_t done = 0;
                while (done < n) {
                    const size_t m = std::min(buf.size(), n - done);
                    in.read((char*)buf.data(), (std::streamsize)(m * 2));
                    for (size_t i = 0; i < m; ++i) {
                        const uint32_t u = (uint32_t)buf[i] << 16;
                        float f; std::memcpy(&f, &u, 4);
                        v[done + i] = f;
                    }
                    done += m;
                }
            };
            load(ekr, (size_t)L * RR * INR);
            load(dkr, (size_t)L * INR * RR);
            load(ekn, (size_t)L * DA * INN);
            load(dkn, (size_t)L * INN * DA);
            load(ev,  (size_t)L * DA * INV);
            load(dv,  (size_t)L * INV * DA);
            if (!in) { std::fprintf(stderr, "short read on %s\n", argv[1]); return 2; }
            std::printf("weights: official BF16 calibration (raw fallback, f32 arithmetic)\n");
        }
    }

    const size_t ncb = (size_t)(T + 1) * DA;
    std::vector<float> crot((size_t)(T + 1) * RR), cabs(ncb);
    fill(crot, (size_t)(T + 1) * RR, 0.3f); fill(cabs, (size_t)(T + 1) * DA, 0.3f);
    std::fill(crot.begin() + (size_t)T * RR, crot.end(), 0.f);
    std::fill(cabs.begin() + (size_t)T * DA, cabs.end(), 0.f);
    for (size_t i = 0; i < (size_t)T * RR; ++i) crot[i] = bf16_round(crot[i]);
    for (size_t i = 0; i < (size_t)T * DA; ++i) cabs[i] = bf16_round(cabs[i]);
    std::vector<float> cgout((size_t)L * H * HD, 0.f);
    std::printf("inputs generated\n");

    // CPU reference (double accumulation).
    std::vector<double> cr_ref(crot.begin(), crot.end()), ca_ref(cabs.begin(), cabs.end());
    for (int o = 0; o < RR; ++o) {
        float row = 0.f;
        for (int l = 0; l < L; ++l) {
            double s = 0;
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < DR; ++d)
                    s += (double)kself[(l * G + g) * HD + d] * ekr[((size_t)l * RR + o) * INR + g * DR + d];
            row = bf16_round(row + bf16_round((float)s));
        }
        cr_ref[(size_t)T * RR + o] = row;
    }
    for (int o = 0; o < DA; ++o) {
        float row = 0.f;
        for (int l = 0; l < L; ++l) {
            double s = 0;
            for (int g = 0; g < G; ++g) {
                for (int d = 0; d < DN; ++d) s += (double)kself[(l * G + g) * HD + DR + d] * ekn[((size_t)l * DA + o) * INN + g * DN + d];
                for (int d = 0; d < HD; ++d) s += (double)vself[(l * G + g) * HD + d] * ev[((size_t)l * DA + o) * INV + g * HD + d];
            }
            row = bf16_round(row + bf16_round((float)s));
        }
        ca_ref[(size_t)T * DA + o] = row;
    }
    std::vector<double> out_ref((size_t)L * H * HD, 0.0);
    for (int l = 0; l < L; ++l) for (int h = 0; h < H; ++h) {
        const int g = h / (H / G);
        const double fs = far[l * G + g];
        std::vector<double> qe(RR, 0), qt(DA, 0);
        for (int r = 0; r < RR; ++r) {
            double s = 0;
            for (int d = 0; d < DR; ++d)
                s += qrot[((l * H + h) * DR) + d] * dkr[(((size_t)l * G + g) * DR + d) * RR + r];
            qe[r] = s * SCALE * fs;
        }
        for (int a = 0; a < DA; ++a) {
            double s = 0;
            for (int d = 0; d < DN; ++d)
                s += qnope[((l * H + h) * DN) + d] * dkn[(((size_t)l * G + g) * DN + d) * DA + a];
            qt[a] = s * SCALE * fs;
        }
        std::vector<double> sc(T + 1);
        for (int t = 0; t < T; ++t) {
            double s = 0;
            for (int r = 0; r < RR; ++r) s += qe[r] * (double)crot[(size_t)t * RR + r];
            for (int a = 0; a < DA; ++a) s += qt[a] * (double)cabs[(size_t)t * DA + a];
            sc[t] = s;
        }
        double self = 0;
        for (int d = 0; d < DR; ++d) self += (double)qrot[(l * H + h) * DR + d] * krots[(l * G + g) * DR + d];
        sc[T] = self * SCALE;
        double m = -1e300; for (double x : sc) m = std::max(m, x);
        double sum = 0; std::vector<double> p(T + 1);
        for (int i = 0; i <= T; ++i) sum += (p[i] = std::exp(sc[i] - m));
        for (double& x : p) x /= sum;
        std::vector<double> cb(DA, 0);
        for (int t = 0; t < T; ++t) for (int a = 0; a < DA; ++a) cb[a] += p[t] * cabs[(size_t)t * DA + a];
        for (int d = 0; d < HD; ++d) {
            double s = p[T] * vself[(l * G + g) * HD + d];
            for (int a = 0; a < DA; ++a) s += cb[a] * dv[(((size_t)l * G + g) * HD + d) * DA + a];
            out_ref[((size_t)l * H + h) * HD + d] = s;
        }
    }
    std::printf("cpu reference done\n");

    // GPU buffers.
    auto alloc_put = [&](const std::vector<float>& v) {
        float* p = nullptr; ck(hipMalloc(&p, v.size() * sizeof(float)), "malloc"); ck(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice), "h2d"); return p;
    };
    std::printf("uploading weights\n");
    float *d_ekr=alloc_put(ekr), *d_ekn=alloc_put(ekn), *d_ev=alloc_put(ev);
    float *d_dkr=alloc_put(dkr), *d_dkn=alloc_put(dkn), *d_dv=alloc_put(dv);
    float *d_kself=alloc_put(kself), *d_vself=alloc_put(vself), *d_qrot=alloc_put(qrot), *d_qnope=alloc_put(qnope), *d_krots=alloc_put(krots), *d_far=alloc_put(far);
    float *d_crot=alloc_put(crot), *d_cabs=alloc_put(cabs);
    float* d_out=nullptr; ck(hipMalloc(&d_out, cgout.size() * sizeof(float)), "malloc out");
    std::printf("launch encode\n");
    encode_current<<<1, 256>>>(d_ekr, d_ekn, d_ev, d_kself, d_vself, d_crot, d_cabs);
    ck(hipDeviceSynchronize(), "sync encode");
    std::printf("encode done, launch decode\n");
    decode_layer<<<dim3(L, H), 256>>>(d_crot, d_cabs, d_dkr, d_dkn, d_dv, d_far, d_qrot, d_qnope, d_krots, d_vself, d_out);
    ck(hipDeviceSynchronize(), "sync");
    std::printf("decode done\n");
    std::vector<float> cr_g((size_t)(T + 1) * RR), ca_g(ncb), out_g(cgout.size());
    ck(hipMemcpy(cr_g.data(), d_crot, cr_g.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h cr");
    ck(hipMemcpy(ca_g.data(), d_cabs, ca_g.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h ca");
    ck(hipMemcpy(out_g.data(), d_out, out_g.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h out");
    auto err = [](const std::vector<float>& g, const std::vector<double>& r, size_t off, size_t n, double& mx, double& mr) {
        mx = mr = 0; double mr_ref = 0;
        for (size_t i = 0; i < n; ++i) { double w = r[off + i], e = std::fabs((double)g[off + i] - w); mx = std::max(mx, e); mr_ref = std::max(mr_ref, std::fabs(w)); }
        mr = mr_ref > 0 ? mx / mr_ref : mx;
    };
    double ecr, ercr, eca, erca, eout, erout;
    err(cr_g, cr_ref, (size_t)T * RR, RR, ecr, ercr);
    err(ca_g, ca_ref, (size_t)T * DA, DA, eca, erca);
    err(out_g, out_ref, 0, out_g.size(), eout, erout);
    const bool ok = ecr <= 2e-3 && eca <= 2e-3 && eout <= 2e-3;
    std::printf("SoloKV BF16 PoC Qwen4 geometry L=%d H=%d G=%d hd=%d r=%d abs=%d T=%d (BF16 cache, f32 compute)\n", L, H, G, HD, RR, DA, T);
    std::printf("encode C_rope maxabs %.3g rel %.3g | C_abs maxabs %.3g rel %.3g\n", ecr, ercr, eca, erca);
    std::printf("decode out maxabs %.3g rel %.3g | %s\n", eout, erout, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
