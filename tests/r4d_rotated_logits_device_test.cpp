// Hy4.1 V2 stores FWHT128-transformed INT8 output rows. Test both
// dispatch bands, multiple scale groups and a pitched activation.
#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static void project(const RadKernelInfo& rotated, const RadKernelInfo& plain, RadStream stream, int m) {
    constexpr int k = 512, n = 256, pitch = k + 16;
    RadEncoding enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    RadParam params[] = {RAD_INT("M", m), RAD_INT("n_vocab", n), RAD_INT("n_embd", k),
                         RAD_STR("dtype", "bf16")};
    std::vector<int8_t> codes(n * k);
    std::vector<uint16_t> scales(n * k / 128);
    for (int i = 0; i < n * k; ++i) codes[i] = (i * 37 + i / 83) % 113 - 56;
    for (int i = 0; i < n * k / 128; ++i) scales[i] = rad_f32_to_bf16((i % 5 + 1) / 128.0f);
    RadTensor planes[] = {rad_tensor_2d(codes.data(), RAD_I8, n, k),
                          rad_tensor_2d(scales.data(), RAD_BF16, n, k / 128)};
    const int ids[] = {0, 1};
    RadLayout layout{};
    auto accepts = [&](const RadKernelInfo& row) {
        return row.layout(params, 4, 1, &enc, ids, planes, 2, &layout) == RAD_OK;
    };
    check(accepts(plain) && !accepts(rotated), "unrotated layout selection");
    rad_enc_copy_str(enc.transform, "fwht128");
    check(!accepts(plain) && accepts(rotated), "rotated layout selection");
    std::vector<uint8_t> packed(layout.bytes);
    check(rotated.relayout(params, 4, 1, &enc, ids, planes, 2, packed.data(), layout.bytes) == RAD_OK, "pack");

    std::vector<uint16_t> input(m * pitch);
    std::vector<float> output(m * n, std::nanf("")), reference(m * n);
    for (int r = 0; r < m; ++r) {
        for (int base = 0; base < k; base += 128) {
            float v[128];
            for (int i = 0; i < 128; ++i) {
                auto& x = input[r * pitch + base + i];
                x = rad_f32_to_bf16(((i * 79 + base + r * 7) % 101 - 50) / 71.0f);
                v[i] = rad_bf16_to_f32(x);
            }
            for (int h = 1; h < 128; h *= 2)
                for (int j = 0; j < 128; j += 2 * h)
                    for (int i = j; i < j + h; ++i) {
                        float a = v[i], b = v[i + h];
                        v[i] = a + b;
                        v[i + h] = a - b;
                    }
            for (int i = 0; i < 128; ++i) {
                float x = rad_bf16_to_f32(rad_f32_to_bf16(v[i]));
                for (int c = 0; c < n; ++c)
                    reference[r * n + c] += x * codes[c * k + base + i] *
                        rad_bf16_to_f32(scales[(c * k + base) / 128]);
            }
        }
    }
    RadDevVec dx(input, stream), dw(packed, stream), dy(output, stream);
    RadTensor t[] = {rad_tensor_2d(dx.data, RAD_BF16, m, k, pitch),
                     rad_tensor_2d(dw.data, RAD_I8, n, k), rad_tensor_2d(dy.data, RAD_F32, m, n)};
    RadArgs args{};
    args.t = t;
    args.n_t = 3;
    args.p = params;
    args.n_p = 4;
    args.world_size = 1;
    args.scratch_bytes = rotated.scratch(&args);
    check(args.scratch_bytes == m * k * sizeof(uint16_t), "scratch size");
    std::vector<uint8_t> tmp(args.scratch_bytes);
    RadDevVec scratch(tmp, stream);
    args.scratch = scratch.data;
    check(rotated.launch(&args, stream) == RAD_OK, "projection");
    check(rad_memcpy_async(output.data(), dy.data, output.size() * sizeof(float), stream) == RAD_OK, "copy");
    check(rad_stream_sync(stream) == RAD_OK, "sync");
    double diff = 0, norm = 0;
    for (int i = 0; i < m * n; ++i) {
        double e = output[i] - reference[i];
        diff += e * e;
        norm += reference[i] * reference[i];
    }
    std::printf("M=%d relative L2 %.8g\n", m, std::sqrt(diff / norm));
    check(norm > 0 && std::sqrt(diff / norm) < 0.002, "rotated logits mismatch");
}

int main(int argc, char** argv) try {
    check(argc == 2, "expected the libr4d path");
    KernelPlugin lib;
    lib.open_or_throw(argv[1], false);
    const auto& row = *lib.row_or_throw("logits_gemm_i8h", nullptr, true);
    const auto& plain = *lib.row_or_throw("logits_gemm_i8", nullptr, true);
    check(row.scratch && row.layout && row.relayout && plain.layout, "missing layout or scratch");
    for (int device = 0; device < rad_dev_count(); ++device) {
        RadDeviceProps props{};
        check(rad_dev_props(device, &props) == RAD_OK, "properties");
        if (props.is_host_backend || std::strncmp(props.arch, "gfx12", 5)) continue;
        check(rad_dev_set(device) == RAD_OK, "device");
        RadStreamGuard queue;
        for (int m : {1, 2, 5, 40}) project(row, plain, queue.stream, m);
        std::puts("rotated logits verified");
        return 0;
    }
    return 77;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
