// Exercise the production Muse QAD256 HIP launchers through the SIMT emulator.
// Build the oracle from logical codes and coefficients before packing any bytes.
#include "r4d_muse_qad.h"
#include "emu_test_util.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace emu_test;

constexpr int vocab = 5, cols = 6656, row_bytes = 3432;
constexpr int groups = cols / 256;

struct Table {
    alignas(8) uint8_t packed[vocab][row_bytes]{};
    float value[vocab][cols];

    explicit Table(bool fine = false) {
        for (int v = 0; v < vocab; ++v) {
            uint16_t scales[groups], offsets[groups];
            for (int g = 0; g < groups; ++g) {
                // Include halfway cases with even and odd retained BF16 mantissas.
                constexpr float shifts[] = {0.25f, -0.25f, -7.75f, -4.5f, -6.25f};
                const float scale = fine ? 1025.f / 32768 : (7 + 2 * ((g + v) % 4)) / 256.f;
                const float offset = fine ? -7.50390625f : shifts[(g + 2 * v) % 5];
                scales[g] = rad_f32_to_f16(scale);
                offsets[g] = rad_f32_to_f16(offset);
                for (int c = g * 256; c < (g + 1) * 256; ++c) {
                    const int code = (7 * c + c / 19 + 3 * g + 5 * v) % 16;
                    value[v][c] = (code + offset) * scale;
                    packed[v][c / 2] |= uint8_t(code << (4 * (c % 2)));
                }
            }
            std::memcpy(packed[v] + 3328, scales, sizeof scales);
            std::memcpy(packed[v] + 3380, offsets, sizeof offsets);
        }
    }

    RadTensor tensor() { return tens(packed, RAD_U8, {vocab, row_bytes}); }
};

bool embedding(Table& table, float mult) {
    constexpr int first = 37, limit = first + vocab, pitch = cols + 3;
    int32_t ids[] = {first - 1, first, limit - 1, limit, -1, first + 2, first + 1, first + 3, first};
    constexpr int m = sizeof ids / sizeof *ids;
    constexpr uint16_t guard = 0x7fc1;
    std::vector<uint16_t> out(m * pitch, guard);
    std::vector<RadParam> p = {pint("M", m), pint("n_embd", cols), pint("n_vocab", vocab),
                               pstr("dtype", "bf16"), pint("vocab_offset", first)};
    if (mult != 1) p.push_back(pf64("mult", mult));
    const int rc = launch(r4d_rad_muse_qad_embed,
                          {vec(ids, RAD_I32, m), table.tensor(), mat(out.data(), RAD_BF16, m, cols, pitch)}, p);
    if (rc != RAD_OK) {
        std::printf("embed mult=%g returned %d\n", mult, rc);
        return false;
    }
    for (int t = 0; t < m; ++t) {
        const int v = ids[t] - first;
        for (int c = 0; c < pitch; ++c) {
            const uint16_t want = c >= cols ? guard : v < 0 || v >= vocab ? 0 :
                                  rad_f32_to_bf16(table.value[v][c] * mult);
            const uint16_t got = out[t * pitch + c];
            if (got != want) {
                std::printf("embed mult=%g id=%d col=%d got %04x expected %04x\n",
                            mult, ids[t], c, unsigned(got), unsigned(want));
                return false;
            }
        }
    }
    return true;
}

bool logits(Table& table, int m) {
    constexpr int xld = cols + 5, yld = vocab + 3;
    constexpr float guard = -123456.f;
    std::vector<uint16_t> x(m * xld, 0x7fc1);
    // Leave room to diagnose stray stores to all seven padding rows of a partial tile.
    std::vector<float> y((m + 7) * yld, guard);
    for (int t = 0; t < m; ++t) {
        for (int c = 0; c < cols; ++c) {
            // A sparse row straddles group and row boundaries. Dense rows use every column.
            const int a = t == 1 ? (c == 0 || c == 255 || c == 256 || c == cols - 1)
                                 : ((c * (t + 3) + c / (17 + t) + t) % 5) - 2;
            x[t * xld + c] = rad_f32_to_bf16(a * 0.25f);
        }
    }
    const int rc = launch(r4d_rad_muse_qad_logits,
                          {mat(x.data(), RAD_BF16, m, cols, xld), table.tensor(),
                           mat(y.data(), RAD_F32, m + 1, vocab, yld)},
                          {pint("M", m), pint("n_embd", cols), pint("n_vocab", vocab), pstr("dtype", "bf16")});
    if (rc != RAD_OK) {
        std::printf("logits M=%d returned %d\n", m, rc);
        return false;
    }
    // Weights are multiples of 1/1024 below 1, inputs multiples of 1/4 up to 1/2.
    // Even 6656 * 1024 * 2 fits in 24 bits, so every F32 reduction order is exact.
    for (int t = 0; t < m + 7; ++t) {
        for (int v = 0; v < yld; ++v) {
            double want = guard;
            if (t < m && v < vocab) {
                want = 0;
                for (int c = 0; c < cols; ++c) {
                    const float weight = rad_bf16_to_f32(rad_f32_to_bf16(table.value[v][c]));
                    want += double(weight) * rad_bf16_to_f32(x[t * xld + c]);
                }
            }
            if (y[t * yld + v] != want) {
                std::printf("logits M=%d token=%d vocab=%d got %.9g expected %.9g\n",
                            m, t, v, y[t * yld + v], want);
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    Table table;
    int failures = !embedding(table, 1.f);
    Table fine(true);  // Detect premature F16 arithmetic or BF16 rounding before mult.
    failures += !embedding(fine, 1.375f);
    for (int m : {1, 2, 3, 9}) failures += !logits(table, m);
    std::printf("Muse QAD256 embedding and logits: %d failure(s)\n", failures);
    return failures != 0;
}
