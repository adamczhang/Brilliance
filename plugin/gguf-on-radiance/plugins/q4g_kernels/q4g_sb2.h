/* q4g_sb2.h -- Q4G_IQ2S_SB2=1 (off by default): routed experts of type iq2_s stored in memory as two-block
 * super-blocks ("sb2") in place of llama.cpp's 82-byte blocks. Nothing on disk changes: the layout hook
 * builds the sb2 bytes at load from the same planes, and its unrelayout gives the 82-byte blocks back.
 *
 * Two consecutive iq2_s blocks of a row (512 values, 164 bytes) become one super-block of the same 164
 * bytes, the 16 units of 32 values (unit U = 8 h + u: block h, sub-block u) gathered by field:
 *     [  0, 64)  qs      u32 a unit:  block h's qs[4u .. 4u+3]
 *     [ 64,128)  signs   u32 a unit:  block h's qs[32+4u .. 32+4u+3]
 *     [128,160)  qh|sc   u16 a unit:  block h's qh[u] | scales[u] << 8
 *     [160,164)  d       u16 a block
 * so the kernel's four words of a unit are four naturally aligned loads (two u32, two u16) in place of seven
 * 2-byte loads at odd offsets, and they hold exactly the bits the 82-byte load assembles (Gg<GG_IQ2_S2>).
 * A row is the same K / 256 * 82 bytes; it needs K % 512 == 0.
 *
 * Applies to the moe_gemm_ggml op only (params with n_expert), type iq2_s, K % 512 == 0, with the switch on.
 * The layout hook (q4g_layout.cpp) and the expert launch (gg_moe in q4g_kernels.hip) both decide by
 * q4g_sb2_applies, so the stored form and the kernel that reads it agree. Plain C++: host code only. */
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace q4g_sb2 {

constexpr int kAosBlock = 82;             /* llama.cpp's iq2_s block */
constexpr int kSuper = 164;               /* two of them */
constexpr int kSuperValues = 512;

/* Q4G_IQ2S_SB2: read once a process. Anything but unset, empty or "0" is on. */
inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("Q4G_IQ2S_SB2");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return v;
}

/* The one decision both sides make: an expert weight of type iq2_s, rows of K values. */
inline bool applies(bool moe, const char* type, long long K) {
    return on() && moe && type && !std::strcmp(type, "iq2_s") && K > 0 && K % kSuperValues == 0;
}

/* Two 82-byte blocks (a[0..164)) to one super-block (o[0..164)). a and o must not overlap. */
inline void pack(const uint8_t* a, uint8_t* o) {
    for (int h = 0; h < 2; ++h) {
        const uint8_t* b = a + kAosBlock * h;
        std::memcpy(o + 160 + 2 * h, b, 2);
        for (int u = 0; u < 8; ++u) {
            const int U = 8 * h + u;
            std::memcpy(o + 4 * U, b + 2 + 4 * u, 4);
            std::memcpy(o + 64 + 4 * U, b + 34 + 4 * u, 4);
            o[128 + 2 * U] = b[66 + u];
            o[129 + 2 * U] = b[74 + u];
        }
    }
}

/* The inverse: one super-block (o) to two 82-byte blocks (a). */
inline void unpack(const uint8_t* o, uint8_t* a) {
    for (int h = 0; h < 2; ++h) {
        uint8_t* b = a + kAosBlock * h;
        std::memcpy(b, o + 160 + 2 * h, 2);
        for (int u = 0; u < 8; ++u) {
            const int U = 8 * h + u;
            std::memcpy(b + 2 + 4 * u, o + 4 * U, 4);
            std::memcpy(b + 34 + 4 * u, o + 64 + 4 * U, 4);
            b[66 + u] = o[128 + 2 * U];
            b[74 + u] = o[129 + 2 * U];
        }
    }
}

/* A buffer of whole rows, in place: bytes % 164 == 0 (a row is K / 512 super-blocks). */
inline void pack_rows(uint8_t* p, long long bytes) {
    uint8_t t[kSuper];
    for (long long i = 0; i + kSuper <= bytes; i += kSuper) {
        std::memcpy(t, p + i, kSuper);
        pack(t, p + i);
    }
}
inline void unpack_rows(uint8_t* p, long long bytes) {
    uint8_t t[kSuper];
    for (long long i = 0; i + kSuper <= bytes; i += kSuper) {
        std::memcpy(t, p + i, kSuper);
        unpack(t, p + i);
    }
}

}  // namespace q4g_sb2
