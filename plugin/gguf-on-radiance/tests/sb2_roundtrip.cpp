// Adapted from zzpanic/gguf-on-radiance v0.1.1 tests/sb2/sb2_roundtrip.cpp (Apache-2.0).
/* AoS iq2_s <-> sb2: round trip, and the kernel's four words of every unit equal the 82-byte load's. */
#include "q4g_sb2.h"
#include <cstdio>
#include <random>
#include <vector>
static uint32_t u16(const uint8_t* p) { return p[0] | (p[1] << 8); }
static uint32_t u32(const uint8_t* p) { return u16(p) | (u16(p + 2) << 16); }
int main() {
    std::mt19937_64 r(5);
    const int K = 2560, rows = 1280, rb = K / 256 * 82;
    std::vector<uint8_t> a((size_t)rows * rb);
    for (auto& b : a) b = (uint8_t)r();
    std::vector<uint8_t> s = a;
    q4g_sb2::pack_rows(s.data(), (long long)s.size());
    long bad = 0;
    for (int row = 0; row < rows; ++row)
        for (int V = 0; V < K / 32; ++V) {
            const uint8_t* ab = a.data() + (size_t)row * rb + (V / 8) * 82; const int au = V % 8;
            const uint32_t A0 = u16(ab), A1 = u32(ab + 2 + 4 * au), A2 = u32(ab + 34 + 4 * au), A3 = ab[66 + au] | (ab[74 + au] << 8);
            const uint8_t* sb = s.data() + (size_t)row * rb + (V / 16) * 164; const int su = V % 16;
            const uint32_t S0 = u16(sb + 160 + 2 * (su >> 3)), S1 = u32(sb + 4 * su), S2 = u32(sb + 64 + 4 * su), S3 = u16(sb + 128 + 2 * su);
            bad += (A0 != S0) + (A1 != S1) + (A2 != S2) + (A3 != S3);
        }
    /* wmma slab words: slab s = 128 values */
    for (int row = 0; row < rows; ++row)
        for (int sl = 0; sl < K / 128; ++sl) {
            const uint8_t* ab = a.data() + (size_t)row * rb + (sl >> 1) * 82; const int u0 = 4 * (sl & 1);
            const uint8_t* sb = s.data() + (size_t)row * rb + (sl >> 2) * 164; const int w0 = 4 * (sl & 3);
            if (u16(ab) != u16(sb + 160 + 2 * ((sl >> 1) & 1))) ++bad;
            for (int i = 0; i < 4; ++i) {
                if (u32(ab + 2 + 4 * (u0 + i)) != u32(sb + 4 * (w0 + i))) ++bad;
                if (u32(ab + 34 + 4 * (u0 + i)) != u32(sb + 64 + 4 * (w0 + i))) ++bad;
            }
            const uint32_t p0 = u32(sb + 128 + 2 * w0), p1 = u32(sb + 132 + 2 * w0);
            /* v_perm_b32 selectors 0x06040200 and 0x07050301 of (p1, p0), as Wq<GG_IQ2_S2>::load */
            uint32_t qh = (p0 & 0xff) | (((p0 >> 16) & 0xff) << 8) | ((p1 & 0xff) << 16) | (((p1 >> 16) & 0xff) << 24);
            uint32_t sc = ((p0 >> 8) & 0xff) | (((p0 >> 24) & 0xff) << 8) | (((p1 >> 8) & 0xff) << 16) | (((p1 >> 24) & 0xff) << 24);
            if (qh != u32(ab + 66 + u0)) ++bad;
            if (sc != u32(ab + 74 + u0)) ++bad;
        }
    std::vector<uint8_t> back = s;
    q4g_sb2::unpack_rows(back.data(), (long long)back.size());
    const bool same = back == a, moved = s != a;
    std::printf("unit words differing: %ld; round trip identical: %s; bytes rearranged: %s; row bytes %d (%d super-blocks)\n",
                bad, same ? "yes" : "NO", moved ? "yes" : "NO", rb, rb / 164);
    return bad || !same || !moved;
}
