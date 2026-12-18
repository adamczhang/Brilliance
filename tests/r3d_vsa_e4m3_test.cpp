#include "../libr3d/r3d_vsa_fp8.h"
#include "../abi/rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

int fail(const char* what, uint32_t code, float got, float want) {
    std::printf("FAIL code=0x%02x got=%08x want=%08x (%g vs %g) %s\n",
                code, bits(got), bits(want), got, want, what);
    return 1;
}

}  // namespace

int main() {
    int fails = 0;
    for (uint32_t c = 0; c < 256; ++c) {
        const float got = r3d_vsa_e4m3(c);
        const float want = rad_fp8e4m3_to_f32((uint8_t)c);
        if (bits(got) != bits(want)) {
            fails += fail("all-256 byte-code decode", c, got, want);
            continue;
        }
        /* Explicit members of the contract the review named. */
        if (c == 0x00 || c == 0x80 || c == 0x01 || c == 0x81 ||
            c == 0x7e || c == 0xfe || c == 0x7f || c == 0xff) {
            std::printf("ok 0x%02x -> %08x (%g)\n", c, bits(got), got);
        }
    }
    if (!fails) {
        std::printf("r3d_vsa_e4m3: all 256 byte codes match rad_fp8e4m3_to_f32 "
                    "(signed zero, subnormals, +-448, NaN)\n");
    }
    return fails ? 1 : 0;
}
