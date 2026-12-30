// The loader and the two Muse QAD256 launchers must agree on the same row bytes.
#include "rad_test.h"
#include "r4d_muse_qad.h"
#include "r4d_emu/emu_test_util.h"

#include <array>
#include <cstring>

namespace {
using emu_test::pint;
using emu_test::pstr;
using emu_test::tens;

struct Weight {
    RadEncoding enc{};
    int sel[3] = {0, 1, 2};
    RadTensor planes[3];
    RadParam p[5];
    RadLayout layout{};

    explicit Weight(int rows, int offset = 0)
        : planes{tens(nullptr, RAD_U4, {rows, 6656}), tens(nullptr, RAD_F16, {rows, 26}),
                 tens(nullptr, RAD_F16, {rows, 26})},
          p{pint("M", 1), pint("n_embd", 6656), pint("n_vocab", rows),
            pstr("dtype", "bf16"), pint("vocab_offset", offset)} {
        rad_enc_copy_str(enc.scheme, "muse_qad256");
        rad_enc_add_plane(&enc, "codes", RAD_U4, 1, 1);
        rad_enc_add_plane(&enc, "scale", RAD_F16, 1, 256);
        rad_enc_add_plane(&enc, "offset", RAD_F16, 1, 256);
    }

    int describe(int operand = 1, int count = 3, int np = 5) {
        return r4d_rad_layout_muse_qad(p, np, operand, &enc, sel, planes, count, &layout);
    }
    int pack(void* data, int64_t bytes) {
        return r4d_rad_relayout_muse_qad(p, 5, 1, &enc, sel, planes, 3, data, bytes);
    }
    int unpack(const void* data, int64_t bytes) {
        return r4d_rad_unrelayout_muse_qad(p, 5, 1, &enc, sel, data, bytes, planes, 3);
    }
};
}  // namespace

TEST(muse_qad_vocab_layout_bounds) {
    for (int rows : {1, 3, 202048}) {
        Weight w(rows, 202048 - rows);
        for (int np : {4, 5}) {  // logits and rank-local embedding
            REQUIRE_OK(w.describe(1, 3, np));
            REQUIRE(w.layout.tag);
            CHECK_EQ(std::strcmp(w.layout.tag, "r4d.muse_qad256"), 0);
            CHECK_EQ(w.layout.dtype, RAD_U8);
            CHECK_EQ(w.layout.rank, 2u);
            CHECK_EQ(w.layout.shape[0], rows);
            CHECK_EQ(w.layout.shape[1], 3432);
            CHECK_EQ(w.layout.align, 8);
            CHECK_EQ(w.layout.bytes, rows * 3432);
        }
    }
    CHECK_EQ(Weight(0).describe(), RAD_E_SHAPE);
    CHECK_EQ(Weight(202049).describe(), RAD_E_SHAPE);
    CHECK_EQ(Weight(1, -1).describe(), RAD_E_SHAPE);
    CHECK_EQ(Weight(3, 202046).describe(), RAD_E_SHAPE);
}

TEST(muse_qad_rejects_incompatible_planes) {
    Weight w(3);
    CHECK_EQ(w.describe(0), RAD_E_UNSUPPORTED);
    CHECK_EQ(w.describe(1, 2), RAD_E_SHAPE);
    w.p[1].ival = 6400;
    CHECK_EQ(w.describe(), RAD_E_SHAPE);
    w = Weight(3);
    std::swap(w.sel[1], w.sel[2]);
    CHECK_EQ(w.describe(), RAD_E_SHAPE);
    w = Weight(3);
    w.planes[2].shape[0] = 2;
    CHECK_EQ(w.describe(), RAD_E_SHAPE);
    w = Weight(3);
    w.planes[1].stride[0]++;
    CHECK_EQ(w.describe(), RAD_E_SHAPE);
    w = Weight(3);
    w.planes[1].dtype = RAD_BF16;
    CHECK_EQ(w.describe(), RAD_E_DTYPE);
    w = Weight(3);
    w.enc.plane[1].block[1] = 128;
    CHECK_EQ(w.describe(), RAD_E_DTYPE);
    w = Weight(3);
    rad_enc_copy_str(w.enc.scheme, "affine");
    CHECK_EQ(w.describe(), RAD_E_DTYPE);
    w = Weight(3);
    rad_enc_copy_str(w.enc.plane[2].role, "zero");
    CHECK_EQ(w.describe(), RAD_E_DTYPE);
}

TEST(muse_qad_pack_and_restore_all_plane_bits) {
    constexpr int rows = 3, bytes = rows * 3432;
    Weight w(rows, 37);
    std::array<uint8_t, rows * 3328> codes{};
    std::array<uint16_t, rows * 26> scale{}, offset{};
    for (size_t i = 0; i < codes.size(); ++i)
        codes[i] = uint8_t(53 * i + i / 3328);
    for (size_t i = 0; i < scale.size(); ++i) {
        scale[i] = uint16_t(0x2801 + i);
        offset[i] = uint16_t(0xc381 - i);
    }
    w.planes[0].data = codes.data();
    w.planes[1].data = scale.data();
    w.planes[2].data = offset.data();
    alignas(8) std::array<uint8_t, bytes> packed{};
    CHECK_EQ(w.pack(packed.data(), bytes - 1), RAD_E_SHAPE);
    REQUIRE_OK(w.pack(packed.data(), bytes));
    for (int r = 0; r < rows; ++r) {
        const auto* row = packed.data() + r * 3432;
        CHECK_EQ(std::memcmp(row, codes.data() + r * 3328, 3328), 0);
        CHECK_EQ(std::memcmp(row + 3328, scale.data() + r * 26, 52), 0);
        CHECK_EQ(std::memcmp(row + 3380, offset.data() + r * 26, 52), 0);
    }

    decltype(codes) restored_codes{};
    decltype(scale) restored_scale{}, restored_offset{};
    w.planes[0].data = restored_codes.data();
    w.planes[1].data = restored_scale.data();
    w.planes[2].data = nullptr;
    CHECK_EQ(w.unpack(packed.data(), bytes), RAD_E_SHAPE);
    CHECK_EQ(restored_codes[1], 0);
    CHECK_EQ(restored_scale[0], 0);
    w.planes[2].data = restored_offset.data();
    CHECK_EQ(w.unpack(packed.data(), bytes - 1), RAD_E_SHAPE);
    REQUIRE_OK(w.unpack(packed.data(), bytes));
    CHECK(restored_codes == codes);
    CHECK(restored_scale == scale);
    CHECK(restored_offset == offset);
}

RAD_TEST_MAIN()
