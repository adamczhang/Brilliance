#include "rad_test.h"
#include "build/rad_build.h"
#include "r3d_iqr.h"
#include "r3d_test_target.h"

TEST(r3d_device_tests_require_a_matching_code_object) {
    CHECK(r3d_test_target("gfx1101:xnack-", "gfx1101"));
    CHECK(r3d_test_target("gfx1100", "gfx1100,gfx1101"));
    CHECK(r3d_test_target("gfx1101", "gfx1100,gfx1101"));
    CHECK(!r3d_test_target("gfx1100", "gfx1101"));
    CHECK(!r3d_test_target("gfx1101", "gfx1100"));
    CHECK(!r3d_test_target("gfx11010", "gfx1101"));
    CHECK(r3d_test_target("gfx1102", "gfx1102"));
    CHECK(!r3d_test_target("gfx1201", "gfx1201"));
}

TEST(r3d_device_tests_accept_rdna3_gfx11_generic_on_windows) {
    /* Feature suffixes on the device name and the declared target, plus mixed target lists. */
    CHECK(r3d_test_target("gfx1102:xnack-", "gfx1102"));
    CHECK(r3d_test_target("gfx1102:xnack-", "gfx1101:sramecc+,gfx1102:xnack-"));
    CHECK(!r3d_test_target("gfx1100:sramecc+:xnack-", "gfx1101"));
    CHECK(r3d_test_target("gfx1102", "gfx1100,gfx1101,gfx1102"));

#if defined(_WIN32)
    CHECK(r3d_test_target("gfx1100", "gfx11-generic"));
    CHECK(r3d_test_target("gfx1101", "gfx11-generic"));
    CHECK(r3d_test_target("gfx1102", "gfx11-generic"));
    CHECK(r3d_test_target("gfx1102:xnack-", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1102", "gfx11-generic:xnack-"));
    CHECK(r3d_test_target("gfx1101", "gfx1100,gfx11-generic"));
    CHECK(r3d_test_target("gfx1102", "gfx1101;gfx11-generic"));
    /* No APUs and no RDNA4 on this route. */
    CHECK(!r3d_test_target("gfx1103", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1150", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1151", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1152", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1200", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1201", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx11-generic", "gfx11-generic"));
#else
    CHECK(!r3d_test_target("gfx1100", "gfx11-generic"));
    CHECK(!r3d_test_target("gfx1102", "gfx11-generic"));
#endif
}

namespace {
constexpr int columns = 256, reduction = 384, groups = reduction / 128;

void declare(rad::Registry& registry, const RadEncoding& encoding, bool factored) {
    const bool packed = rad_enc_is(&encoding, "trellis");
    const bool plain = rad_enc_is(&encoding, "plain");
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.max_tok = 2048;
    rad::Builder builder(registry, RadModelMeta{}, ctx);
    builder.set_instances(false);
    builder.set_sources([&](const std::string& name, const rad::Program&, rad::WeightSource* out) -> int {
        if (name != "w" && !(plain && name == "scale")) return RAD_E_NOTFOUND;
        out->enc = name == "w" ? encoding : rad_enc_plain(RAD_BF16);
        out->rank = 2;
        out->shape[0] = columns;
        out->shape[1] = name == "w" ? reduction : groups;
        return RAD_OK;
    });
    RadWeightDecl decl{};
    decl.rank = 2;
    decl.shape[0] = columns;
    decl.shape[1] = reduction;
    decl.dtype = encoding.plane[0].dtype;
    decl.planes = packed ? "codes,trellis,trellis.mad" : "codes";
    decl.access = RAD_ACCESS_PER_TOKEN;
    decl.group = rad_group_layer(0);
    const rad_weight weight = builder.decl_weight("w", &decl);
    decl.dtype = factored ? RAD_F32 : RAD_BF16;
    decl.shape[1] = factored ? reduction : groups;
    decl.source = plain ? nullptr : "w";
    decl.planes = plain ? "codes" : factored ? "scale,scale.col" : "scale";
    const rad_weight scale = builder.decl_weight("scale", &decl);
    REQUIRE(weight && scale);
    const rad_weight bindings[]{weight, scale};
    const RadParam params[]{RAD_RANGE("M", 1, 2048), RAD_INT("N", columns), RAD_INT("K", reduction),
                            RAD_INT("group", 128), RAD_STR("dtype", "i8a8h")};
    const auto handle = builder.decl_op("gemm_nt_q", params, 5, bindings, 2);
    REQUIRE(handle);
    const auto& bands = builder.program().op(handle)->bands;
    REQUIRE(!bands.empty());
    CHECK_EQ(bands.back().hi, 2048);
    for (const auto& band : bands) {
        const auto& resolved = band.dom[RAD_DOMAIN_DEVICE];
        REQUIRE(resolved);
        const auto* row = resolved.row->info;
        REQUIRE_EQ(std::string(row->name), packed ? "gemm_nt_q_iqr" : "gemm_nt_q_i8a8");
        REQUIRE(row->opd_shape);
        const uint32_t dtypes[]{RAD_I8, RAD_F32, RAD_I8, (uint32_t)(packed ? RAD_F32 : RAD_BF16), RAD_BF16};
        const int widths[]{reduction, groups, reduction, groups, columns};
        for (int operand = 0; operand < 7; ++operand) {
            RadOpdDesc desc{};
            REQUIRE_EQ(row->opd_shape(resolved.geom.params(), resolved.geom.n_params(), operand, &desc), RAD_OK);
            if (operand >= 5) { CHECK(desc.flags & RAD_OPD_F_ABSENT); continue; }
            CHECK(!(desc.flags & RAD_OPD_F_ABSENT));
            CHECK_EQ(desc.rank, 2u);
            CHECK_EQ(desc.dtype, dtypes[operand]);
            CHECK_EQ(desc.shape[0], operand == 2 || operand == 3 ? columns : band.hi);
            CHECK_EQ(desc.shape[1], widths[operand]);
        }
    }
    REQUIRE_EQ(builder.finish(), RAD_OK);
    const auto& codes = *builder.program().weight(weight);
    const auto& scales = *builder.program().weight(scale);
    CHECK_EQ(codes.n_sel, packed ? 3 : 1);
    CHECK_EQ(scales.n_sel, factored ? 2 : 1);
    CHECK_EQ(codes.identity, !packed);
    CHECK_EQ(scales.identity, !packed);
    CHECK_EQ(codes.stored_dtype, packed ? r3d_iqr::weight_dtype : uint32_t(RAD_I8));
    CHECK_EQ(scales.stored_dtype, !packed ? uint32_t(RAD_BF16) : factored ? r3d_iqr::scale_dtype : r3d_iqr::group_scale_dtype);
    CHECK_EQ(codes.stored_bytes, packed ? int64_t(sizeof(r3d_iqr::Header)) + rad_dtype_bytes(encoding.plane[0].dtype, columns * reduction) : columns * reduction);
    CHECK_EQ(scales.stored_bytes, factored ? (columns + groups) * 4 : columns * groups * 2);
    CHECK_EQ(scales.stored_shape[1], groups);
    CHECK_EQ(scales.decl.shape[1], factored ? reduction : groups);
}
}

TEST(r3d_iqr_registered_dense_declaration) {
    rad::Registry registry;
    REQUIRE_EQ(registry.load_plugin(R3D_IQR_FIXTURE, 0), RAD_OK);
    REQUIRE_EQ(registry.check_complete(), RAD_OK);
    declare(registry, rad_enc_plain(RAD_I8), false);
    declare(registry, rad_enc_affine(RAD_I8, RAD_BF16, 1, 128), false);
    for (auto dtype : {RAD_U3, RAD_U4, RAD_U5}) for (bool factored : {false, true}) {
        RadEncoding enc{};
        rad_enc_copy_str(enc.scheme, "trellis");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", dtype, 1, 1);
        rad_enc_add_plane(&enc, "scale", factored ? RAD_F32 : RAD_BF16, 1, factored ? 0 : 128);
        const int table = rad_enc_add_table(&enc, "trellis", RAD_I8, 65536, 1);
        enc.plane[table].block[0] = factored ? 256 : 128;
        enc.plane[table].block[1] = 1;
        rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
        if (factored) rad_enc_add_plane(&enc, "scale.col", RAD_F32, 0, 128);
        declare(registry, enc, factored);
    }
}
#ifdef R3D_WINDOWS_CATALOGUE
TEST(r3d_dflash2_window_resolves_for_dense_and_strided_queries) {
    rad::Registry registry;
    REQUIRE_EQ(registry.load_plugin(R3D_IQR_FIXTURE, 0), RAD_OK);
    REQUIRE_EQ(registry.check_complete(), RAD_OK);
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.max_tok = 4096;
    rad::Builder builder(registry, RadModelMeta{}, ctx);
    builder.set_instances(false);
    /* n_head, max_seqs and max_ctx are what a model's declaration carries: the q_len <= 16 qrow
     * band goes to attn_qrow_h128_gqa8_rep2_i8, whose scratch is sized from them at declare. */
    const RadParam params[] = { RAD_RANGE("q_len", 1, 4096), RAD_INT("head_dim", 128),
                                RAD_INT("gqa", 8), RAD_INT("block_size", 16),
                                RAD_INT("causal", 1), RAD_INT("window", 0),
                                RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
                                RAD_INT("n_head", 32), RAD_INT("max_seqs", 1),
                                RAD_INT("max_ctx", 4096) };
    for (bool strided : {false, true}) {
        const auto op = builder.decl_op(strided ? "attn_paged_qrow" : "attn_paged", params, 11, nullptr, 0);
        REQUIRE(op);
        const auto& bands = builder.program().op(op)->bands;
        REQUIRE(!bands.empty());
        CHECK_EQ(bands.back().hi, 4096);
        for (const auto& band : bands) {
            const auto& resolved = band.dom[RAD_DOMAIN_DEVICE];
            REQUIRE(resolved);
            const auto* row = resolved.row->info;
            const char* want = !strided ? "attn_window_h128_gqa8_i8kv"
                             : band.hi <= 16 ? "attn_qrow_h128_gqa8_rep2_i8" : "attn_qrow_h128_gqa8_i8kv";
            CHECK_EQ(std::string(row->name), want);
            REQUIRE(row->opd_shape);
        }
    }
    CHECK_EQ(builder.finish(), RAD_OK);
}

/* attn_paged_fp8_decode and attn_paged_fp8_prefill run attn_shim, which takes gqa 1, 2, 4 and 8
 * only. Past 8 they must not resolve at declare, or the plan is admitted and the first step is
 * refused at issue. */
TEST(r3d_attn_paged_fp8_rows_do_not_resolve_past_gqa_8) {
    rad::Registry registry;
    REQUIRE_EQ(registry.load_plugin(R3D_IQR_FIXTURE, 0), RAD_OK);
    REQUIRE_EQ(registry.check_complete(), RAD_OK);
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.max_tok = 4096;
    rad::Builder builder(registry, RadModelMeta{}, ctx);
    builder.set_instances(false);
    const RadParam params[] = { RAD_RANGE("q_len", 1, 4096), RAD_INT("head_dim", 128),
                                RAD_INT("gqa", 16), RAD_INT("block_size", 16),
                                RAD_INT("causal", 1), RAD_INT("window", 0),
                                RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "fp8_e4m3"),
                                RAD_INT("n_head", 32), RAD_INT("max_seqs", 1),
                                RAD_INT("max_ctx", 4096) };
    const auto op = builder.decl_op("attn_paged", params, 11, nullptr, 0);
    if (!op) return;
    for (const auto& band : builder.program().op(op)->bands) {
        const auto& resolved = band.dom[RAD_DOMAIN_DEVICE];
        if (!resolved) continue;
        CHECK(std::string(resolved.row->info->name).rfind("attn_paged_fp8_", 0) != 0);
    }
}
#endif
RAD_TEST_MAIN()
