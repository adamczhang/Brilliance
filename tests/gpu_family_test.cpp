/* gpu_family_test.cpp -- the GPU family table core/gpu_family.h shares between the engine's
 * device filter and the fleet.
 *
 * One engine's TP ranks may span chips of one family -- a 9060's gfx1200 beside a 9070's gfx1201:
 * the chips share the instruction set and each rank runs the code objects built for its own card,
 * so usable_devices and Fleet::group_by_arch compare families, not exact arch names. Chips of
 * different families share no kernels at all and may not share an engine. These checks hold the
 * table to that, including the fallback: a name with no known family is matched exactly.
 */
#include "rad_test.h"

#include "gpu_family.h"

#include <string>

TEST(gfx1200_and_gfx1201_are_one_family) {
    CHECK_EQ(gfx_family("gfx1200"), std::string("gfx120x"));
    CHECK_EQ(gfx_family("gfx1201"), std::string("gfx120x"));
    CHECK_EQ(gfx_family_key("gfx1200"), gfx_family_key("gfx1201"));
}

TEST(the_other_families_collapse_by_isa_subfamily) {
    CHECK_EQ(gfx_family("gfx1151"), std::string("gfx115x"));
    CHECK_EQ(gfx_family("gfx1100"), std::string("gfx110x"));
    CHECK_EQ(gfx_family("gfx1101"), std::string("gfx110x"));
    CHECK_EQ(gfx_family("gfx1030"), std::string("gfx103x"));
    CHECK_EQ(gfx_family("gfx1010"), std::string("gfx101x"));
    CHECK_EQ(gfx_family("gfx942"), std::string("gfx94x"));
    CHECK_EQ(gfx_family("gfx906"), std::string(""));
    CHECK_EQ(gfx_family("gfx90a"), std::string(""));
}

TEST(different_families_stay_apart) {
    CHECK(gfx_family_key("gfx1200") != gfx_family_key("gfx942"));
    CHECK(gfx_family_key("gfx1151") != gfx_family_key("gfx1201"));
    CHECK(gfx_family_key("gfx1151") != gfx_family_key("gfx1100"));
    CHECK(gfx_family_key("gfx1030") != gfx_family_key("gfx1100"));
    CHECK(gfx_family_key("gfx906") != gfx_family_key("gfx90a"));
}

TEST(a_generic_or_suffixed_name_maps_to_its_family) {
    CHECK_EQ(gfx_family("gfx12-generic"), std::string("gfx120x"));
    CHECK_EQ(gfx_family("gfx1200:sramecc+:xnack-"), std::string("gfx120x"));
    CHECK_EQ(gfx_family_key("gfx12-generic"), gfx_family_key("gfx1201"));
}

TEST(a_name_with_no_family_is_matched_exactly) {
    CHECK_EQ(gfx_family("znver4"), std::string(""));
    CHECK_EQ(gfx_family(""), std::string(""));
    /* The key falls back to the exact name, so two different unknown names stay apart. */
    CHECK_EQ(gfx_family_key("znver4"), std::string("znver4"));
    CHECK(gfx_family_key("znver4") != gfx_family_key("znver5"));
}

/* The loader's warning gate (core/plugin/loader.cpp) and the test helpers share brl_target_covers. */
TEST(target_covers_matches_exact_targets_and_honors_declared_features) {
    CHECK(brl_target_covers("gfx1100", "gfx1100"));
    CHECK(brl_target_covers("gfx1101", "gfx1101"));
    CHECK(brl_target_covers("gfx1102", "gfx1102"));
    CHECK(!brl_target_covers("gfx1101", "gfx1100"));
    CHECK(!brl_target_covers("gfx1102", "gfx1101"));
    CHECK(!brl_target_covers("gfx11010", "gfx1101"));
    /* HIP may append feature flags to gcnArchName; d_props strips them, but callers may not. */
    CHECK(brl_target_covers("gfx1101", "gfx1101:xnack-"));
    CHECK(brl_target_covers("gfx1102", "gfx1102:sramecc+:xnack-"));
    CHECK(!brl_target_covers("gfx1101:sramecc+:xnack-", "gfx1101"));
    CHECK(brl_target_covers("gfx1101:xnack-", "gfx1101:xnack-"));
    CHECK(!brl_target_covers("gfx1101:xnack-", "gfx1101:xnack+"));
    CHECK(!brl_target_covers("gfx1100", "gfx1101:xnack-"));
    /* Feature constraints declared on non-gfx11 tokens stay exact. */
    CHECK(brl_target_covers("gfx1201", "gfx1201"));
    CHECK(!brl_target_covers("gfx1201:sramecc+", "gfx1201"));

    /* Mixed target lists, separated by spaces, commas or semicolons. */
    CHECK(brl_target_covers("gfx1100 gfx1102", "gfx1102"));
    CHECK(brl_target_covers("gfx1101, gfx1102", "gfx1102"));
    CHECK(brl_target_covers("gfx1100;gfx1101;gfx1102", "gfx1101"));
    CHECK(!brl_target_covers("gfx1100,gfx1102", "gfx1103"));
    CHECK(!brl_target_covers("gfx1200,gfx1201", "gfx1100"));
}

TEST(target_covers_gfx11_generic_is_windows_rdna3_discrete_only) {
#if defined(_WIN32)
    CHECK(brl_target_covers("gfx11-generic", "gfx1100"));
    CHECK(brl_target_covers("gfx11-generic", "gfx1101"));
    CHECK(brl_target_covers("gfx11-generic", "gfx1102"));
    CHECK(brl_target_covers("gfx11-generic", "gfx1102:xnack-"));
    CHECK(!brl_target_covers("gfx11-generic:xnack-", "gfx1102"));
    CHECK(brl_target_covers("gfx1100 gfx11-generic", "gfx1102"));
    CHECK(brl_target_covers("gfx1101,gfx11-generic", "gfx1100"));
    CHECK(brl_target_covers("gfx1100;gfx11-generic;gfx1201", "gfx1101"));

    /* No APUs, no RDNA4, no unrelated targets. */
    CHECK(!brl_target_covers("gfx11-generic", "gfx1103"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx1150"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx1151"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx1152"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx1200"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx1201"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx11010"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx942"));
    CHECK(brl_target_covers("gfx11-generic", "gfx11-generic"));
    CHECK(!brl_target_covers("gfx1100", "gfx11-generic"));
#else
    CHECK(!brl_target_covers("gfx11-generic", "gfx1100"));
    CHECK(!brl_target_covers("gfx11-generic", "gfx1102"));
    CHECK(brl_target_covers("gfx11-generic", "gfx11-generic"));
#endif
}

RAD_TEST_MAIN()