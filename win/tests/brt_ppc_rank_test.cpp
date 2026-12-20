/* Windows host source. No HIP, model, process launch or environment mutation. */
#include "rad_test.h"
#include "brt/ppc_rank_win32.h"

namespace {
namespace rank = brl::brt::ppc_rank;

TEST(ppc_bound_command) {
    const char* argv[] = {"radiance", "--config", "fixture.yaml", "--ppc-rank", "0", "--check"};
    CHECK(rank::command(5, argv));
    CHECK(!rank::command(4, argv));
    CHECK(!rank::command(6, argv));
    argv[4] = "3";
    CHECK(rank::command(5, argv));
    for (auto text : {"", "+0", "-1", " 1", "2 ", "01", "4", "0,1"}) {
        argv[4] = text;
        CHECK(!rank::command(5, argv));
    }
    argv[4] = "1";
    argv[1] = "--ppc-probe";
    CHECK(!rank::command(5, argv));
}

TEST(ppc_bound_ds1214) {
    namespace id = brl::brt::ppc_identity::detail;
    for (int tp : {2, 4}) {
        rad::Config c;
        c.tp = tp;
        c.process_per_card = true;
        c.tp_wire_exact = 1;
        c.deterministic = true;
        c.p2p = rad::RAD_P2P_OFF;
        c.ngram_placement = rad::TablePlacement::Disk;
        c.model = "C:/fixture/deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";
        c.override_chat_template = "C:/fixture/deepseek41-1214-minja.jinja";
        c.kernel_hierarchy = {"libr4d", "libref"};
        c.n_spec = 0;
        REQUIRE(rank::eligible(c));
        c.expert_profile = "C:/fixture/ds41-1214-live-expert-profile-43l.json";
        CHECK(id::requires_binding(c));
        REQUIRE(rank::eligible(c));
        c.kv_cache_dtype = "fp8";
        REQUIRE(rank::eligible(c));
        c.n_spec = 5;
        c.draft_coupling = c.draft_verify_traversal = true;
        REQUIRE(rad::ppc::config_refusals(c).empty());
        CHECK(!rank::eligible(c));  // no spechub in the hierarchy
        c.kernel_hierarchy = {"libr4d", "spechub", "libref"};
        REQUIRE(rank::eligible(c));
        const auto reject = [&](auto change, bool supervisor) {
            auto bad = c;
            change(bad);
            CHECK(!rank::eligible(bad));
            CHECK(id::requires_binding(bad));
            if (supervisor) CHECK(!rad::ppc::config_refusals(bad).empty());
        };
        reject([](auto& v) { v.tp = 3; }, true);
        reject([](auto& v) { v.n_spec = 4; }, true);
        reject([](auto& v) { v.tp_wire_exact = 0; }, true);
        reject([](auto& v) { v.draft_coupling = false; }, true);
        reject([](auto& v) { v.draft_verify_traversal = false; }, true);
        reject([](auto& v) { v.draft_depth_adaptive = true; }, false);
        reject([](auto& v) { v.draft_window = rad::DraftWindow::Adaptive; }, false);
        reject([](auto& v) { v.draft_verify_block = true; }, false);
        reject([](auto& v) { v.expert_profile = "C:/fixture/other.json"; }, false);
        reject([](auto& v) { v.model = "C:/fixture/other.rad"; }, false);
        reject([](auto& v) { v.override_chat_template.clear(); }, false);
        reject([](auto& v) { v.kv_cache_dtype = "i8"; }, false);
        c.ppc_rank = tp - 1;
        std::vector<RadFileProfile> rows;
        int32_t trunk = -1;
        REQUIRE(!rank::active);
        CHECK(rank::load_expert(c, &rows, &trunk) == RAD_E_STATE);
        c.expert_profile.clear();
        CHECK(rank::eligible(c));
        CHECK(id::requires_binding(c));
        c.kv_cache_dtype = "bf16";
        CHECK(rank::eligible(c));
    }
}

TEST(ppc_bound_bakon3_dspark) {
    namespace id = brl::brt::ppc_identity::detail;
    rad::Config c;
    c.model = "C:/fixture/deepseek-v4.1-flash-1214-uncensored.rad";
    c.tp = 4;
    c.process_per_card = true;
    c.tp_wire_exact = 1;
    c.deterministic = true;
    c.p2p = rad::RAD_P2P_OFF;
    c.ngram_placement = rad::TablePlacement::Disk;
    c.kernel_hierarchy = {"libr4d", "spechub", "libref"};
    c.n_spec = 5;
    c.draft_coupling = c.draft_verify_traversal = true;
    for (const auto* kv : {"bf16", "fp8"}) {
        c.kv_cache_dtype = kv;
        REQUIRE(rank::eligible(c));
        CHECK(id::requires_binding(c));
    }
    const auto reject = [&](auto change) {
        auto bad = c;
        change(bad);
        CHECK(!rank::eligible(bad));
        CHECK(id::requires_binding(bad));
    };
    reject([](auto& v) { v.tp = 2; });
    reject([](auto& v) { v.n_spec = 4; });
    reject([](auto& v) { v.override_chat_template = "C:/fixture/deepseek41-1214-minja.jinja"; });
    reject([](auto& v) { v.expert_profile = "C:/fixture/ds41-1214-live-expert-profile-43l.json"; });
    reject([](auto& v) { v.draft_model = "C:/fixture/other.rad"; });
    reject([](auto& v) { v.kernel_hierarchy = {"libr4d", "libref"}; });
    reject([](auto& v) { v.kernel_hierarchy.insert(v.kernel_hierarchy.begin(), "pearce_r4d"); });
    reject([](auto& v) { v.draft_verify_traversal = false; });
    reject([](auto& v) { v.draft_coupling = false; });
    c.n_spec = 0;
    c.draft_coupling = c.draft_verify_traversal = false;
    c.kernel_hierarchy = {"libr4d", "libref"};
    CHECK(!rank::eligible(c));
    CHECK(id::requires_binding(c));
    c.kv_cache_dtype = "bf16";
    CHECK(!id::requires_binding(c));  // Existing undrafted launch stays available.
}

TEST(ppc_bound_decimal) {
    std::uint64_t n = 0;
    REQUIRE(rank::decimal("18446744073709551615", n));
    CHECK(n == UINT64_MAX);
    for (auto bad : {"", "01", "+1", "-1", "1 ", " 1", "0x1", "1,2", "1.0", "18446744073709551616"})
        CHECK(!rank::decimal(bad, n));
    CHECK(n == UINT64_MAX);
    CHECK(rank::decimal("0", n));
    CHECK(n == 0);
    DWORD pid = 0;
    CHECK(!rank::decimal("4294967296", pid));
}

TEST(ppc_bound_guards) {
    brl::brt::ppc_launch::U64 bytes{};
    REQUIRE(rank::gib("6.25", bytes));
    CHECK(bytes.get() == 6400ull * rad::ppc::kMiB);
    for (auto bad : {"", "0", "0.0000000001", "-1", "1.", ".1", "1.2.3", " 6", "nan", "inf",
                     "1e2", "1000001", "7 GiB"})
        CHECK(!rank::gib(bad, bytes));
}

TEST(ppc_bound_missing_evidence) {
    REQUIRE(!rank::active);
    rank::active = std::make_unique<rank::Launch>();
    rank::active->phase = rank::Launch::Phase::Observing;
    CHECK(!rank::check_model(rank::active.get(), -1, 0));
    CHECK(rank::active->rejected.load());
    CHECK(!rank::active->model_read.load());
    CHECK(!rank::active->mapping.ready());
    CHECK(!rank::stage(nullptr));
    CHECK(!rank::active->template_read.load());
    rank::active.reset();
    CHECK(rank::stage(nullptr));
}
}  // namespace

RAD_TEST_MAIN()
