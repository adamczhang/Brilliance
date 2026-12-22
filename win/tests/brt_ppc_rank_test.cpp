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
        c.draft_hybrid = false;  /* on by default from Radiance 2.12.0; the profiles turn it off */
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
        reject([](auto& v) { v.draft_hybrid = true; }, false);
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

// Radiance 2.12.0 turned --draft-hybrid on by default. Through the real parser: not set and off
// are bound with it off, an explicit on is refused.
TEST(ppc_bound_ds1214_hybrid_default) {
    namespace id = brl::brt::ppc_identity::detail;
    const std::string base =
        "server:\n  kernels: libr4d,spechub,libref\n  process-per-card: true\n"
        "models:\n  ds:\n"
        "    model: C:/fixture/deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad\n"
        "    override-chat-template: C:/fixture/deepseek41-1214-minja.jinja\n"
        "    tp: 2\n    tp-wire: exact\n    p2p: off\n    deterministic: true\n"
        "    ngram-placement: disk\n    draft-window: fixed\n    draft-coupling: on\n"
        "    draft-verify: traversal\n";
    struct Case { const char* hybrid; bool changed, on, bound; };
    for (const Case& t : {Case{"", true, false, true},
                          Case{"    draft-hybrid: off\n", false, false, true},
                          Case{"    draft-hybrid: on\n", false, true, false}}) {
        rad::fleet::FleetConfig fc;
        REQUIRE(rad::fleet::parse(base + "    num-speculative-tokens: 5\n" + t.hybrid,
                                  "C:/fixture/profile.yaml", &fc) == RAD_OK);
        REQUIRE(fc.models.size() == 1);
        auto& c = fc.models.front().cfg;
        CHECK(id::default_hybrid_off(c) == t.changed);
        CHECK(c.draft_hybrid == t.on);
        CHECK(id::requires_binding(c));
        CHECK(rank::eligible(c) == t.bound);
        CHECK(!id::default_hybrid_off(c));
    }
    // Another model keeps upstream's default.
    rad::Config other;
    other.model = "C:/fixture/other.rad";
    other.n_spec = 5;
    CHECK(!id::default_hybrid_off(other));
    CHECK(other.draft_hybrid);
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
    c.draft_hybrid = false;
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
    reject([](auto& v) { v.draft_hybrid = true; });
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
