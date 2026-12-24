/* Brilliance: the VRAM other processes hold on the serving cards (core/mem/vram_others.h): the
 * startup report's text and the settle check's verdict, on readings made up here. The live reading
 * (os::gpu_vram_holders) is Windows' and has its own check in os_gpu_test.
 *
 * The case behind it, 2026-11-22: T3 Code held about 720 MiB of the bus-32 R9700 when a four-card
 * Flash-Next server read the card, took about 256 MiB more while it loaded, and the card settled at
 * 7.28 MiB free against 263.45 MiB kept (160 MiB --gpu-headroom-mib, 103.45 MiB for later). The
 * start then failed on "step batch staging: could not reserve 12.43 MiB", naming nobody. */
#include "rad_test.h"

#include "mem/vram_budget.h"
#include "mem/vram_fit.h"
#include "mem/kv.h"
#include "mem/vram_others.h"
#include "place/host_admit.h"
#if defined(_WIN32)
#include "os/host_budget.h"
#include "place/ngram_auto.h"
#endif

#include <string>
#include <vector>

using namespace rad;

static const int64_t MiB = 1024 * 1024;

static VramHolders known(std::vector<VramHolder> p) {
    VramHolders h;
    h.known = true;
    h.procs = std::move(p);
    return h;
}

static const VramHolder kT3{ 19340, "T3 Code (Nightly).exe", 720 * MiB };
static const VramHolder kHold{ 4242, "red-linkhold.exe", 16 * MiB };

TEST(the_holders_text_names_the_largest_first_and_says_none_and_unknown_apart) {
    CHECK_EQ(vram_holders_text(VramHolders{}), std::string("unknown"));
    CHECK_EQ(vram_holders_text(known({})), std::string("none"));
    CHECK_EQ(vram_holders_text(known({ VramHolder{ 7, "x.exe", 0 } })), std::string("none"));
    CHECK_EQ(vram_holders_text(known({ kHold, kT3 })),
             std::string("T3 Code (Nightly).exe (pid 19340) 720.00 MiB, red-linkhold.exe (pid 4242) 16.00 MiB"));
    /* A process that exited between the counters and the snapshot has no name. */
    CHECK_EQ(vram_holders_text(known({ VramHolder{ 99, "", 2 * MiB } })), std::string("a process (pid 99) 2.00 MiB"));
    const VramHolders many = known({ kT3, kHold, VramHolder{ 1, "a.exe", 3 * MiB }, VramHolder{ 2, "b.exe", 1 * MiB } });
    CHECK_EQ(vram_holders_text(many, 2),
             std::string("T3 Code (Nightly).exe (pid 19340) 720.00 MiB, red-linkhold.exe (pid 4242) 16.00 MiB, "
                         "and 2 more (4.00 MiB)"));
    CHECK_EQ(vram_holders_total(many), 740 * MiB);
}

TEST(growth_counts_a_new_process_whole_and_ignores_shrinking_and_unknown_readings) {
    const VramHolders then = known({ kT3, kHold });
    VramHolder t3 = kT3;
    t3.bytes += 256 * MiB;
    VramHolder hold = kHold;
    hold.bytes -= 4 * MiB;
    const VramHolder fresh{ 555, "browser.exe", 40 * MiB };
    const std::vector<VramGrowth> g = vram_holders_grown(then, known({ t3, hold, fresh }));
    REQUIRE_EQ(g.size(), (size_t)2);
    CHECK_EQ(g[0].now.pid, (uint32_t)19340);   /* largest growth first */
    CHECK_EQ(g[0].grew, 256 * MiB);
    CHECK_EQ(g[1].now.pid, (uint32_t)555);
    CHECK_EQ(g[1].grew, 40 * MiB);
    CHECK_EQ(vram_growth_total(g), 296 * MiB);
    CHECK(vram_holders_grown(VramHolders{}, known({ t3 })).empty());
    CHECK(vram_holders_grown(then, VramHolders{}).empty());
}

TEST(the_11_22_four_card_start_is_refused_naming_t3_code) {
    VramHolder t3 = kT3;
    t3.bytes += 256 * MiB;
    /* Settled at 7.28 MiB free with 103.45 MiB kept for later: no room left; the allowance is
     * the engine's own 160 MiB; the warning's "at least 353". */
    const int64_t room = (int64_t)(7.28 * MiB) - (int64_t)(103.45 * MiB);
    const int64_t taken = (int64_t)(256.17 * MiB);   /* 263.45 MiB kept, 7.28 MiB free */
    const VramSettleVerdict v = vram_settle_verdict(3, "0000:20:00.0", room, 160 * MiB, taken, 353,
                                                    known({ kT3, kHold }), known({ t3, kHold }));
    CHECK(v.refuse);
    CHECK_EQ(v.grew, 256 * MiB);
    CHECK(has(v.message, "card 3 (0000:20:00.0): increases in other processes' VRAM charges total "
                         "256.00 MiB since the budget read the card"));
    CHECK(has(v.message, "The card has 0 B for a kernel's first launch"));
    CHECK(has(v.message, "under the 160.00 MiB this engine needs"));
    CHECK(has(v.message, "T3 Code (Nightly).exe (pid 19340) holds 976.00 MiB now, 256.00 MiB more"));
    CHECK(!has(v.message, "red-linkhold"));   /* it did not grow */
    CHECK(has(v.message, "Close it, or set its graphics preference to another GPU"));
    CHECK(has(v.message, "--gpu-headroom-mib to at least 353"));
    CHECK(has(v.message, "Startup stops here rather than fail on a later allocation"));
}

TEST(two_processes_that_grew_are_both_named) {
    VramHolder t3 = kT3;
    t3.bytes += 100 * MiB;
    const VramHolder fresh{ 555, "browser.exe", 90 * MiB };
    const VramSettleVerdict v = vram_settle_verdict(0, "0000:03:00.0", 10 * MiB, 160 * MiB, 200 * MiB, 310,
                                                    known({ kT3 }), known({ t3, fresh }));
    CHECK(v.refuse);
    CHECK(has(v.message, "T3 Code (Nightly).exe (pid 19340) holds 820.00 MiB now, 100.00 MiB more, "
                         "browser.exe (pid 555) holds 90.00 MiB now, 90.00 MiB more"));
    CHECK(has(v.message, "Close them, or set their graphics preference"));
}

TEST(no_refusal_unless_the_card_is_short_because_of_the_others) {
    VramHolder t3 = kT3;
    t3.bytes += 64 * MiB;
    const VramHolders then = known({ kT3 }), now = known({ t3 });
    /* Not short: the growth came out of the headroom and the allowance is still there. */
    VramSettleVerdict v = vram_settle_verdict(1, "0000:09:00.0", 200 * MiB, 160 * MiB, 64 * MiB, 160, then, now);
    CHECK(!v.refuse);
    CHECK_EQ(v.grew, 64 * MiB);
    CHECK(v.message.empty());
    /* Short, but 200 MiB went missing and they took 64 of it: mostly an allocation the budget does
     * not count, and the earlier warning stands. */
    v = vram_settle_verdict(1, "0000:09:00.0", 50 * MiB, 160 * MiB, 200 * MiB, 270, then, now);
    CHECK(!v.refuse);
    /* Short, and they took half of what went missing: refused. */
    v = vram_settle_verdict(1, "0000:09:00.0", 50 * MiB, 160 * MiB, 128 * MiB, 270, then, now);
    CHECK(v.refuse);
    /* Short, nobody grew. */
    v = vram_settle_verdict(1, "0000:09:00.0", 10 * MiB, 160 * MiB, 250 * MiB, 310, then, then);
    CHECK(!v.refuse);
    CHECK_EQ(v.grew, (int64_t)0);
    /* Short, readings unknown (another platform, or the counters did not answer). */
    v = vram_settle_verdict(1, "0000:09:00.0", 10 * MiB, 160 * MiB, 250 * MiB, 310, VramHolders{}, VramHolders{});
    CHECK(!v.refuse);
    /* A holding at the budget read is never refused by itself: the plan counted it (a second
     * engine on the same cards, upstream's docs/GUIDE.md through 2.4.0, section 8). */
    const VramHolder engine{ 777, "radiance.exe", 28 * 1024 * MiB };
    v = vram_settle_verdict(1, "0000:09:00.0", 300 * MiB, 160 * MiB, 0, 160, known({ engine }), known({ engine }));
    CHECK(!v.refuse);
    v = vram_settle_verdict(1, "0000:09:00.0", 10 * MiB, 160 * MiB, 250 * MiB, 310, known({ engine }),
                            known({ engine }));
    CHECK(!v.refuse);
}

TEST(the_startup_report_lists_every_card_and_is_silent_when_nothing_is_known) {
    const std::vector<int> cards{ 0, 1, 2, 3 };
    const std::vector<std::string> bdfs{ "0000:06:00.0", "0000:03:00.0", "0000:09:00.0", "0000:20:00.0" };
    const std::vector<int64_t> r160(4, 160);
    CHECK_EQ(vram_holders_report(cards, bdfs, std::vector<VramHolders>(4), r160), std::string());
    const std::string none = vram_holders_report(cards, bdfs, { known({}), known({}), known({}), known({}) }, r160);
    CHECK_EQ(none, std::string("VRAM other processes hold on the serving cards: none (card 0 (0000:06:00.0) none; "
                               "card 1 (0000:03:00.0) none; card 2 (0000:09:00.0) none; card 3 (0000:20:00.0) none)"));
    const std::string some =
        vram_holders_report(cards, bdfs, { known({}), known({}), VramHolders{}, known({ kT3, kHold }) }, r160);
    CHECK(has(some, "card 2 (0000:09:00.0) unknown"));
    CHECK(has(some, "card 3 (0000:20:00.0) 736.00 MiB: T3 Code (Nightly).exe (pid 19340) 720.00 MiB, "
                    "red-linkhold.exe (pid 4242) 16.00 MiB"));
    CHECK(has(some, "comes out of the 160 MiB --gpu-headroom-mib, and startup stops naming them"));
    /* Several cards and no card of its own yet: the line says how to keep more on the busy one. */
    CHECK(has(some, "can keep more free on its own with memory.card-headroom-mib, {CARD: MiB}"));
}

/* Brilliance (issue #1): with memory.card-headroom-mib naming one card, the report gives each
 * card's own reserve and no longer suggests the key. One card: no per-card hint. */
TEST(the_startup_report_gives_each_cards_own_reserve) {
    const std::vector<int> cards{ 0, 1 };
    const std::vector<std::string> bdfs{ "0000:03:00.0", "0000:07:00.0" };
    const std::string s = vram_holders_report(cards, bdfs, { known({ kHold }), known({ kT3 }) }, { 160, 1536 },
                                              { false, true });
    CHECK(has(s, "comes out of each card's reserve (card 0 160 MiB, card 1 1536 MiB "
                 "(memory.card-headroom-mib))"));
    CHECK(!has(s, "can keep more free on its own"));
    const std::string one = vram_holders_report({ 0 }, { "0000:03:00.0" }, { known({ kT3 }) }, { 160 });
    CHECK(has(one, "comes out of the 160 MiB --gpu-headroom-mib"));
    CHECK(!has(one, "memory.card-headroom-mib"));
}

/* On a start of several cards the refusal's advice is the card's own reserve, not a headroom that
 * every card would pay. */
TEST(a_multi_card_refusal_names_the_cards_own_reserve) {
    VramHolder t3 = kT3;
    t3.bytes += 1100 * MiB;
    const VramSettleVerdict v = vram_settle_verdict(1, "0000:07:00.0", 10 * MiB, 160 * MiB, 1130 * MiB, 1290,
                                                    known({ kT3 }), known({ t3 }), true);
    CHECK(v.refuse);
    CHECK(has(v.message, "set memory.card-headroom-mib to {1: 1290} to leave other processes that much "
                         "more room on this card alone, while the other cards keep theirs"));
    CHECK(!has(v.message, "--gpu-headroom-mib"));
}

TEST(cards_with_no_address_are_not_read) {
    /* The host backend's cards have no PCI address: nothing is read, everything is unknown, and
     * the engine logs nothing. */
    const std::vector<VramHolders> h = read_vram_holders({ "", "" });
    REQUIRE_EQ(h.size(), (size_t)2);
    CHECK(!h[0].known);
    CHECK(!h[1].known);
    CHECK(read_vram_holders({}).empty());
}

/* ---- issue #22: other processes the free reading did not show ---------------------------------
 *
 * negbie's RX 9070 XT (16 GB, German Windows, iGPU off, so the card at 0000:03:00.0 drives the
 * display), minicpm5-2b-1card on 0.4.6: Windows' counters had dwm.exe 551 MiB, firefox.exe 492 MiB,
 * explorer.exe 152 MiB and others at 1.73 GiB on the card, but the budget's `already held`
 * (capacity - free) was 1.01 GiB, the same as on the tester's other card, where others held
 * 2.55 MiB. Claimable came to 14.43 GiB with an 11.75 GiB cache (8 x 32K, 100% of the worst case),
 * and the cache's backing failed at startup. */
static const int64_t kCap9070 = 16304 * MiB;               /* 15.92 GiB, what the card reports */
static const int64_t kHeld22  = (int64_t)(1.01 * 1024) * MiB;
static VramHolders issue22_display_card(int64_t self) {
    VramHolders h = known({ VramHolder{ 1204, "dwm.exe", 551 * MiB }, VramHolder{ 8812, "firefox.exe", 492 * MiB },
                            VramHolder{ 6640, "explorer.exe", 152 * MiB }, VramHolder{ 9120, "SearchHost.exe", 290 * MiB },
                            VramHolder{ 7004, "ShellExperienceHost.exe", 287 * MiB } });
    h.self = self;
    return h;
}

static VramHolders issue30_capture() {
    auto h = known({{1, "sunshine.exe", 21637 * MiB}, {2, "dwm.exe", 1500 * MiB},
                    {3, "other", 5883 * MiB}});
    h.self = 183 * MiB;
    return h;
}

TEST(issue30_shared_process_charges_are_bounded_only_with_credible_adapter_evidence) {
    const int64_t cap = 32625 * MiB, held = 1075 * MiB;
    auto h = issue30_capture();
    const auto raw = vram_holders_total(h);
    CHECK_EQ(raw, 29020 * MiB);
    for (int64_t bad : {int64_t(-1), int64_t(0), h.self - 1, h.self, cap + 1, cap}) {
        h.adapter = bad;
        CHECK_EQ(vram_held_call(cap, cap - held, h).hidden, raw);
    }
    h.adapter = h.self + 5 * 1024 * MiB;
    const auto c = vram_held_call(cap, cap - held, h);
    CHECK_EQ(c.others, 5 * 1024 * MiB + kVramHiddenSlack);
    CHECK_EQ(c.hidden, c.others);
    CHECK_EQ(c.measured, held);
    CHECK_EQ(vram_holders_total(h), raw);
    CHECK_EQ(vram_holders_total(h, cap), c.hidden);
    CHECK_EQ(vram_held_call(cap, 128 * MiB, h).measured, cap - 128 * MiB);
    auto display = issue22_display_card(183 * MiB);
    display.adapter = display.self + 1772 * MiB;
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, display).hidden, 1772 * MiB);
}

/* The first process of a launch that changed its shape holds a little of each card: counted once, whether
 * the free reading has it or not. An R9700: 0.86 GiB no counter names, this rank 183 MiB, that process 190. */
TEST(the_first_process_of_a_launch_that_changed_its_shape_is_counted) {
    const int64_t cap = 32625 * MiB, reserve = 881 * MiB, own = 183 * MiB, first = 190 * MiB;
    VramHolders h;
    h.known = true;
    h.self = own;
    h.procs = { { 77, "radiance.exe", first } };
    const StayedCard c{ "0000:20:00.0", first, reserve };
    const auto with = vram_held_call(cap, cap - reserve - own - first, h);
    const auto without = vram_held_call(cap, cap - reserve - own, h);
    CHECK_EQ(with.hidden, (int64_t)0);
    CHECK_EQ(without.hidden, (int64_t)0);   /* too small for the sizes to say */
    CHECK_EQ(stayed_unseen(c, with), (int64_t)0);
    CHECK_EQ(stayed_unseen(c, without), first);
    /* Counted already with everything else the reading left out. */
    h.procs.push_back({ 78, "firefox.exe", 2000 * MiB });
    const auto display = vram_held_call(cap, cap - reserve - own, h);
    CHECK_EQ(display.hidden, 2190 * MiB);
    CHECK_EQ(stayed_unseen(c, display), (int64_t)0);
    CHECK_EQ(stayed_unseen({ c.bdf, 0, reserve }, without), (int64_t)0);
    /* The words between the two processes. */
    const auto back = stayed_parse(stayed_text({ c, { "0000:03:00.0", 5, 6 } }) + ";junk;0000:06:00.0=7;=1/2;x=1/2z;x=-1/2");
    REQUIRE_EQ(back.size(), (size_t)2);
    CHECK_EQ(back[0].bdf, c.bdf);
    CHECK_EQ(back[0].held, first);
    CHECK_EQ(back[0].base, reserve);
    CHECK_EQ(back[1].bdf, std::string("0000:03:00.0"));
    CHECK_EQ(back[1].base, (int64_t)6);
    CHECK(stayed_parse("").empty());
}

TEST(issue30_the_process_sum_is_diagnostic_and_only_the_bounded_charge_reaches_the_budget) {
    auto h = issue30_capture();
    Config cfg;
    cfg.max_seqs = 1;
    cfg.max_ctx = 32768;
    cfg.gpu_headroom_mib = 96;
    VramFacts f;
    f.capacity = 32625 * MiB;
    const int64_t free = f.capacity - 1075 * MiB;
    // Synthetic fixed costs reproduce the reported 527 MiB before 3.37 GiB of weights.
    f.arena = 1891 * MiB;
    f.statics = 3451 * MiB;
    f.kv_ceiling = f.kv_one = 512 * MiB;
    const auto missing = vram_held_call(f.capacity, free, h);
    f.others_hidden = missing.hidden;
    f.free = free - missing.hidden;
    VramBudget refused;
    REQUIRE_EQ(vram_budget_trial(cfg, {f}, &refused), RAD_E_NOMEM);
    CHECK_EQ(refused.claimable, 527 * MiB);
    CHECK(has(missing.why, "No usable same-sample adapter total"));
    CHECK(!has(missing.why, "capped at"));

    // The reported desktop figure alone is insufficient. Supply a same-sample adapter here.
    h.adapter = h.self + 5120 * MiB;
    const auto bounded = vram_held_call(f.capacity, free, h);
    CHECK_EQ(bounded.others, vram_holders_total(h, f.capacity));  // machine report
    CHECK_EQ(bounded.hidden, 5184 * MiB);
    f.others_hidden = bounded.hidden;
    f.free = free - bounded.hidden;
    VramBudget b;
    REQUIRE_OK(vram_budget_trial(cfg, {f}, &b));
    CHECK_EQ(b.already_held, 1075 * MiB + bounded.hidden);
    CHECK_EQ(b.claimable, refused.claimable + missing.hidden - bounded.hidden);
    CHECK_EQ(b.headroom, 96 * MiB);
    CHECK_EQ(b.statics, f.statics);
    CHECK_EQ(b.kv, f.kv_one);
    CHECK(has(bounded.why, "process sum of 28.34 GiB is capped at 5.06 GiB"));
    CHECK(has(bounded.why, "plus 64.00 MiB sampling allowance"));
    const auto report = vram_holders_report({0}, {""}, {h}, {96});
    CHECK(has(report, "28.34 GiB: sunshine.exe"));
    CHECK(has(report, "See 'already held' for the budget charge"));
    CHECK(!has(report, "The budget counts it as already held"));
    const auto hint = vram_others_nomem_hint({RAD_E_NOMEM, true}, {0}, {""}, {h});
    CHECK(has(hint, "process sum 28.34 GiB"));
    CHECK(has(hint, "adapter total"));
}

TEST(issue30_overlapping_process_growth_does_not_change_the_launch_allowance) {
    auto before = issue30_capture();
    before.adapter = before.self + 5120 * MiB;
    auto now = before;
    now.procs.front().bytes += 256 * MiB;
    const auto settle = [&](int64_t room) {
        return vram_settle_verdict(0, "", room, 160 * MiB, 256 * MiB, 416, before, now);
    };
    CHECK(!settle(160 * MiB).refuse);
    const auto short_card = settle(159 * MiB);
    CHECK(short_card.refuse);
    CHECK_EQ(short_card.grew, 256 * MiB);
    CHECK(has(short_card.message, "These charges can overlap"));
    CHECK(has(short_card.message, "sunshine.exe"));
}

TEST(issue22_others_hidden_from_the_free_reading_are_counted_on_top) {
    const VramHolders h = issue22_display_card(kHeld22);   /* this process: what the reading covers */
    CHECK_EQ(vram_holders_total(h), 1772 * MiB);           /* 1.73 GiB */
    const VramHeldCall c = vram_held_call(kCap9070, kCap9070 - kHeld22, h);
    CHECK_EQ(c.measured, kHeld22);
    CHECK_EQ(c.own, kHeld22);
    CHECK_EQ(c.others, 1772 * MiB);
    CHECK_EQ(c.hidden, 1772 * MiB);                        /* every byte the others hold */
    CHECK(has(c.why, "so the reading left them out and the 1.73 GiB they hold is counted on top"));
    CHECK(has(c.why, "2.74 GiB counted"));
    /* As an R9700's counters read (disp22's F check): this process at 183 MiB of the 1.04 GiB
     * measured, the rest a driver reserve no counter shows. Still all of the others: what they hold
     * is not shrunk by the reserve. */
    const VramHeldCall r = vram_held_call(kCap9070, kCap9070 - kHeld22, issue22_display_card(183 * MiB));
    CHECK_EQ(r.hidden, 1772 * MiB);
    /* Counters that miss this process altogether see the others beyond the reading too. */
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, issue22_display_card(0)).hidden, 1772 * MiB);
    /* A lighter desktop, under the reserve: the sizes cannot tell (183 + 703 MiB < 1.01 GiB), but
     * dwm.exe on the card says it drives the display, and all of it is counted. */
    VramHolders light = known({ VramHolder{ 1204, "DWM.exe", 551 * MiB }, VramHolder{ 6640, "explorer.exe", 152 * MiB } });
    light.self = 183 * MiB;
    const VramHeldCall l = vram_held_call(kCap9070, kCap9070 - kHeld22, light);
    CHECK_EQ(l.hidden, 703 * MiB);
    CHECK(has(l.why, "the card drives a display (dwm.exe holds 551.00 MiB of it)"));
    /* The same sizes on a card with no compositor (an app's GPU preference set to a compute card)
     * cannot be told from a reading that includes them: not added. */
    VramHolders app = known({ VramHolder{ 19340, "T3 Code (Nightly).exe", 703 * MiB } });
    app.self = 183 * MiB;
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, app).hidden, (int64_t)0);
    /* A dwm.exe instance holding nothing on a card (as on every R9700 here) is not a display. */
    VramHolders idle = known({ VramHolder{ 24948, "dwm.exe", 0 }, VramHolder{ 4, "System", 3 * MiB } });
    idle.self = 183 * MiB;
    CHECK_EQ(vram_held_call(kCap9070, kCap9070 - kHeld22, idle).hidden, (int64_t)0);
}

TEST(others_the_free_reading_already_includes_are_not_counted_twice) {
    /* The 11-22 R9700 case: T3 Code's 720 MiB on bus 32 was in the free reading, so measured
     * covers this process plus it. The plan must not shrink. */
    VramHolders h = known({ kT3, kHold });
    h.self = 1024 * MiB;
    const int64_t cap = 32 * 1024 * MiB;
    const int64_t measured = 1024 * MiB + 736 * MiB + 200 * MiB;   /* + what the driver holds for nobody */
    const VramHeldCall c = vram_held_call(cap, cap - measured, h);
    CHECK_EQ(c.hidden, (int64_t)0);
    CHECK(has(c.why, "already covers the 736.00 MiB other processes hold"));
    /* Within the slack, the counters' and the reading's noise adds nothing either. */
    const VramHeldCall s = vram_held_call(cap, cap - (1024 + 736 - 40) * MiB, h);
    CHECK_EQ(s.hidden, (int64_t)0);
    /* And past it, a counter that over-reads this process adds what the others hold, no more. */
    VramHolders tiny = known({ VramHolder{ 77, "dwm.exe", 3 * MiB } });
    tiny.self = 1600 * MiB;
    CHECK_EQ(vram_held_call(cap, cap - 1024 * MiB, tiny).hidden, 3 * MiB);
}

TEST(no_other_process_or_no_counters_changes_nothing) {
    VramHolders none = known({});
    none.self = 900 * MiB;
    const VramHeldCall c = vram_held_call(kCap9070, kCap9070 - kHeld22, none);
    CHECK_EQ(c.hidden, (int64_t)0);
    CHECK_EQ(c.measured, kHeld22);
    CHECK(has(c.why, "no other process holds any of it"));
    const VramHeldCall u = vram_held_call(kCap9070, kCap9070 - kHeld22, VramHolders{});
    CHECK_EQ(u.hidden, (int64_t)0);
    CHECK(u.why.empty());                                  /* unknown: nothing to log */
    CHECK_EQ(vram_held_call(0, 0, issue22_display_card(kHeld22)).hidden, (int64_t)0);
}

/* The #22 card's budget: the same facts with and without the hidden 1.73 GiB. */
static Config issue22_config() {
    Config c;
    c.vram_weights_mib = 0;
    c.vram_kv_mib = 0;
    c.gpu_headroom_mib = 96;
    c.host_pool_mib = 0;
    c.max_seqs = 8;
    c.max_ctx = 32768;
    return c;
}
static VramFacts issue22_facts(int64_t hidden) {
    VramFacts f{};
    f.capacity = kCap9070;
    f.free = kCap9070 - kHeld22 - hidden;   /* the engine takes the hidden part off free */
    f.others_hidden = hidden;
    f.arena = 380 * MiB;
    f.statics = 2662 * MiB;
    f.kv_ceiling = 12032 * MiB;             /* 11.75 GiB: 8 sequences at 32K */
    f.kv_one = 1504 * MiB;
    return f;
}

TEST(issue22_budget_counts_the_larger_figure_and_shrinks_the_cache_to_fit) {
    Config before = issue22_config();
    VramBudget b0;
    CHECK_OK(vram_budget_trial(before, { issue22_facts(0) }, &b0));
    CHECK_EQ(b0.kv, b0.kv_ceiling);                        /* 100% of the worst case, as reported */
    CHECK_EQ(b0.others_hidden, (int64_t)0);
    CHECK(has(b0.report, "measured: driver context, code objects, anything else resident"));

    Config after = issue22_config();
    VramBudget b;
    CHECK_OK(vram_budget_trial(after, { issue22_facts(1772 * MiB) }, &b));
    CHECK_EQ(b.already_held, kHeld22 + 1772 * MiB);
    CHECK_EQ(b.others_hidden, 1772 * MiB);
    CHECK_EQ(b.claimable, b0.claimable - 1772 * MiB);
    /* The cache gives up full-length sequences, not the start: still at least one of them. */
    CHECK(b.kv < b.kv_ceiling);
    CHECK(b.kv >= 1504 * MiB);
    CHECK(after.vram_kv_mib * MiB + after.vram_weights_mib * MiB <= b.claimable);
    CHECK(has(b.report, "1.01 GiB measured + 1.73 GiB other processes hold beyond the free reading"));
    CHECK(has(b.report, "the free reading left them out"));
}

TEST(issue22_a_card_too_full_for_the_fixed_costs_says_what_others_hold) {
    Config c = issue22_config();
    VramBudget b;
    CHECK_EQ(vram_budget_trial(c, { issue22_facts(14 * 1024 * MiB) }, &b), RAD_E_NOMEM);
    CHECK(has(b.report, "other processes hold beyond the free reading"));
}

TEST(declare_before_the_budget_read_only_names_known_holders_on_the_failing_devices) {
    const std::vector<int> cards{ 3, 1 };
    const std::vector<std::string> bdfs{ "", "0000:09:00.0" };
    const std::string s = vram_others_nomem_hint({RAD_E_NOMEM, true}, cards, bdfs, { VramHolders{}, known({ kT3 }) });
    CHECK(has(s, "out of VRAM with other processes holding some of it: card 1 (0000:09:00.0) "
                 "720.00 MiB: T3 Code (Nightly).exe (pid 19340) 720.00 MiB"));
    CHECK(!has(s, "card 3"));
    CHECK(vram_others_nomem_hint({RAD_E_NOMEM, true}, cards, { "", "" }, read_vram_holders({ "", "" })).empty());
}

TEST(issue22_out_of_memory_names_the_other_processes_and_what_to_do) {
    const std::string s = vram_others_nomem_hint({RAD_E_NOMEM, true}, { 0, 1 },
                                                 { "0000:03:00.0", "0000:0b:00.0" },
                                                 { issue22_display_card(kHeld22), known({}) });
    CHECK(has(s, "card 0 (0000:03:00.0) 1.73 GiB: dwm.exe (pid 1204) 551.00 MiB"));
    CHECK(!has(s, "card 1"));
    CHECK(has(s, "--max-num-seqs"));
    CHECK(has(s, "graphics preference to another GPU"));
    CHECK(vram_others_nomem_hint({RAD_E_NOMEM, true}, { 0 }, { "0000:03:00.0" }, { known({}) }).empty());
    CHECK(vram_others_nomem_hint({RAD_E_NOMEM, true}, { 0 }, { "0000:03:00.0" }, { VramHolders{} }).empty());
}

/* A tester's four-card start (2026-12-19): rank 3 stopped on "host memory check [commit]: ... room for
 * pins: 0.00 GiB" while two desktop applications held 1.46 GiB of its card, and nothing in the refusal
 * named them. The note names them per card, beside the refusal and not as its cause. */
TEST(a_host_refusal_names_other_processes_vram_per_card_as_context) {
    const std::vector<int> cards{ 0, 1, 2, 3 };
    const std::vector<std::string> bdfs{ "0000:03:00.0", "0000:06:00.0", "0000:09:00.0", "0000:0c:00.0" };
    const VramHolders busy = known({ VramHolder{ 9002, "chrome.exe", 395 * MiB },
                                     VramHolder{ 9001, "Cherry Studio.exe", 1100 * MiB } });
    const std::string s = vram_others_host_note(cards, bdfs, { known({}), known({}), VramHolders{}, busy });
    CHECK(has(s, "Other programs hold VRAM on this start's cards, per Windows' counters: card 3 "
                 "(0000:0c:00.0) 1.46 GiB: Cherry Studio.exe (pid 9001) 1.07 GiB, chrome.exe (pid 9002) "
                 "395.00 MiB."));
    CHECK(!has(s, "card 0"));
    CHECK(!has(s, "card 2"));
    CHECK(has(s, "counts host memory, not VRAM, so they are context, not a figure in it"));
    CHECK(has(s, "graphics preference to another GPU"));
    CHECK(has(s, "memory.card-headroom-mib, {CARD: MiB}"));
    CHECK(has(s, "gpu-headroom-mib on every card."));
    /* Two held cards: one entry each, summed per card, in rank order. */
    const std::string two = vram_others_host_note(cards, bdfs, { known({ kT3, kHold }), known({}), known({}), busy });
    CHECK(has(two, "card 0 (0000:03:00.0) 736.00 MiB: T3 Code (Nightly).exe (pid 19340) 720.00 MiB, "
                   "red-linkhold.exe (pid 4242) 16.00 MiB; card 3 (0000:0c:00.0) 1.46 GiB"));
    /* Nothing known to be held: no note. Unknown is not "none", and is not named either. */
    CHECK(vram_others_host_note(cards, bdfs, { known({}), known({}), known({}), known({}) }).empty());
    CHECK(vram_others_host_note(cards, bdfs, { VramHolders{}, VramHolders{}, VramHolders{}, VramHolders{} }).empty());
    CHECK(vram_others_host_note({}, {}, {}).empty());
    CHECK(vram_others_host_note({ 0 }, { "" }, { known({ VramHolder{ 7, "x.exe", 0 } }) }).empty());
    /* A process-per-card rank holds one card: its note names that card alone. */
    CHECK(has(vram_others_host_note({ 0 }, { "0000:0c:00.0" }, { busy }),
              "card 0 (0000:0c:00.0) 1.46 GiB: Cherry Studio.exe"));
#if defined(_WIN32)
    /* The refusal the note goes beside: commit room for the store and the loader, none for the pins.
     * Its figures are host RAM, commit and the pin cap; no VRAM reading enters them. */
    HostAdmitIn in;
    in.avail = 64 * 1024 * MiB;
    in.ram_store = 8 * 1024 * MiB;
    in.commit_avail = in.ram_store + in.misc;
    in.pins = 512 * MiB;
    const auto o = host_admit(in);
    REQUIRE(!o.ok);
    CHECK(has(o.why, "host memory check [commit]"));
    CHECK(has(o.why, "room for pins: 0.00 GiB"));
#endif
}

TEST(issue29_only_a_vram_shortfall_names_the_other_processes) {
    const auto hint = [](StartupStatus status, const VramHolders& holders) {
        return vram_others_nomem_hint(status, {0}, {"0000:09:00.0"}, {holders});
    };
    const auto busy = issue22_display_card(kHeld22);
    HostAdmitIn in;
    in.pins = 8 * 1024 * MiB;
    in.avail = kHostRamFloor + in.misc + in.pins - MiB;
    in.commit_avail = 32 * 1024 * MiB;
    in.pin_cap = in.pins;
    const auto floor = host_admit(in);
    REQUIRE(!floor.ok);
    CHECK_EQ(floor.left, kHostRamFloor - MiB);
    CHECK(hint(floor.ok ? RAD_OK : RAD_E_NOMEM, busy).empty());

    in.avail += MiB;
    REQUIRE(host_admit(in).ok);
    in.pin_cap -= MiB;
    const auto pins = host_admit(in);
    REQUIRE(!pins.ok);
    CHECK(hint(pins.ok ? RAD_OK : RAD_E_NOMEM, busy).empty());

    VramBudget budget;
    const int st = vram_budget_trial(issue22_config(), {issue22_facts(14 * 1024 * MiB)}, &budget);
    REQUIRE(st == RAD_E_NOMEM);
    CHECK(has(hint({st, true}, busy), "dwm.exe"));
    CHECK(hint({st, true}, known({})).empty());
    CHECK(hint({RAD_E_INVAL, true}, busy).empty());
}

struct DisplayCard {
    Config cfg;
    WeightFootprint weights;
    VramFacts facts;
    std::vector<KVGroupInfo> groups{KVGroupInfo{}};
    std::string notice;
    bool try_ram = false;
    int64_t others;

    DisplayCard(bool qwen, int64_t held) : others(held) {
        cfg.placement = "expert_tiered";
        cfg.gpu_memory_mib = 14336;
        cfg.host_pool_mib = qwen ? 8960 : 6144;
        cfg.max_seqs = 2;
        cfg.max_ctx = qwen ? 65536 : 32768;
        cfg.max_tok = 2048;
        cfg.n_spec = 0;
        weights.routed = true;
        weights.experts = (qwen ? 15503 : 11725) * MiB;
        weights.expert_spare = 68 * MiB;
        weights.expert_unit_max = 2 * MiB;
        weights.expert_layer_max = (qwen ? 388 : 245) * MiB;
        weights.layer_unit_max = 4 * MiB;
        facts.capacity = 16384 * MiB;
        facts.free = facts.capacity - held - (qwen ? 1055 : 1065) * MiB;
        facts.arena = (qwen ? 670 : 777) * MiB;
        facts.staging = (qwen ? 57 : 49) * MiB;
        facts.queue_scratch = 198 * MiB;
        facts.statics = (qwen ? 2601 : 2212) * MiB;
        facts.experts = weights.experts;
        facts.expert_layer_max = qwen ? weights.expert_layer_max : 0;
        facts.expert_floor = expert_vram_floor(weights, cfg.host_pool_mib * MiB);
        facts.lends = true;
        KVGroupInfo group;
        group.decl.dtype = RAD_BF16;
        group.layers = {0};
        group.decl.kind = RAD_KV_LINEAR;
        group.decl.n_head_kv = 1;
        group.decl.state_dim[0] = 512;
        group.decl.state_dim[1] = qwen ? 128000 : 6240;
        groups.push_back(group);
        group.decl.kind = RAD_KV_FULL;
        group.block_size = qwen ? 4 : 16;
        group.bytes_per_block = qwen ? 43840 : 266240;
        groups.push_back(group);
        group.decl.kind = RAD_KV_WINDOW;
        group.block_size = 16;
        group.decl.window = 2048;
        group.bytes_per_block = qwen ? 41600 : 166400;
        groups.push_back(group);
        if (!qwen) {
            group.decl.window = 1024;
            group.bytes_per_block = 1331200;
            groups.push_back(group);
        }
    }

    bool cache(const Config& trial, VramFacts& candidate) const {
        KVManager probe;
        if (probe.plan_groups(groups, trial) < 0) return false;
        candidate.kv_fixed = probe.fixed_bytes();
        candidate.kv_ceiling = probe.ceiling(trial.max_ctx);
        candidate.kv_one = probe.pool_mib_for_tokens(trial.max_ctx, (candidate.kv_ceiling + MiB - 1) / MiB) * MiB;
        return candidate.kv_one > 0;
    }

    int fit(bool disk = true) {
        if (!cache(cfg, facts)) return RAD_E_INVAL;
        return fit_busy_card(cfg, facts, weights, others, disk,
            [&](const Config& trial, VramFacts& candidate) { return cache(trial, candidate); }, &notice, &try_ram);
    }
};

TEST(issue28_busy_display_card_preserves_the_profile_then_uses_bounded_disk) {
    for (bool qwen : {false, true}) {
        for (int held : {0, 1, 4, 5, 8}) {
            DisplayCard card(qwen, held * 1024 * MiB);
            const Config requested = card.cfg;
            CHECK_OK(card.fit());
            VramBudget budget;
            CHECK_OK(vram_budget_trial(card.cfg, {card.facts}, &budget));
            std::fprintf(stderr, "issue28 %s held=%d GiB: %lld x %lld, disk=%d, experts=%lld MiB, KV=%lld MiB\n",
                         qwen ? "Qwen4" : "Inkling", held, (long long)card.cfg.max_seqs,
                         (long long)card.cfg.max_ctx, (int)card.cfg.weights_disk_tier,
                         (long long)(budget.experts / MiB), (long long)(budget.kv / MiB));
            CHECK(budget.experts >= card.facts.expert_floor);
            CHECK(budget.kv >= std::min(card.facts.kv_one, card.facts.kv_ceiling));
            CHECK_EQ(card.cfg.host_pool_mib, requested.host_pool_mib);
            CHECK_EQ(card.cfg.gpu_memory_mib, requested.gpu_memory_mib);
            CHECK_EQ(card.cfg.max_seqs, held <= 1 ? 2 : 1);
            CHECK_EQ(card.cfg.weights_disk_tier, held >= 4);
            CHECK_EQ(card.try_ram, held >= 4);
            CHECK_EQ(card.notice.empty(), held <= 1);
            CHECK_EQ(has(card.notice, "much slower"), held >= 4);
            CHECK(card.cfg.max_ctx >= 16384 && card.cfg.max_ctx <= requested.max_ctx);
            if (held < 8 || !qwen) CHECK_EQ(card.cfg.max_ctx, requested.max_ctx);
        }
    }
}

// A packed file tier, including a relaid expert and alignment padding. No weights allocated.
static Plan overflow_plan(int64_t bytes) {
    Plan p;
    p.dynamic = true;
    for (int i = 0; i < 3; ++i) {
        MoveUnit unit;
        unit.access = RAD_ACCESS_CONDITIONAL;
        unit.layer = 0;
        unit.expert = i;
        unit.tier = i == 0 ? Tier::HostPinned : Tier::SSD;
        unit.file_relaid = i == 2;
        unit.bytes = i == 1 ? MiB : bytes - MiB - 1;
        p.units.push_back(unit);
    }
    p.disk_units = 2;
    p.disk_bytes = bytes;
    return p;
}

TEST(issue28_fits_the_whole_drive_tier_or_keeps_disk_at_the_host_floor) {
    const int64_t bytes = 1524 * MiB + RAD_ALIGN_UNIT;
    for (bool late : {false, true}) {
        DisplayCard card(true, 4188 * MiB);
        REQUIRE_OK(card.fit());
        REQUIRE(card.try_ram);
        auto rank = card.cfg;
        Plan p = overflow_plan(bytes);
        fit_expert_ram(card.cfg, rank, p);
        CHECK_EQ(card.cfg.expert_ram_mib, 1525);
        CHECK_EQ(rank.expert_ram_mib, card.cfg.expert_ram_mib);
        CHECK_EQ(p.ram_budget, 1525 * MiB);
        CHECK_EQ(p.ram_bytes, bytes);
        CHECK_EQ(p.ram_units, 2);
        CHECK_EQ(p.disk_bytes, 0);
        CHECK_EQ(p.expert_tiers().n[3], 0);
        CHECK(!p.units[0].ram_held && p.units[1].ram_held && p.units[2].ram_held);
        CHECK(p.dynamic && !card.cfg.deterministic);
        HostAdmitIn in;
        in.pins = rank.host_pool_total_mib() * MiB;
        in.ram_store = p.ram_budget;
        in.relay_scratch = 8 * RAD_PLACE_FILE_WINDOW_BYTES;
        in.commit_avail = 64 * 1024 * MiB;
        in.avail = in.pins + in.ram_store + in.relay_scratch + in.misc + kHostRamFloor;
        REQUIRE(host_admit(in).ok);  // exactly 6 GiB free
        if (late) {
            // After the sweep the pool has already been charged and the store size is exact.
            in.pinned_now = in.pins;
            in.pins = 0;
            in.ram_store = p.ram_bytes;
            in.avail = in.ram_store + in.relay_scratch + in.misc + kHostRamFloor;
            REQUIRE(host_admit(in).ok);
        }
        --in.avail;
        REQUIRE(!host_admit(in).ok);
        CHECK(drop_fit_expert_ram(card.cfg, rank, p, card.notice));
        CHECK(has(card.notice, "6 GiB free"));
        CHECK(has(card.notice, "from disk instead"));
        CHECK_EQ(card.cfg.expert_ram_mib, 0);
        CHECK_EQ(rank.expert_ram_mib, 0);
        CHECK(!card.cfg.given.count("--expert-ram-mib"));
        CHECK(card.cfg.weights_disk_tier && p.dynamic);
        CHECK_EQ(p.ram_budget, 0);
        CHECK_EQ(p.ram_bytes, 0);
        CHECK_EQ(p.ram_units, 0);
        CHECK_EQ(p.disk_bytes, bytes);
        CHECK_EQ(p.expert_tiers().n[3], 2);
        CHECK(!drop_fit_expert_ram(card.cfg, rank, p, card.notice));
    }
}

TEST(issue28_explicit_store_or_disk_settings_win) {
    for (int mib : {0, 256}) {
        DisplayCard card(true, 4188 * MiB);
        card.cfg.expert_ram_mib = mib;
        card.cfg.given["--expert-ram-mib"] = "command line";
        card.cfg.given["--placement"] = "command line";
        REQUIRE_OK(card.fit());
        CHECK(!card.try_ram);
        CHECK_EQ(card.cfg.placement, "expert_tiered");
        auto rank = card.cfg;
        Plan p = overflow_plan(1525 * MiB);
        fit_expert_ram(card.cfg, rank, p);
        CHECK(!drop_fit_expert_ram(card.cfg, rank, p, card.notice));
        CHECK_EQ(card.cfg.expert_ram_mib, mib);
        CHECK_EQ(rank.expert_ram_mib, mib);
        CHECK_EQ(p.disk_units, 2);
        CHECK(!has(card.notice, "from disk instead"));
    }
    DisplayCard disk(true, 4188 * MiB);
    disk.cfg.weights_disk_tier = true;
    disk.cfg.given["--weights-disk-tier"] = "command line";
    disk.facts.expert_floor = expert_vram_floor_disk(disk.weights, disk.cfg.host_pool_mib * MiB);
    REQUIRE_OK(disk.fit());
    CHECK(!disk.try_ram);
}

TEST(issue28_shrinks_slots_before_context_and_context_before_disk) {
    DisplayCard slots(true, 2250 * MiB);
    CHECK_OK(slots.fit());
    CHECK_EQ(slots.cfg.max_seqs, 1);
    CHECK_EQ(slots.cfg.max_ctx, 65536);
    CHECK(!slots.cfg.weights_disk_tier);
    DisplayCard shorter(true, 2600 * MiB);
    CHECK_OK(shorter.fit());
    CHECK_EQ(shorter.cfg.max_seqs, 1);
    CHECK(shorter.cfg.max_ctx >= 16384 && shorter.cfg.max_ctx < 65536);
    CHECK(!shorter.cfg.weights_disk_tier);
    CHECK(has(shorter.notice, "instead of 2 x 65536"));
    ++shorter.cfg.max_ctx;
    CHECK(shorter.cache(shorter.cfg, shorter.facts));
    VramBudget budget;
    CHECK_OK(vram_budget_trial(shorter.cfg, {shorter.facts}, &budget));
    CHECK(budget.experts < shorter.facts.expert_floor ||
          budget.kv < std::min(shorter.facts.kv_one, shorter.facts.kv_ceiling));
}

TEST(issue28_refuses_without_a_safe_tier_and_leaves_requested_limits_intact) {
    DisplayCard reported(true, 4188 * MiB);
    CHECK_OK(reported.fit());
    CHECK_EQ(reported.cfg.max_seqs, 1);
    CHECK_EQ(reported.cfg.max_ctx, 65536);
    CHECK(reported.cfg.weights_disk_tier);
    CHECK(has(reported.notice, "4.09 GiB"));
    CHECK(has(reported.notice, "much slower"));
    DisplayCard incompatible(true, 4188 * MiB);
    incompatible.weights.experts_no_file = incompatible.weights.experts;
    CHECK_EQ(incompatible.fit(), RAD_E_NOMEM);
    for (bool container : {false, true}) {
        DisplayCard card(true, 4188 * MiB);
        if (container) card.cfg.given["--weights-disk-tier"] = "off";
        CHECK_EQ(card.fit(container), RAD_E_NOMEM);
        CHECK_EQ(card.cfg.max_seqs, 2);
        CHECK_EQ(card.cfg.max_ctx, 65536);
        CHECK(!card.cfg.weights_disk_tier);
        CHECK(has(card.notice, "4.09 GiB"));
        CHECK(has(card.notice, "16384 tokens"));
        CHECK(has(card.notice, "Close GPU-heavy apps"));
    }
    DisplayCard full(true, 10 * 1024 * MiB);
    full.cfg.max_ctx = 8192;
    CHECK_EQ(full.fit(), RAD_E_NOMEM);
    CHECK(has(full.notice, "8192 tokens"));
}

/* Issue #29 also brought fully resident auto plans through the busy-card fit. Use the actual
 * planner and footprint for a synthetic routed layer. No weight storage is allocated. */
TEST(busy_auto_uses_the_resident_payload_only_when_the_whole_layer_fits) {
    Program program;
    program.ctx.world_size = 1;
    program.weights.resize(10);  // null, one static unit, eight experts
    for (int i = 1; i <= 9; ++i) {
        auto& w = program.weights[i];
        w.decl.group.layer = 0;
        w.decl.group.expert = i - 2;
        w.decl.access = i == 1 ? RAD_ACCESS_PER_TOKEN : RAD_ACCESS_CONDITIONAL;
        w.stored_bytes = MiB - 1;  // each unit takes a full MiB after alignment
    }
    Config c;
    c.tp = 1;
    c.placement = c.draft_expert_placement = "auto";
    c.embedding_resolved = c.tower_resolved = TablePlacement::Vram;
    c.host_pool_mib = c.gpu_memory_mib = 0;
    c.gpu_headroom_mib = 768;
    c.weights_disk_tier = false;
    c.max_seqs = 1;
    c.max_ctx = 16384;
    WeightFootprint w;
    weight_footprint(program, &w, c.embedding_resolved, c.ngram_resolved, false, false);
    REQUIRE(w.routed && w.statics == MiB && w.experts == 8 * MiB && w.expert_spare > 0);
    VramFacts f;
    f.capacity = 32768 * MiB;
    f.free = f.capacity - 3 * MiB;
    f.statics = w.statics;
    f.experts = w.experts;
    f.expert_floor = expert_vram_floor(w, 0);
    f.kv_one = f.kv_ceiling = 256 * MiB;
    const auto size = [](const Config&, VramFacts&) { return false; }; // already at minimum
    std::string notice;
    bool ram = true, shortfall = true;
    auto fit = [&] {
        return fit_busy_card(c, f, w, 2673869, true, size, &notice, &ram, &shortfall);
    };
    for (bool lends : {false, true}) {
        f.lends = lends;
        VramBudget b;
        REQUIRE_OK(vram_budget_trial(c, {f}, &b));
        REQUIRE(b.experts == w.experts && b.experts < f.expert_floor);
        REQUIRE_OK(fit());
        CHECK(notice.empty() && !ram && !shortfall && !c.weights_disk_tier);
        CHECK(f.expert_floor == w.experts + w.expert_spare);
        Config resolved = c;
        REQUIRE_OK(vram_budget_resolve(resolved, {f}, &b));
        CHECK(resolved.vram_weights_mib == 9 && resolved.vram_kv_mib == 256);
        PlannerInput in;
        in.program = &program;
        in.config = &resolved;
        in.container = false;
        Plan plan;
        REQUIRE_OK(Planner(in).plan(&plan));
        CHECK(plan.strategy == Strategy::AllVram && plan.slab_overhead == 0);
        CHECK_EQ(plan.expert_tiers().n[0], 8);
    }

    c.placement = "expert_tiered";
    CHECK_EQ(fit(), RAD_E_NOMEM);
    CHECK(!shortfall && has(notice, "VRAM split"));
    CHECK(notice.find(humanb(f.expert_floor)) != std::string::npos);
    CHECK(!has(notice, "Close GPU-heavy apps"));
    c.placement = "auto";
    // Exactly the fixed costs (including 16 MiB driver drift), payload and one cache.
    f.free = (768 + 16 + 9 + 256) * MiB;
    REQUIRE_OK(fit());
    --f.free;
    CHECK_EQ(fit(), RAD_E_NOMEM);
    CHECK(shortfall && has(notice, "16384 tokens") && !ram && !c.weights_disk_tier);
    CHECK(notice.find("falls short by " + humanb(1)) != std::string::npos);
}

TEST(issue29_busy_9070_keeps_the_custom_single_request_limits_and_reserve) {
    // A 2.85 GiB desktop charge with no overlap. Exercise the VRAM split only.
    // Pin and checkpoint admission require separate host readings.
    auto h = known({{1, "dwm.exe", 550 * MiB}, {2, "other", 2368 * MiB}});
    h.self = 183 * MiB;
    h.adapter = h.self + 2918 * MiB;
    const int64_t free = kCap9070 - 1055 * MiB;
    const auto call = vram_held_call(kCap9070, free, h);
    REQUIRE_EQ(call.hidden, 2918 * MiB);
    DisplayCard card(true, call.others);
    auto& cfg = card.cfg;
    cfg.placement = "auto";
    cfg.gpu_memory_mib = 0;
    cfg.gpu_headroom_mib = 1024;
    cfg.host_pool_mib = 11264;
    cfg.max_seqs = 1;
    cfg.max_ctx = 153600;
    cfg.kv_cache_dtype = "i8";
    cfg.prefix_cache_mib = 0;
    cfg.checkpoint_slots = 16;
    cfg.given["--checkpoint-slots"] = "command line";
    cfg.draft_window = DraftWindow::Adaptive;
    cfg.n_spec = 7;  // Use the shipped Qwen4 DF2 depth to charge both linear-state copies.
    for (auto& group : card.groups)
        if (group.decl.kind == RAD_KV_FULL && !group.layers.empty()) group.decl.dtype = RAD_I8;
    auto& f = card.facts;
    f.capacity = kCap9070;
    f.free = free - call.hidden;
    f.others_hidden = call.hidden;
    f.expert_floor = expert_vram_floor(card.weights, cfg.host_pool_mib * MiB);
    REQUIRE_OK(card.fit());
    CHECK(card.notice.empty());
    CHECK_EQ(cfg.max_seqs, 1);
    CHECK_EQ(cfg.max_ctx, 153600);
    CHECK_EQ(cfg.host_pool_mib, 11264);
    CHECK_EQ(cfg.prefix_cache_mib, 0);
    CHECK_EQ(cfg.checkpoint_slots, 16);
    CHECK(cfg.draft_window == DraftWindow::Adaptive);
    CHECK_EQ(cfg.kv_cache_dtype, "i8");
    VramBudget b;
    REQUIRE_OK(vram_budget_trial(cfg, {f}, &b));
    CHECK_EQ(b.already_held, 1055 * MiB + call.hidden);
    CHECK_EQ(b.headroom, 1024 * MiB);
    CHECK(b.experts >= f.expert_floor);
    CHECK(b.kv >= std::min(f.kv_one, f.kv_ceiling));
}

/* Issue #29: a profile that names no placement is auto, which serves an overflowing routed model
 * as expert_tiered. The fit takes the same steps for it; the other placements are left alone. */
TEST(issue29_a_profile_without_a_placement_gets_the_same_fit_as_expert_tiered) {
    for (int held : {0, 2, 3, 4}) {
        const int64_t bytes = (held * 1024 + (held ? 800 : 0)) * MiB;
        DisplayCard tiered(true, bytes);
        DisplayCard automatic(true, bytes);
        automatic.cfg.placement = "auto";
        CHECK_EQ(automatic.fit(), tiered.fit());
        CHECK_EQ(automatic.cfg.max_seqs, tiered.cfg.max_seqs);
        CHECK_EQ(automatic.cfg.max_ctx, tiered.cfg.max_ctx);
        CHECK_EQ(automatic.cfg.weights_disk_tier, tiered.cfg.weights_disk_tier);
        CHECK(automatic.notice == tiered.notice);
        CHECK_EQ(automatic.notice.empty(), held == 0);
    }
    DisplayCard reported(true, 2867 * MiB);
    reported.cfg.placement = "auto";
    CHECK_OK(reported.fit());
    CHECK(!reported.notice.empty());
    /* The #29 profile asks for 1 request already: when only the disk tier changes, the notice says
     * the limits are as configured rather than "1 x N instead of 1 x N". */
    DisplayCard single(true, 4188 * MiB);
    single.cfg.placement = "auto";
    single.cfg.max_seqs = 1;
    CHECK_OK(single.fit());
    CHECK_EQ(single.cfg.max_seqs, 1);
    CHECK_EQ(single.cfg.max_ctx, 65536);
    CHECK(single.cfg.weights_disk_tier);
    CHECK(has(single.notice, "as configured"));
    CHECK(has(single.notice, "much slower"));
    CHECK(!has(single.notice, "instead of"));
    for (const char* other : {"all_vram", "layer_offload"}) {
        DisplayCard card(true, 4188 * MiB);
        card.cfg.placement = other;
        const Config requested = card.cfg;
        CHECK_OK(card.fit());
        CHECK(card.notice.empty());
        CHECK(!card.try_ram);
        CHECK_EQ(card.cfg.max_seqs, requested.max_seqs);
        CHECK_EQ(card.cfg.max_ctx, requested.max_ctx);
        CHECK_EQ(card.cfg.weights_disk_tier, requested.weights_disk_tier);
    }
}

#if defined(_WIN32)
/* #29, custom_profile_20261214: the failed plan prints expert_tiered, but the configuration
 * has no --placement. The planner chooses that strategy AFTER the busy-card fit sees auto. */
TEST(issue29_custom_df2_on_a_32gb_host_needs_disk_even_at_minimum_context) {
    DisplayCard card(true, 3185 * MiB);  // 3.11 GiB held by other programs
    auto& cfg = card.cfg;
    cfg.placement = Config{}.placement;
    cfg.gpu_memory_mib = 0;
    cfg.gpu_headroom_mib = 1024;
    cfg.host_pool_mib = 9216;
    cfg.prefix_cache_mib = 2048;
    cfg.max_ctx = 153600;
    cfg.max_seqs = 1;

    // Use the reading at table placement, before the 9 GiB pool was allocated.
    hb::Snapshot host;
    host.visible = host.selected = 1;
    host.ram_total = hb::Bytes::known(32666 * MiB);
    host.ram_avail = hb::Bytes::known(23337 * MiB);
    host.shared_budget = hb::Bytes::known(15565 * MiB);
    const int64_t cap = hb::planning_cap(host).bytes.v;
    CHECK_EQ(humanb(cap), "12.20 GiB");
    const int64_t held = 633 * 1024;
    const int64_t later = (cfg.prefix_cache_mib + 1116) * MiB;  // checkpoints and staging
    const int64_t pins = cfg.host_pool_total_mib() * MiB + later;
    CHECK(!pin_cap_short(cap, held, pins, 0));
    CHECK(!host_mem_short(host.ram_avail.v, pins, kHostRamFloor + hb::Policy{}.staging_reserve, 0));
    CHECK(pin_cap_short(cap, held, pins, 853 * MiB));  // encoder towers
    CHECK(pin_cap_short(cap, held, pins, 970 * MiB));  // embedding

    auto& f = card.facts;
    f.capacity = kCap9070;
    f.others_hidden = card.others;
    f.free = f.capacity - 1045 * MiB - card.others;
    f.arena = (int64_t)(862.69 * MiB);
    f.staging = (int64_t)(75.31 * MiB);
    f.queue_scratch = (int64_t)(198.25 * MiB);
    f.statics = 4424 * MiB;  // 4.32 GiB including both tables left on the card
    auto& w = card.weights;
    w.expert_unit_max = 388 * RAD_ALIGN_UNIT;  // 1.52 MiB stride, 48.50 MiB for 32 shadows
    w.expert_spare = (RAD_PLACE_SHADOW_SLOTS + RAD_PLACE_STAGE_RING) * w.expert_unit_max + RAD_ALIGN_UNIT;
    f.experts = w.experts = 10240 * w.expert_unit_max;
    f.expert_layer_max = w.expert_layer_max = w.experts / 40;
    f.expert_floor = expert_vram_floor(w, cfg.host_pool_mib * MiB);
    REQUIRE(card.cache(cfg, f));
    VramBudget before;
    REQUIRE_OK(vram_budget_trial(cfg, {f}, &before));
    CHECK_EQ(humanb(before.claimable), "9.67 GiB");
    CHECK_EQ(humanb(before.kv), "1.70 GiB");
    CHECK_EQ(humanb(before.experts), "3.65 GiB");
    CHECK_EQ(humanb(before.expert_floor), "6.21 GiB");
    CHECK(before.elastic < before.expert_floor);  // even giving up the whole cache cannot fit

    CHECK_EQ(cfg.placement, "auto");
    for (bool explicit_placement : {true, false}) {
        DisplayCard trial = card;
        if (explicit_placement) trial.cfg.placement = "expert_tiered";
        REQUIRE_OK(trial.fit());
        CHECK(trial.cfg.weights_disk_tier);
        CHECK_EQ(trial.cfg.max_seqs, 1);
        CHECK_EQ(trial.cfg.max_ctx, 153600);
        CHECK_EQ(trial.cfg.host_pool_total_mib(), 9216);
        // The 32 GB host admits the base layout but not an additional store. Use the
        // measured stand-in's spill, not the failure log's count of unplaced units.
        REQUIRE(trial.try_ram);
        Config rank = trial.cfg;
        Plan p = overflow_plan(3471 * MiB);
        fit_expert_ram(trial.cfg, rank, p);
        HostAdmitIn in;
        in.avail = host.ram_avail.v;
        in.commit_avail = 32 * 1024 * MiB;
        in.pin_cap = cap;
        in.pinned_now = held;
        in.pins = rank.host_pool_total_mib() * MiB;
        in.misc += rank.prefix_cache_mib * MiB;
        in.ram_store = p.ram_budget;
        in.relay_scratch = 8 * RAD_PLACE_FILE_WINDOW_BYTES;
        REQUIRE(!host_admit(in).ok);
        CHECK(drop_fit_expert_ram(trial.cfg, rank, p, trial.notice));
        CHECK_EQ(trial.cfg.expert_ram_mib, 0);
        CHECK_EQ(p.disk_bytes, 3471 * MiB);
        CHECK(trial.cfg.weights_disk_tier);
        CHECK_EQ(trial.cfg.placement, explicit_placement ? "expert_tiered" : "auto");
        CHECK(has(trial.notice, "much slower"));
        VramBudget after;
        REQUIRE_OK(vram_budget_trial(trial.cfg, {trial.facts}, &after));
        CHECK(after.experts >= trial.facts.expert_floor);
        CHECK(after.kv >= std::min(trial.facts.kv_one, trial.facts.kv_ceiling));
    }
}
#endif

RAD_TEST_MAIN()
