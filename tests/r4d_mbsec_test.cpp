/* r4d_mbsec_test.cpp -- libr4d's section mailboxes (libr4d/r4d_mbsec.h, Brilliance ppc3-mailbox),
 * on the host, without a card.
 *
 *   Layout     every rank's flags inside the control part, the control part at a 64 KiB boundary,
 *              every rank's slots page-aligned after it, nothing overlapping, the size the sum
 *   Signature  the same shape gives the same signature; any field that moves an offset or a memory
 *              type changes it; a bad shape has no layout
 *   Keying     the name carries the job, the group, the world and the ordinal; job ids are checked
 *   Switch     BRILLIANCE_MAILBOX_SECTIONS's values
 *   Check      (ppc-cohfix) the coherence check's measurement with a fake timer: a 0 ms or
 *              implausible reading is measured again at the same size and is never a verdict; a
 *              timer that never reads ends without a rate in a bounded number of launches; coherent
 *              rates are refused at the first launch; cached ones grow to a launch of a few ms
 *   Sections   (Windows) two views of one named section are one memory at the same offsets; the
 *              first claim writes the signature and a differing one is refused; a smaller existing
 *              section refuses a larger view; the header barrier releases world threads, each on
 *              its own view, gives up with the count on a missing rank, and stops at once on a peer's
 *              abort; the pre-touch leaves every word as it was
 */
#include "rad_test.h"

#include "r4d_mbsec.h"

#include <algorithm>
#include <cstdio>
#include <atomic>
#include <cmath>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace r4d_mbsec;

namespace {

/* A shape like a two-rank decode instance (2 slots of 128 KiB, 64 blocks of flags) and a four-rank one
 * with the wide control words. */
Layout two() {
    Layout L;
    CHECK(make_layout(&L, 2, 2, 131072, 73728, 64, 0, kSlotsNonCoherent));
    return L;
}

}  // namespace

TEST(mbsec_layout_offsets) {
    for (int world : { 2, 3, 4, 8 }) {
        for (long long slot : { 16LL, 4096LL, 131072LL, 1000016LL, 53LL << 20 }) {
            for (long long flb : { 4LL, 31744LL, 73728LL, 200000LL }) {
                Layout L;
                const int nslots = world == 2 ? 2 : 2 * world;
                CHECK(make_layout(&L, world, nslots, slot, flb, 64, world == 4, kSlotsNonCoherent));
                CHECK_EQ(L.ctl_bytes % kCtlAlign, 0);
                CHECK_EQ(L.fl_stride % kPage, 0);
                CHECK_EQ(L.sc_stride % kPage, 0);
                CHECK(L.fl_stride >= flb);
                CHECK(L.sc_stride >= (long long)nslots * slot);
                CHECK(L.fl_off(0) >= kHdrBytes);
                CHECK(L.fl_off(world - 1) + flb <= L.ctl_bytes);
                CHECK_EQ(L.sc_off(0), L.ctl_bytes);
                CHECK_EQ(L.total, L.sc_off(world - 1) + L.sc_stride);
                for (int r = 0; r + 1 < world; ++r) {
                    CHECK(L.fl_off(r) + flb <= L.fl_off(r + 1));
                    CHECK(L.sc_off(r) + (long long)nslots * slot <= L.sc_off(r + 1));
                    CHECK_EQ(L.sc_off(r) % kPage, 0);
                }
            }
        }
    }
}

TEST(mbsec_layout_refuses_bad_shapes) {
    Layout L;
    CHECK(!make_layout(&L, 1, 2, 4096, 4096, 64, 0, kSlotsNonCoherent));
    CHECK(!make_layout(&L, 9, 2, 4096, 4096, 64, 0, kSlotsNonCoherent));
    CHECK(!make_layout(&L, 2, 0, 4096, 4096, 64, 0, kSlotsNonCoherent));
    CHECK(!make_layout(&L, 2, 2, 0, 4096, 64, 0, kSlotsNonCoherent));
    CHECK(!make_layout(&L, 2, 2, 4096, 0, 64, 0, kSlotsNonCoherent));
    CHECK(!make_layout(&L, 2, 2, 4096, 4096, 0, 0, kSlotsNonCoherent));
    CHECK(!make_layout(&L, 2, 2, 4096, 4096, 64, 0, 7));
    CHECK(!make_layout(nullptr, 2, 2, 4096, 4096, 64, 0, kSlotsNonCoherent));
}

TEST(mbsec_signature) {
    const Layout a = two(), b = two();
    CHECK_EQ(a.sig, b.sig);
    CHECK(a.sig != 0);
    std::set<uint64_t> seen = { a.sig };
    Layout L;
    /* Each field alone changes the signature. */
    CHECK(make_layout(&L, 3, 2, 131072, 73728, 64, 0, kSlotsNonCoherent)); seen.insert(L.sig);
    CHECK(make_layout(&L, 2, 4, 131072, 73728, 64, 0, kSlotsNonCoherent)); seen.insert(L.sig);
    CHECK(make_layout(&L, 2, 2, 131088, 73728, 64, 0, kSlotsNonCoherent)); seen.insert(L.sig);
    CHECK(make_layout(&L, 2, 2, 131072, 73732, 64, 0, kSlotsNonCoherent)); seen.insert(L.sig);
    CHECK(make_layout(&L, 2, 2, 131072, 73728, 32, 0, kSlotsNonCoherent)); seen.insert(L.sig);
    CHECK(make_layout(&L, 2, 2, 131072, 73728, 64, 1, kSlotsNonCoherent)); seen.insert(L.sig);
    CHECK(make_layout(&L, 2, 2, 131072, 73728, 64, 0, kSlotsCoherent));    seen.insert(L.sig);
    CHECK_EQ((int)seen.size(), 8);
}

TEST(mbsec_names_and_jobs) {
    CHECK_EQ(name("p1234", 0, 2, 0), std::string("Local\\Brilliance-p1234-g0-w2-ar-0"));
    CHECK_EQ(name("job-7", 3, 4, 23), std::string("Local\\Brilliance-job-7-g3-w4-ar-23"));
    std::set<std::string> n;
    for (long long g : { 0LL, 1LL })
        for (int w : { 2, 4 })
            for (long long k : { 0LL, 1LL, 10LL }) n.insert(name("j", g, w, k));
    CHECK_EQ((int)n.size(), 12);
    CHECK(name("j", 1, 2, 1) != name("j", 11, 2, 1));
    CHECK(job_ok("p1234"));
    CHECK(job_ok("A.b_c-9"));
    CHECK(job_ok(std::string(64, 'x')));
    CHECK(!job_ok(""));
    CHECK(!job_ok(std::string(65, 'x')));
    CHECK(!job_ok("a b"));
    CHECK(!job_ok("a\\b"));
    CHECK(!job_ok("a/b"));
}

TEST(mbsec_switch_values) {
    CHECK_EQ(parse_switch(nullptr), 0);
    CHECK_EQ(parse_switch(""), 0);
    CHECK_EQ(parse_switch("0"), 0);
    CHECK_EQ(parse_switch("off"), 0);
    CHECK_EQ(parse_switch("1"), 1);
    CHECK_EQ(parse_switch("on"), 1);
    CHECK_EQ(parse_switch("yes"), -1);
    CHECK_EQ(parse_switch("2"), -1);
}

/* ppc-cohfix: the coherence check's measurement (chk_measure) with a fake timer. `rate` GB/s is the
 * card's true re-read rate; a reading is exact unless the script says otherwise. */
namespace {

struct FakeCard {
    double gbs;                       /* the true rate */
    std::vector<double> script;       /* per launch: <0 the true time, else this dev_ms (0 = timed nothing) */
    int launches = 0;
    std::vector<int> passes;          /* each launch's passes */
    int fail_n = -1;                  /* this launch reports a HIP error */
    std::vector<double> stall = {};   /* per launch: what the host waited beyond the launch, else 0.1 ms */
    std::vector<int> blocks = {};     /* per launch: the blocks that left their mark, else all */
    bool operator()(int p, ChkReading* r, std::string* err) {
        const int k = launches++;
        passes.push_back(p);
        if (k == fail_n) { *err = "hipErrorLaunchFailure"; return false; }
        const double ms = (double)kChkWindow * p / (gbs * 1e9) * 1e3;
        const double s = k < (int)script.size() ? script[(size_t)k] : -1.0;
        r->dev_ms = s < 0 ? ms : s;
        r->host_ms = ms + (k < (int)stall.size() ? stall[(size_t)k] : 0.1);
        r->t0 = 0x1000;
        r->t1 = 0x1000 + (unsigned long long)(r->dev_ms > 0 ? r->dev_ms * 1e5 : 0);
        r->ev_ms = 0.0;               /* the old timer: events that timed nothing */
        if (k < (int)blocks.size()) r->blocks = blocks[(size_t)k];
        return true;
    }
};

}  // namespace

TEST(mbsec_chk_zero_reading_is_not_a_verdict) {
    /* Cached pages (2 TB/s) whose first three readings are 0 ms, as on bus 32 on 2026-12-01: measured
     * again, then grown to a few milliseconds, then accepted. */
    FakeCard c{ 2000.0, { 0.0, 0.0, 0.0 } };
    const ChkResult r = chk_measure(c);
    CHECK_EQ(r.err, std::string());
    CHECK_EQ(r.bad, 3);
    CHECK(r.gbs > 1900.0 && r.gbs < 2100.0);
    CHECK(r.gbs >= kChkCachedGbs);
    CHECK(r.ms >= kChkMinMs);
    CHECK(r.passes > kChkStartPasses);
    /* The zero readings re-measured at the same size, not grown on. */
    CHECK_EQ(c.passes[0], kChkStartPasses);
    CHECK_EQ(c.passes[1], kChkStartPasses);
    CHECK_EQ(c.passes[2], kChkStartPasses);
    CHECK(r.trail.find("bad: no time on the card") != std::string::npos);
}

TEST(mbsec_chk_always_zero_fails_without_a_verdict) {
    /* A timer that never reads: an error, no rate, a bounded number of launches; never a refusal. */
    FakeCard c{ 2000.0, std::vector<double>(64, 0.0) };
    const ChkResult r = chk_measure(c);
    CHECK(r.gbs < 0.0);
    CHECK(r.err.find("timed nothing") != std::string::npos);
    CHECK_EQ(r.launches, kChkMaxBad + 1);
    CHECK(c.launches <= kChkMaxLaunches);
    for (int p : c.passes) CHECK_EQ(p, kChkStartPasses);   /* never grown on a reading that does not count */
}

TEST(mbsec_chk_implausible_readings_are_measured_again) {
    /* 1 ns for 64 MiB (67 PB/s), NaN, and a card time longer than the host waited. */
    FakeCard c{ 3000.0, { 1e-6, std::nan(""), 1000.0 } };
    const ChkResult r = chk_measure(c);
    CHECK_EQ(r.err, std::string());
    CHECK_EQ(r.bad, 3);
    CHECK(r.trail.find("faster than any card") != std::string::npos);
    CHECK(r.trail.find("longer on the card than the host waited") != std::string::npos);
    CHECK(r.gbs > 2900.0 && r.gbs < 3100.0);
}

TEST(mbsec_chk_coherent_pages_refused_at_the_first_launch) {
    /* Link speed (13-28 GB/s): 64 MiB takes 2.4-5 ms, a verdict at once, under the threshold. */
    for (double g : { 13.0, 27.0, 28.0 }) {
        FakeCard c{ g, {} };
        const ChkResult r = chk_measure(c);
        CHECK_EQ(r.err, std::string());
        CHECK_EQ(r.launches, 1);
        CHECK_EQ(r.passes, kChkStartPasses);
        CHECK(r.gbs < kChkCachedGbs);
        CHECK(r.gbs > g * 0.99 && r.gbs < g * 1.01);
    }
    /* Just under the threshold (90 GB/s, 0.75 ms for 64 MiB): grown once, still refused. */
    FakeCard c{ 90.0, {} };
    const ChkResult r = chk_measure(c);
    CHECK(r.ms >= kChkMinMs);
    CHECK(r.gbs < kChkCachedGbs);
    CHECK(r.ms < 20.0);   /* a refused region is never read for long */
}

TEST(mbsec_chk_cached_pages_grow_to_a_few_ms) {
    /* 150 GB/s to 40 TB/s: every verdict from a launch of 2 ms or more, the launches few, and no
     * launch far past the target. */
    for (double g : { 150.0, 700.0, 3000.0, 15000.0, 40000.0 }) {
        FakeCard c{ g, {} };
        const ChkResult r = chk_measure(c);
        CHECK_EQ(r.err, std::string());
        CHECK(r.gbs >= kChkCachedGbs);
        CHECK(r.ms >= kChkMinMs);
        CHECK(r.launches <= 4);
        CHECK(r.ms < 4.0 * kChkTargetMs);
        CHECK(r.gbs > g * 0.99 && r.gbs < g * 1.01);
        CHECK_EQ(r.bytes, kChkWindow * (long long)r.passes);
        for (int p : c.passes) CHECK(p <= kChkMaxPasses);
    }
}

TEST(mbsec_chk_launch_error_stops) {
    FakeCard c{ 3000.0, {} };
    c.fail_n = 1;
    const ChkResult r = chk_measure(c);
    CHECK(r.gbs < 0.0);
    CHECK_EQ(r.err, std::string("hipErrorLaunchFailure"));
    CHECK_EQ(c.launches, 2);
}

/* The whole check (chk_decide): the first attempt, the same on a fresh stream, the host's clock. */
namespace {

const std::vector<double> kNoClock(64, 0.0);

ChkResult decide(FakeCard& first, FakeCard& again, FakeCard& host, std::vector<int>* pauses = nullptr) {
    return chk_decide([&] { return chk_measure(first); }, [&] { return chk_measure(again); },
                      [&] { return chk_by_host(host); }, [&](int ms) { if (pauses) pauses->push_back(ms); });
}

constexpr int kTryLaunches = (int)(sizeof kChkHostPasses / sizeof kChkHostPasses[0]);

int count_of(const std::string& s, const char* what) {
    int n = 0;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1)) ++n;
    return n;
}

}  // namespace

TEST(mbsec_decide_one_attempt_is_enough) {
    for (double g : { 3000.0, 13.0 }) {   /* accepted, and refused */
        FakeCard a{ g, {} }, b{ g, {} }, c{ g, {} };
        const ChkResult r = decide(a, b, c);
        CHECK_EQ(r.gbs >= kChkCachedGbs, g > 100.0);
        CHECK(r.fail == ChkFail::None);
        CHECK(!r.by_host);
        CHECK(r.first.empty());
        CHECK_EQ(b.launches + c.launches, 0);
    }
}

TEST(mbsec_decide_no_reading_is_measured_on_a_fresh_stream) {
    /* Bus 6, 2026-12-23: five launches in a row read 0 on one stream. It ended a valid start. */
    FakeCard a{ 4400.0, kNoClock }, b{ 4400.0, {} }, c{ 4400.0, {} };
    const ChkResult r = decide(a, b, c);
    CHECK_EQ(a.launches, kChkMaxBad + 1);
    CHECK_EQ(r.err, std::string());
    CHECK(r.fail == ChkFail::None);
    CHECK(!r.by_host);
    CHECK(r.gbs > 4300.0 && r.gbs < 4500.0);
    CHECK(r.first.find("no time on the card, stamps 0x1000..0x1000") != std::string::npos);
    CHECK_EQ(c.launches, 0);
    /* The fresh stream still refuses coherent pages. */
    FakeCard d{ 27.0, kNoClock }, e{ 27.0, {} }, f{ 27.0, {} };
    const ChkResult q = decide(d, e, f);
    CHECK(q.gbs > 0.0 && q.gbs < kChkCachedGbs);
}

TEST(mbsec_decide_the_hosts_clock_accepts_cached_pages) {
    for (double g : { 400.0, 1040.0, 4400.0, 40000.0 }) {
        FakeCard a{ g, kNoClock }, b{ g, kNoClock }, c{ g, {} };
        const ChkResult r = decide(a, b, c);
        CHECK(r.fail == ChkFail::None);
        CHECK(r.by_host);
        CHECK(r.gbs >= kChkCachedGbs);
        CHECK(r.gbs <= g);              /* never more than the card did */
        CHECK_EQ(c.launches, 1);
        CHECK(r.first.find("again on a fresh stream") != std::string::npos);
    }
    /* The host is late three times (a busy machine), and a later launch still proves it. */
    FakeCard a{ 4400.0, kNoClock }, b{ 4400.0, kNoClock }, c{ 4400.0, {} };
    c.stall = { 60.0, 60.0, 60.0 };
    const ChkResult r = decide(a, b, c);
    CHECK_EQ(c.launches, 4);
    CHECK(r.by_host && r.gbs >= kChkCachedGbs);
}

/* A machine busy for whole tries is not refused while a later try proves the pages cached. */
TEST(mbsec_decide_a_busy_machine_is_tried_again) {
    for (int busy = 1; busy <= kChkHostTries; ++busy) {
        FakeCard a{ 4400.0, kNoClock }, b{ 4400.0, kNoClock }, c{ 4400.0, {} };
        c.stall.assign((size_t)(busy * kTryLaunches), 60.0);
        std::vector<int> pauses;
        const ChkResult r = decide(a, b, c, &pauses);
        CHECK(r.fail == ChkFail::None && r.by_host);
        CHECK_EQ(r.gbs >= kChkCachedGbs, busy < kChkHostTries);
        CHECK_EQ((int)pauses.size(), std::min(busy, kChkHostTries - 1));
        CHECK_EQ(count_of(r.trail, " of 5: "), std::min(busy + 1, kChkHostTries));
    }
    /* A card fault in a later try is still a card fault. */
    FakeCard a{ 4400.0, kNoClock }, b{ 4400.0, kNoClock }, c{ 4400.0, {} };
    c.stall.assign(64, 60.0);
    c.fail_n = kTryLaunches + 1;
    const ChkResult r = decide(a, b, c);
    CHECK(r.fail == ChkFail::Card);
    CHECK(r.gbs < 0.0);
    CHECK_EQ(c.launches, kTryLaunches + 2);
}

TEST(mbsec_decide_the_hosts_clock_refuses_coherent_pages) {
    for (double g : { 3.0, 13.0, 27.0, 90.0, 99.0 }) {
        FakeCard a{ g, kNoClock }, b{ g, kNoClock }, c{ g, {} };
        std::vector<int> pauses;
        const ChkResult r = decide(a, b, c, &pauses);
        CHECK(r.fail == ChkFail::None);
        CHECK(r.by_host);
        CHECK(r.gbs > 0.0 && r.gbs < kChkCachedGbs);
        CHECK(r.gbs <= g);              /* however often it is tried */
        CHECK_EQ(c.launches, kChkHostTries * kTryLaunches);
        CHECK_EQ(r.launches, c.launches);
        CHECK(pauses == std::vector<int>({ 100, 200, 400, 800 }));
        /* What the start then says: its own name, the figure, every try, and no fault of the card. */
        const std::string why = chk_slow_text(0xa, r);
        char rate[32];
        std::snprintf(rate, sizeof rate, "at %.1f GB/s at best", r.gbs);
        CHECK(why.find("REFUSED: slow coherence reading") == 0);
        CHECK(why.find(rate) != std::string::npos);
        CHECK(why.find("The card reported no error") != std::string::npos);
        CHECK(why.find("BRILLIANCE_MAILBOX_SECTIONS unset [try 1 of 5: ") != std::string::npos);
        CHECK_EQ(count_of(why, " of 5: "), kChkHostTries);
        CHECK(why.find("device error") == std::string::npos);
        for (int p : c.passes) CHECK(kChkWindow * (double)p / (g * 1e9) < 1.0);   /* seconds, a launch */
    }
}

TEST(mbsec_decide_a_card_fault_ends_it) {
    /* In each attempt: never taken for a missing reading, and nothing is tried after it. */
    for (int at = 0; at < 3; ++at) {
        FakeCard a{ 3000.0, kNoClock }, b{ 3000.0, kNoClock }, c{ 3000.0, {} };
        (at == 0 ? a : at == 1 ? b : c).fail_n = 0;
        const ChkResult r = decide(a, b, c);
        CHECK(r.fail == ChkFail::Card);
        CHECK(r.gbs < 0.0);
        CHECK_EQ(r.err, std::string("hipErrorLaunchFailure"));
        CHECK_EQ(b.launches > 0, at >= 1);
        CHECK_EQ(c.launches, at == 2 ? 1 : 0);
    }
}

/* A block without its mark: no verdict from that launch, however good its time looks, and a launch by
 * the host's clock that leaves one out is a card fault. */
TEST(mbsec_decide_a_missing_mark_is_no_reading) {
    FakeCard one{ 4400.0, {} };
    one.blocks = { kChkBlocks - 1 };
    const ChkResult m = chk_measure(one);
    CHECK_EQ(m.bad, 1);
    CHECK(m.gbs > 4300.0 && m.gbs < 4500.0);
    CHECK(m.trail.find("bad: only 255 of 256 blocks left a mark, stamps ") != std::string::npos);

    const std::vector<int> none(64, 0);
    FakeCard a{ 4400.0, {} }, b{ 4400.0, {} }, c{ 4400.0, {} };
    a.blocks = none;
    const ChkResult r = decide(a, b, c);
    CHECK(r.fail == ChkFail::None && !r.by_host);
    CHECK_EQ(a.launches, kChkMaxBad + 1);
    CHECK_EQ(c.launches, 0);

    FakeCard d{ 4400.0, {} }, e{ 4400.0, {} }, f{ 4400.0, {} };
    d.blocks = e.blocks = f.blocks = none;
    const ChkResult q = decide(d, e, f);
    CHECK(q.fail == ChkFail::Card);
    CHECK(q.gbs < 0.0);
    CHECK_EQ(q.err, std::string("the coherence check's launch returned, but only 0 of its 256 blocks ran to "
                                "their end on the card"));
    CHECK_EQ(f.launches, 1);
}

/* What the log says when the old stamps are lost, by what the probe of their buffer finds. */
TEST(mbsec_witness_names_the_part_that_lost_them) {
    const unsigned long long a = kWitPlain[0], b = kWitPlain[1];
    const unsigned long long kept[2] = { 1000, 1100 }, reset[2] = { ~0ull, 0 }, zero[2] = { 0, 0 };
    const unsigned long long unread[2] = { kWitUnread, kWitUnread }, same[2] = { 1000, 1000 };
    CHECK(chk_witness_kept(kept));
    for (const auto* t : { reset, zero, unread, same }) CHECK(!chk_witness_kept(t));

    auto put = [](unsigned long long* t, unsigned long long x, unsigned long long y) { t[0] = x; t[1] = y; };
    ChkWitness w;
    for (auto* t : { &w.copy, &w.look }) {
        put((*t)[0], ~0ull, 0);
        put((*t)[1], a, b);
        put((*t)[2], a - 1, b + 1);
    }
    CHECK(chk_witness_text(w).find("the loss did not last [launch: copied 0xffffffffffffffff 0x0, ") != std::string::npos);
    ChkWitness c = w;
    put(c.look[0], 1000, 1100);
    CHECK(chk_witness_text(c).find("the copy to the host lost them") != std::string::npos);
    c = w;
    put(c.look[2], a, b);
    CHECK(chk_witness_text(c).find("64-bit atomics are lost") != std::string::npos);
    put(c.look[1], 0, 0);
    CHECK(chk_witness_text(c).find("plain stores to the buffer are lost too") != std::string::npos);
    c = w;
    put(c.copy[1], kWitUnread, kWitUnread);
    CHECK(chk_witness_text(c).find("the copy to the host does not show them") != std::string::npos);

    /* It never decides, and a later attempt keeps the first one's line. */
    const ChkResult r = chk_decide([] { ChkResult x; x.gbs = 3000.0; x.witness = "lost"; return x; },
                                   [] { return ChkResult(); }, [] { return ChkResult(); }, [](int) {});
    CHECK(r.gbs == 3000.0 && r.fail == ChkFail::None && r.witness == "lost");
    const ChkResult q = chk_decide([] { ChkResult x; x.fail = ChkFail::NoReading; x.witness = "lost"; return x; },
                                   [] { ChkResult x; x.gbs = 3000.0; return x; }, [] { return ChkResult(); }, [](int) {});
    CHECK(q.gbs == 3000.0 && q.witness == "lost");
}

TEST(mbsec_chk_marks_count_this_launchs_blocks) {
    std::vector<unsigned long long> m((size_t)(kChkBlocks * kChkMarkWords), 0ull);
    unsigned long long t0 = 0, t1 = 0;
    CHECK_EQ(chk_marks(m.data(), 1, &t0, &t1), 0);      /* nothing ran */
    CHECK(t1 < t0);
    for (int b = 0; b < kChkBlocks; ++b) {
        m[(size_t)b * kChkMarkWords] = 500ull + (unsigned long long)((b * 7) % 50);
        m[(size_t)b * kChkMarkWords + 1] = 900ull - (unsigned long long)((b * 3) % 50);
        m[(size_t)b * kChkMarkWords + 2] = 7;
    }
    CHECK_EQ(chk_marks(m.data(), 7, &t0, &t1), kChkBlocks);
    CHECK_EQ(t0, 500ull);
    CHECK_EQ(t1, 900ull);
    CHECK_EQ(chk_marks(m.data(), 8, &t0, &t1), 0);      /* the launch before's */
    m[2] = 6;                                           /* one block did not finish */
    CHECK_EQ(chk_marks(m.data(), 7, &t0, &t1), kChkBlocks - 1);
}

#if defined(_WIN32)
namespace {
std::string uniq(const char* tag) {
    static std::atomic<int> n{ 0 };
    return "Local\\Brilliance-mbsectest-" + std::to_string((unsigned long)GetCurrentProcessId()) + "-" +
           tag + "-" + std::to_string(n.fetch_add(1));
}
}  // namespace

TEST(mbsec_section_views_share_offsets) {
    const Layout L = two();
    const std::string nm = uniq("views");
    View a, b;
    CHECK_EQ(open_view(&a, nm, L.total), std::string());
    CHECK_EQ(open_view(&b, nm, L.total), std::string());
    CHECK(a.created);
    CHECK(!b.created);
    CHECK(a.v != b.v);
    Hdr* ha = (Hdr*)a.v;
    Hdr* hb = (Hdr*)b.v;
    CHECK_EQ(claim(ha, L), std::string());
    CHECK_EQ(claim(hb, L), std::string());
    CHECK_EQ(hb->sig.load(), L.sig);
    /* Rank 1 writes its own flags and slots through view b; rank 0 reads them through view a. */
    volatile unsigned* fb = (volatile unsigned*)(b.v + L.fl_off(1));
    volatile unsigned* sb = (volatile unsigned*)(b.v + L.sc_off(1));
    fb[0] = 0x11111111u;
    sb[L.slot_bytes / 4 - 1] = 0x22222222u;
    CHECK_EQ(((volatile unsigned*)(a.v + L.fl_off(1)))[0], 0x11111111u);
    CHECK_EQ(((volatile unsigned*)(a.v + L.sc_off(1)))[L.slot_bytes / 4 - 1], 0x22222222u);
    CHECK_EQ(((volatile unsigned*)(a.v + L.fl_off(0)))[0], 0u);
    /* The pre-touch changes nothing. */
    pretouch(a.v, L.total);
    CHECK_EQ(((volatile unsigned*)(b.v + L.fl_off(1)))[0], 0x11111111u);
    CHECK_EQ(hb->sig.load(), L.sig);
    close_view(&a);
    close_view(&b);
}

TEST(mbsec_section_refuses_another_layout) {
    const Layout L = two();
    Layout M;
    CHECK(make_layout(&M, 2, 2, 131072, 73728, 64, 0, kSlotsCoherent));   /* same size, other type */
    CHECK_EQ(M.total, L.total);
    const std::string nm = uniq("sig");
    View a, b;
    CHECK_EQ(open_view(&a, nm, L.total), std::string());
    CHECK_EQ(open_view(&b, nm, M.total), std::string());
    CHECK_EQ(claim((Hdr*)a.v, L), std::string());
    const std::string e = claim((Hdr*)b.v, M);
    CHECK(e.find("layout signature") != std::string::npos);
    /* A view larger than the section that exists is refused by the mapping. */
    Layout big;
    CHECK(make_layout(&big, 2, 2, 4LL << 20, 73728, 64, 0, kSlotsNonCoherent));
    View c;
    const std::string ec = open_view(&c, nm, big.total);
    CHECK(!ec.empty());
    CHECK(c.v == nullptr);
    close_view(&a);
    close_view(&b);
}

TEST(mbsec_barrier_releases_every_rank) {
    for (int world : { 2, 4, 8 }) {
        Layout L;
        CHECK(make_layout(&L, world, 2 * world, 4096, 4096, 16, 0, kSlotsNonCoherent));
        const std::string nm = uniq("bar");
        std::vector<View> v((size_t)world);
        for (int r = 0; r < world; ++r) CHECK_EQ(open_view(&v[(size_t)r], nm, L.total), std::string());
        std::vector<std::string> err((size_t)world);
        std::vector<std::thread> th;
        for (int r = 0; r < world; ++r)
            th.emplace_back([&, r] {
                Hdr* h = (Hdr*)v[(size_t)r].v;
                std::string e = claim(h, L);
                if (e.empty()) e = barrier(h, world, 1, 20000);
                if (e.empty()) e = barrier(h, world, 2, 20000);   /* a second round on one section */
                err[(size_t)r] = e;
            });
        for (auto& t : th) t.join();
        for (int r = 0; r < world; ++r) CHECK_EQ(err[(size_t)r], std::string());
        CHECK_EQ((int)((Hdr*)v[0].v)->arrive.load(), 2 * world);
        for (auto& x : v) close_view(&x);
    }
}

TEST(mbsec_barrier_gives_up) {
    const Layout L = two();
    const std::string nm = uniq("give");
    View a;
    CHECK_EQ(open_view(&a, nm, L.total), std::string());
    Hdr* h = (Hdr*)a.v;
    CHECK_EQ(claim(h, L), std::string());
    /* The peer never arrives: the count and the bound. */
    const auto t0 = std::chrono::steady_clock::now();
    const std::string e = barrier(h, 2, 1, 300);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(e.find("1 of 2 arrivals") != std::string::npos);
    CHECK(s >= 0.29 && s < 5.0);
    /* A peer's abort ends the wait at once. */
    View b;
    CHECK_EQ(open_view(&b, uniq("abort"), L.total), std::string());
    Hdr* hb = (Hdr*)b.v;
    hb->nomem[0].store(1u);   /* only the aborting rank's cause counts */
    hb->abort.store(2);   /* rank 1 gave up */
    const auto t1 = std::chrono::steady_clock::now();
    const std::string e2 = barrier(hb, 2, 1, 20000);
    const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    CHECK(e2.find("rank 1 gave up") != std::string::npos);
    CHECK(s2 < 2.0);
    hb->nomem[1].store(1u);
    CHECK_EQ(barrier(hb, 2, 2, 20000), std::string("rank 1 ran out of memory"));
    close_view(&a);
    close_view(&b);
}

/* ppcfast-041: the job's abort (g_job_abort, set by r4d_ar_open_gates) ends a registration wait at
 * once, on a section no instance cache holds yet. */
TEST(mbsec_barrier_ends_on_the_jobs_abort) {
    const Layout L = two();
    View a;
    CHECK_EQ(open_view(&a, uniq("jobabort"), L.total), std::string());
    Hdr* h = (Hdr*)a.v;
    CHECK_EQ(claim(h, L), std::string());
    g_job_abort.store(1u);
    const auto t0 = std::chrono::steady_clock::now();
    const std::string e = barrier(h, 2, 1, 20000);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    g_job_abort.store(0u);
    CHECK(e.find("the job was aborted") != std::string::npos);
    CHECK(s < 2.0);
    close_view(&a);
}
#endif

RAD_TEST_MAIN()
