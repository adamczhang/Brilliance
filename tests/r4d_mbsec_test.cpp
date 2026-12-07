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
    bool operator()(int p, ChkReading* r, std::string* err) {
        const int k = launches++;
        passes.push_back(p);
        if (k == fail_n) { *err = "hipErrorLaunchFailure"; return false; }
        const double ms = (double)kChkWindow * p / (gbs * 1e9) * 1e3;
        const double s = k < (int)script.size() ? script[(size_t)k] : -1.0;
        r->dev_ms = s < 0 ? ms : s;
        r->host_ms = ms + 0.1;
        r->ev_ms = 0.0;               /* the old timer: events that timed nothing */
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
    hb->abort.store(2);   /* rank 1 gave up */
    const auto t1 = std::chrono::steady_clock::now();
    const std::string e2 = barrier(hb, 2, 1, 20000);
    const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    CHECK(e2.find("rank 1 gave up") != std::string::npos);
    CHECK(s2 < 2.0);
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
