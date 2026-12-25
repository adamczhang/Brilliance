/* ppc_ctl_test.cpp -- PPC-1's control section (core/ppc/ctl.h), stage ppc4-procs.
 *
 * The layout; create and open, and the refusals of a wrong world or a second job of one id; the
 * ring under wraps and back-pressure, in threads and across two processes (this binary started
 * again as a stand-in follower, as the first Brilliance's split_test did); a damaged frame; the
 * abort ending every wait; RPC answered from a parked follower; agreements at 2, 4 and 8 ranks,
 * payloads of several rounds, a diverged startup; the job ledger's limit, refusal, release and a
 * dead rank's row. CPU only: no device, nothing pinned. Windows only (a PPC job is). */
#include "rad_test.h"
#include "ppc/ctl.h"
#include "ppc/life.h"
#include "ppc/session.h"
#include "ppc/stats.h"
#include "ppc/wire.h"
#include "rad_types.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace rad;
using namespace rad::ppc;

namespace {

std::string fresh_job() {
    static std::atomic<int> n{ 0 };
#if defined(_WIN32)
    return "t" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n.fetch_add(1));
#else
    return "t" + std::to_string(n.fetch_add(1));
#endif
}

/* The payload of frame `seq`: its size and bytes are a function of the sequence alone, so the
 * reader checks both without being told. */
int64_t frame_size(uint64_t seq, int64_t most) {
    uint64_t x = seq * 0x9e3779b97f4a7c15ull;
    x ^= x >> 29;
    return (int64_t)(x % (uint64_t)most);
}
void fill(uint8_t* p, int64_t n, uint64_t seq) {
    for (int64_t i = 0; i < n; ++i) p[i] = (uint8_t)(seq * 131 + (uint64_t)i * 7);
}
bool same(const uint8_t* p, int64_t n, uint64_t seq) {
    for (int64_t i = 0; i < n; ++i)
        if (p[i] != (uint8_t)(seq * 131 + (uint64_t)i * 7)) return false;
    return true;
}

/* A follower that reads `count` frames and checks each; 0 when all were right. */
int follow_frames(Ctl& c, uint64_t count, int64_t most) {
    for (uint64_t s = 1; s <= count; ++s) {
        const uint8_t* p = nullptr;
        uint16_t type = 0;
        int64_t n = -1;
        const int st = c.ring_next(&p, &type, &n, 20000);
        if (st < 0) return 10;
        if (type != kFrameRaw || n != frame_size(s, most) || !same(p, n, s)) return 11;
        c.ring_done();
    }
    return 0;
}

#if defined(_WIN32)
std::string self_exe() {
    char p[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD)sizeof p);
    return std::string(p, n);
}
HANDLE spawn(const std::string& args) {
    std::string cmd = "\"" + self_exe() + "\" " + args;
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, &cmd[0], nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
        return nullptr;
    CloseHandle(pi.hThread);
    return pi.hProcess;
}
DWORD wait_exit(HANDLE h, DWORD ms) {
    DWORD code = 259;
    if (WaitForSingleObject(h, ms) == WAIT_OBJECT_0) GetExitCodeProcess(h, &code);
    return code;
}
#endif

}  /* namespace */

/* A follower's answer about a host-tier batch: of an earlier batch it says nothing. */
TEST(a_host_tier_answer_is_of_one_batch) {
    for (uint64_t batch : { (uint64_t)1, (uint64_t)0xffffff, (uint64_t)0x1000000, (uint64_t)0x1000001 })
        for (int state : { -1, 0, 1 }) {
            const TierWord t = TierWord::of(TierWord::pack(batch, state, 4096));
            CHECK_EQ(t.state, state);
            CHECK_EQ(t.jobs, 4096u);
            CHECK_EQ(t.about(batch), state);
            CHECK_EQ(t.about(batch + 1), 0);
        }
    CHECK_EQ(TierWord::of(0).about(1), 0);   /* nothing said yet */
}

TEST(the_layout_is_aligned_and_signed) {
    const CtlLayout a = ctl_layout(4, 4 << 20);
    CHECK(a.total > 0);
    CHECK_EQ(a.ledger % 4096, (int64_t)0);
    CHECK_EQ(a.status % 4096, (int64_t)0);
    CHECK_EQ(a.agree % 4096, (int64_t)0);
    CHECK_EQ(a.rings % 4096, (int64_t)0);
    CHECK_EQ(a.ring_stride % 4096, (int64_t)0);
    CHECK_EQ(a.total, a.rings + 3 * a.ring_stride);
    CHECK(ctl_layout(2, 4 << 20).sig != a.sig);
    CHECK(ctl_layout(4, 8 << 20).sig != a.sig);
    CHECK_EQ(ctl_layout(0, 4 << 20).total, (int64_t)0);
    CHECK_EQ(ctl_layout(9, 4 << 20).total, (int64_t)0);
    CHECK_EQ(ctl_layout(2, 1024).total, (int64_t)0);
    CHECK(ctl_layout(8, 256 * kMiB).total > 0);
    CHECK_EQ(ctl_layout(2, 256 * kMiB + 1).total, (int64_t)0);
    CHECK_EQ(ctl_layout(8, INT64_MAX).total, (int64_t)0);
    CHECK(sizeof(CtlHeader) <= 4096);
    CHECK(sizeof(JobLedger) <= 4096);
    CHECK(sizeof(RankStatus) <= 4096);
    CHECK_EQ(sizeof(RpcSlot), (size_t)256);
    CHECK_EQ(sizeof(RingFrame), (size_t)32);
}

#if defined(_WIN32)

TEST(create_and_open_check_the_job) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 1 << 20, 77));
    Ctl again;
    CHECK_EQ(again.create(job, 2, 1 << 20, 78), (int)RAD_E_STATE);   /* one id, one job */
    Ctl r1;
    CHECK_EQ(r1.open(job, 1, 4), (int)RAD_E_STATE);                  /* another world */
    CHECK_OK(r1.open(job, 1, 2));
    CHECK_EQ(r1.header()->generation, (uint64_t)77);
    CHECK_EQ((uint32_t)r1.header()->rank[1].pid.load(), (uint32_t)GetCurrentProcessId());
    Ctl none;
    CHECK_EQ(none.open(fresh_job(), 1, 2), (int)RAD_E_NOTFOUND);
    CHECK_EQ(none.open("bad id", 1, 2), (int)RAD_E_INVAL);
    CHECK_EQ(none.open(job, 2, 2), (int)RAD_E_INVAL);
}

TEST(ppc_open_preserves_the_supervisors_assignment) {
    const std::string job = fresh_job();
    Ctl sup, rank;
    REQUIRE_OK(sup.create(job, 2, kMiB, 77));
    auto& h = *sup.header();
    const uint32_t other = GetCurrentProcessId() ^ 0x40000000u;
    h.rank[1].pid.store(other);
    CHECK_EQ(rank.open(job, 1, 2), (int)RAD_E_STATE);
    CHECK(!rank.on());
    CHECK_EQ(h.rank[1].pid.load(), other);
    h.rank[1].pid.store(GetCurrentProcessId());
    h.job[sizeof h.job - 1] = 'x';
    CHECK_EQ(rank.open(job, 1, 2), (int)RAD_E_STATE);
    h.job[sizeof h.job - 1] = 0;
    --h.ring_bytes;
    CHECK_EQ(rank.open(job, 1, 2), (int)RAD_E_STATE);
    ++h.ring_bytes;
    REQUIRE_OK(rank.open(job, 1, 2));
}

TEST(the_ring_carries_frames_in_order_through_wraps_in_threads) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 256 << 10, 1));     /* small: many wraps, real back-pressure */
    Ctl lead, fol;
    REQUIRE_OK(lead.open(job, 0, 2));
    REQUIRE_OK(fol.open(job, 1, 2));
    const uint64_t N = 20000;
    const int64_t most = 100 << 10;
    std::atomic<int> rc{ -1 };
    std::thread t([&] { rc = follow_frames(fol, N, most); });
    std::vector<uint8_t> buf((size_t)most);
    int ws = RAD_OK;
    for (uint64_t s = 1; s <= N && ws >= 0; ++s) {
        const int64_t n = frame_size(s, most);
        fill(buf.data(), n, s);
        ws = lead.ring_write(1, kFrameRaw, buf.data(), n, 20000);
    }
    t.join();
    CHECK_OK(ws);
    CHECK_EQ(rc.load(), 0);
    CHECK_EQ(lead.status(1)->consumed_seq.load(), N);
    CHECK(!lead.aborted());
}

TEST(the_ring_carries_frames_across_processes) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 512 << 10, 2));
    Ctl lead;
    REQUIRE_OK(lead.open(job, 0, 2));
    const uint64_t N = 5000;
    const int64_t most = 180 << 10;
    HANDLE h = spawn("--ppc-child follow " + job + " " + std::to_string(N) + " " + std::to_string(most));
    REQUIRE(h != nullptr);
    std::vector<uint8_t> buf((size_t)most);
    int ws = RAD_OK;
    for (uint64_t s = 1; s <= N && ws >= 0; ++s) {
        const int64_t n = frame_size(s, most);
        fill(buf.data(), n, s);
        ws = lead.ring_write(1, kFrameRaw, buf.data(), n, 20000);
    }
    const DWORD code = wait_exit(h, 60000);
    CloseHandle(h);
    CHECK_OK(ws);
    CHECK_EQ((int)code, 0);
    CHECK_EQ(lead.status(1)->consumed_seq.load(), N);
}

TEST(a_full_ring_is_bounded_and_the_abort_ends_every_wait) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 3));
    Ctl lead, fol;
    REQUIRE_OK(lead.open(job, 0, 2));
    REQUIRE_OK(fol.open(job, 1, 2));
    std::vector<uint8_t> buf(40 << 10, 1);
    /* Nobody reads: the fourth 40 KiB frame does not fit a 128 KiB ring. */
    CHECK_OK(lead.ring_write(1, kFrameRaw, buf.data(), (int64_t)buf.size(), 100));
    CHECK_OK(lead.ring_write(1, kFrameRaw, buf.data(), (int64_t)buf.size(), 100));
    CHECK_OK(lead.ring_write(1, kFrameRaw, buf.data(), (int64_t)buf.size(), 100));
    CHECK_EQ(lead.ring_write(1, kFrameRaw, buf.data(), (int64_t)buf.size(), 200), (int)RAD_E_FULL);
    /* Larger than half the ring: refused outright. */
    std::vector<uint8_t> big(70 << 10);
    CHECK_EQ(lead.ring_write(1, kFrameRaw, big.data(), (int64_t)big.size(), 100), (int)RAD_E_INVAL);
    /* A follower parked on an empty ring, and a leader waiting for space, both leave on the
     * abort, and say which. */
    Ctl fol2;
    {
        const std::string j2 = fresh_job();
        Ctl s2;
        REQUIRE_OK(s2.create(j2, 2, 128 << 10, 4));
        REQUIRE_OK(fol2.open(j2, 1, 2));
        std::atomic<int> got{ 1 };
        std::thread t([&] {
            const uint8_t* p;
            uint16_t ty;
            int64_t n;
            got = fol2.ring_next(&p, &ty, &n, 30000);
        });
        // ring_next clears waiting between 50 ms doorbell waits. A single
        // sample at 200 ms can catch that interval after several good parks.
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        uint32_t parked = 0;
        while (!(parked = fol2.status(1)->waiting.load()) && got.load() == 1 &&
               std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK_EQ(parked, (uint32_t)1);
        const auto t0 = std::chrono::steady_clock::now();
        s2.set_abort(-1, kAbortTest);
        t.join();
        CHECK_EQ(fol2.status(1)->waiting.load(), (uint32_t)0);
        CHECK_EQ(got.load(), (int)RAD_E_CANCELLED);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
        uint64_t w = 0;
        CHECK(fol2.aborted(&w));
        CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortTest);
        CHECK_EQ((uint32_t)(w >> 32), (uint32_t)0);   /* the supervisor */
    }
    std::atomic<int> wr{ 1 };
    std::thread t([&] { wr = lead.ring_write(1, kFrameRaw, buf.data(), (int64_t)buf.size(), 30000); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    fol.set_abort(1, kAbortRankError);
    t.join();
    CHECK_EQ(wr.load(), (int)RAD_E_CANCELLED);
    uint64_t w = 0;
    CHECK(lead.aborted(&w));
    CHECK_EQ((uint32_t)(w >> 32), (uint32_t)2);       /* rank 1 */
    /* After the abort: nothing more is sent, even a frame with room, and the frames already queued
     * are not handed out. */
    const uint8_t tiny[4] = { 1, 2, 3, 4 };
    uint8_t* dst = nullptr;
    CHECK_EQ(lead.ring_write(1, kFrameRaw, tiny, 4, 100), (int)RAD_E_CANCELLED);
    CHECK_EQ(lead.ring_reserve(1, 4, &dst, 100), (int)RAD_E_CANCELLED);
    {
        const uint8_t* p;
        uint16_t ty;
        int64_t n;
        CHECK_EQ(fol.ring_next(&p, &ty, &n, 100), (int)RAD_E_CANCELLED);   /* three frames queued */
    }
    /* The first abort wins. */
    sup.set_abort(-1, kAbortTest);
    CHECK(lead.aborted(&w));
    CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortRankError);
}

TEST(a_damaged_frame_is_refused_and_aborts_the_job) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 5));
    Ctl lead, fol;
    REQUIRE_OK(lead.open(job, 0, 2));
    REQUIRE_OK(fol.open(job, 1, 2));
    uint8_t* dst = nullptr;
    REQUIRE_OK(lead.ring_reserve(1, 64, &dst, 100));
    std::memset(dst, 5, 64);
    REQUIRE_OK(lead.ring_publish(1, kFrameCmd, 64));
    dst[10] ^= 0xff;   /* damaged after its checksum was taken */
    const uint8_t* p;
    uint16_t ty;
    int64_t n;
    CHECK_EQ(fol.ring_next(&p, &ty, &n, 1000), (int)RAD_E_STATE);
    uint64_t w = 0;
    CHECK(lead.aborted(&w));
    CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortRingDamaged);
}

/* A frame whose length field was damaged to a huge value is ring damage, never a read past the
 * section: the bound is checked unsigned, before the padded size or the checksum is taken. */
TEST(a_forged_frame_length_is_ring_damage) {
    const uint64_t forged[] = { 0x7ffffffffffffff0ull, 0xffffffffffffffffull, 0x8000000000000000ull,
                                (uint64_t)(128 << 10), (uint64_t)(128 << 10) - 32 + 1 };
    for (uint64_t bad : forged) {
        const std::string job = fresh_job();
        Ctl sup;
        REQUIRE_OK(sup.create(job, 2, 128 << 10, 15));
        Ctl lead, fol;
        REQUIRE_OK(lead.open(job, 0, 2));
        REQUIRE_OK(fol.open(job, 1, 2));
        uint8_t* dst = nullptr;
        REQUIRE_OK(lead.ring_reserve(1, 64, &dst, 100));
        std::memset(dst, 7, 64);
        REQUIRE_OK(lead.ring_publish(1, kFrameCmd, 64));
        RingFrame fr;
        std::memcpy(&fr, dst - sizeof fr, sizeof fr);
        REQUIRE(fr.magic == kFrameMagic && fr.bytes == 64);
        fr.bytes = bad;   /* magic and sequence stay right: only the length is forged */
        std::memcpy(dst - sizeof fr, &fr, sizeof fr);
        const uint8_t* p = nullptr;
        uint16_t ty = 0;
        int64_t n = 0;
        CHECK_EQ(fol.ring_next(&p, &ty, &n, 1000), (int)RAD_E_STATE);
        uint64_t w = 0;
        CHECK(lead.aborted(&w));
        CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortRingDamaged);
    }
    /* The largest length that still fits the ring is not refused for its size. */
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 16));
    Ctl lead, fol;
    REQUIRE_OK(lead.open(job, 0, 2));
    REQUIRE_OK(fol.open(job, 1, 2));
    std::vector<uint8_t> buf((60 << 10), 9);
    REQUIRE_OK(lead.ring_write(1, kFrameRaw, buf.data(), (int64_t)buf.size(), 100));
    const uint8_t* p = nullptr;
    uint16_t ty = 0;
    int64_t n = 0;
    CHECK_OK(fol.ring_next(&p, &ty, &n, 1000));
    CHECK_EQ(n, (int64_t)buf.size());
    CHECK(!lead.aborted());
}

/* The leader's STOP word ends a follower's wait once nothing is queued: a follower whose stop
 * record was never written does not wait out the supervisor's stop grace. Frames queued before the
 * word are handed out first; the abort still hands out none. */
TEST(the_stop_word_ends_a_followers_wait_after_the_queued_frames) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 3, 128 << 10, 17));
    Ctl lead, f1, f2;
    REQUIRE_OK(lead.open(job, 0, 3));
    REQUIRE_OK(f1.open(job, 1, 3));
    REQUIRE_OK(f2.open(job, 2, 3));
    /* Rank 2 parks on an empty ring with no bound, as Engine::follow does. */
    std::atomic<int> got{ 1 };
    std::thread t([&] {
        const uint8_t* p;
        uint16_t ty;
        int64_t n;
        got = f2.ring_next(&p, &ty, &n, 0);
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (!f2.status(2)->waiting.load() && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    /* Rank 1 has two frames queued when the word is written. */
    const uint8_t a[4] = { 1, 2, 3, 4 }, b[4] = { 5, 6, 7, 8 };
    REQUIRE_OK(lead.ring_write(1, kFrameRaw, a, 4, 100));
    REQUIRE_OK(lead.ring_write(1, kFrameRaw, b, 4, 100));
    const auto t0 = std::chrono::steady_clock::now();
    leader_stopped(lead);
    t.join();
    CHECK_EQ(got.load(), (int)RAD_E_CANCELLED);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2));
    CHECK(f2.stopped());
    CHECK(!f2.aborted());
    const uint8_t* p = nullptr;
    uint16_t ty = 0;
    int64_t n = 0;
    CHECK_OK(f1.ring_next(&p, &ty, &n, 0));
    CHECK(n == 4 && !std::memcmp(p, a, 4));
    f1.ring_done();
    CHECK_OK(f1.ring_next(&p, &ty, &n, 0));
    CHECK(n == 4 && !std::memcmp(p, b, 4));
    f1.ring_done();
    CHECK_EQ(f1.ring_next(&p, &ty, &n, 0), (int)RAD_E_CANCELLED);   /* unbounded, and it returns */
    CHECK(!f1.aborted());
    CHECK_EQ(lead.status(1)->consumed_seq.load(), (uint64_t)2);
    /* After an abort the queued frame is not handed out, STOP or not. */
    const std::string j2 = fresh_job();
    Ctl s2, l2, g1;
    REQUIRE_OK(s2.create(j2, 2, 128 << 10, 18));
    REQUIRE_OK(l2.open(j2, 0, 2));
    REQUIRE_OK(g1.open(j2, 1, 2));
    REQUIRE_OK(l2.ring_write(1, kFrameRaw, a, 4, 100));
    leader_stopped(l2);
    s2.set_abort(-1, kAbortTest);
    CHECK_EQ(g1.ring_next(&p, &ty, &n, 0), (int)RAD_E_CANCELLED);
    CHECK(g1.aborted());
    CHECK_EQ(l2.status(1)->consumed_seq.load(), (uint64_t)0);
}

TEST(rpc_is_answered_by_a_parked_follower) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 3, 128 << 10, 6));
    Ctl lead;
    REQUIRE_OK(lead.open(job, 0, 3));
    std::atomic<bool> quit{ false };
    std::vector<std::thread> ts;
    for (int r = 1; r < 3; ++r)
        ts.emplace_back([&, r] {
            Ctl f;
            if (f.open(job, r, 3) < 0) return;
            const uint8_t* p;
            uint16_t ty;
            int64_t n;
            while (!quit.load()) {
                const int st = f.ring_next(&p, &ty, &n, 200, [&] {
                    f.rpc_serve([r](int32_t verb, const int64_t* a, int64_t* v) {
                        if (verb != kRpcPing) return (int)RAD_E_UNSUPPORTED;
                        v[0] = a[0] * 10 + r;
                        v[1] = r;
                        return (int)RAD_OK;
                    });
                });
                if (st == RAD_OK) f.ring_done();
            }
        });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (int round = 0; round < 50; ++round)
        for (int r = 1; r < 3; ++r) {
            const int64_t a[4] = { round, 0, 0, 0 };
            int64_t v[2] = { -1, -1 };
            CHECK_OK(lead.rpc_call(r, kRpcPing, a, v, 5000));
            CHECK_EQ(v[0], (int64_t)(round * 10 + r));
            CHECK_EQ(v[1], (int64_t)r);
        }
    const int64_t a[4] = {};
    int64_t v[2];
    CHECK_EQ(lead.rpc_call(1, kRpcDrain, a, v, 5000), (int)RAD_E_UNSUPPORTED);
    quit = true;
    for (auto& t : ts) t.join();
    /* No follower answering: bounded. */
    CHECK_EQ(lead.rpc_call(2, kRpcPing, a, v, 200), (int)RAD_E_STATE);
}

/* What lets the leader wait for an answer at all: it comes after every frame published before the
 * request, however the two arrive, and several followers can be asked at once. */
TEST(an_answer_follows_every_frame_published_before_the_request) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 3, 128 << 10, 6));
    Ctl lead;
    REQUIRE_OK(lead.open(job, 0, 3));
    std::atomic<bool> quit{ false };
    std::vector<std::thread> ts;
    for (int r = 1; r < 3; ++r)
        ts.emplace_back([&, r] {
            Ctl f;
            if (f.open(job, r, 3) < 0) return;
            int64_t taken = 0;
            const uint8_t* p;
            uint16_t ty;
            int64_t n;
            while (!quit.load()) {
                const int st = f.ring_next(&p, &ty, &n, 200, [&] {
                    f.rpc_serve([&](int32_t, const int64_t*, int64_t* v) { v[0] = taken; return (int)RAD_OK; });
                });
                if (st == RAD_OK) { ++taken; f.ring_done(); }
            }
        });
    int64_t sent = 0;
    for (int round = 0; round < 400; ++round) {
        for (int k = 0; k < round % 4; ++k, ++sent)
            for (int r = 1; r < 3; ++r) CHECK_OK(lead.ring_write(r, kFrameRaw, &round, sizeof round, 5000));
        /* Let the followers park now and then: both the parked and the busy path are taken. */
        if (round % 50 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const int64_t a[4] = {};
        for (int r = 1; r < 3; ++r) CHECK_OK(lead.rpc_post(r, kRpcReclaimKv, a));
        for (int r = 1; r < 3; ++r) {
            int64_t v[2] = { -1, -1 };
            CHECK_OK(lead.rpc_wait(r, v, 5000));
            CHECK_EQ(v[0], sent);
        }
    }
    /* Nobody answers any more. The wait ends at its limit, and the job is not aborted by that: whoever
     * asked says what follows. */
    quit = true;
    for (auto& t : ts) t.join();
    const int64_t a[4] = {};
    CHECK_OK(lead.rpc_post(2, kRpcReclaimKv, a));
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(lead.rpc_wait(2, nullptr, 50), (int)RAD_E_STATE);
    CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(50));
    CHECK(!lead.aborted());
    /* The job's abort ends a wait at once. */
    CHECK_OK(lead.rpc_post(1, kRpcReclaimKv, a));
    sup.set_abort(2, kAbortRankDied);
    CHECK_EQ(lead.rpc_wait(1, nullptr, 0), (int)RAD_E_CANCELLED);
}

TEST(agreements_fold_every_ranks_values_at_2_4_and_8) {
    for (int world : { 2, 4, 8 }) {
        const std::string job = fresh_job();
        Ctl sup;
        REQUIRE_OK(sup.create(job, world, 128 << 10, 7));
        std::atomic<int> bad{ 0 };
        std::vector<std::thread> ts;
        for (int r = 0; r < world; ++r)
            ts.emplace_back([&, r] {
                Ctl c;
                if (c.open(job, r, world) < 0) { ++bad; return; }
                int64_t v = 0;
                bool b = false;
                if (c.agree_min("min", 100 + r, &v) < 0 || v != 100) ++bad;
                if (c.agree_max("max", 100 + r, &v) < 0 || v != 100 + world - 1) ++bad;
                if (c.agree_sum("sum", r, &v) < 0 || v != world * (world - 1) / 2) ++bad;
                if (c.agree_any("any", r == world - 1, &b) < 0 || !b) ++bad;
                if (c.agree_any("none", false, &b) < 0 || b) ++bad;
                if (c.agree_equal("eq", 0xabcdull) < 0) ++bad;
                /* 10 KiB a rank: three rounds. */
                std::vector<uint8_t> mine(10 << 10), all((size_t)world * (10 << 10));
                for (size_t i = 0; i < mine.size(); ++i) mine[i] = (uint8_t)(r * 31 + (int)i);
                if (c.agree_all("big", mine.data(), (int64_t)mine.size(), all.data()) < 0) ++bad;
                for (int q = 0; q < world; ++q)
                    for (size_t i = 0; i < mine.size(); ++i)
                        if (all[(size_t)q * mine.size() + i] != (uint8_t)(q * 31 + (int)i)) { ++bad; q = world; break; }
                if (c.agree_rounds() != 9) ++bad;
            });
        for (auto& t : ts) t.join();
        CHECK_EQ(bad.load(), 0);
    }
}

TEST(a_diverged_startup_stops_every_rank_naming_it) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 4, 128 << 10, 8));
    std::atomic<int> refused{ 0 }, other{ 0 };
    std::vector<std::thread> ts;
    for (int r = 0; r < 4; ++r)
        ts.emplace_back([&, r] {
            Ctl c;
            if (c.open(job, r, 4) < 0) return;
            int64_t v = 0;
            const int st = r == 2 ? c.agree_max("kv.paged_tokens", 5, &v) : c.agree_min("kv.paged_tokens", 5, &v);
            (void)st;
            /* Same tag and size: they agree on bytes; then rank 2 reaches another tag. */
            const int s2 = c.agree_min(r == 2 ? "arena.level" : "kv.ck_slots", r, &v);
            if (s2 == RAD_E_STATE || s2 == RAD_E_CANCELLED) ++refused; else ++other;
        });
    for (auto& t : ts) t.join();
    CHECK_EQ(refused.load(), 4);
    CHECK_EQ(other.load(), 0);
    uint64_t w = 0;
    CHECK(sup.aborted(&w));
    CHECK_EQ((uint32_t)(w & 0xffffffffu), (uint32_t)kAbortStartup);

    /* A hash that differs names the rank. */
    const std::string j2 = fresh_job();
    Ctl s2;
    REQUIRE_OK(s2.create(j2, 2, 128 << 10, 9));
    std::atomic<int> who{ -1 };
    std::thread t([&] { Ctl c; if (c.open(j2, 1, 2) >= 0) { int w1 = -1; c.agree_equal("cfg", 2, &w1); } });
    Ctl c0;
    REQUIRE_OK(c0.open(j2, 0, 2));
    int w0 = -1;
    CHECK_EQ(c0.agree_equal("cfg", 1, &w0), (int)RAD_E_STATE);
    t.join();
    CHECK_EQ(w0, 1);
    (void)who;
}

TEST(the_job_ledger_holds_the_limit_across_ranks) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 4, 128 << 10, 10));
    const int64_t G = kGiB;
    sup.ledger_set_limit(10 * G);
    sup.ledger_set_shared(G / 2);
    std::vector<std::unique_ptr<Ctl>> rk;
    for (int r = 0; r < 4; ++r) {
        rk.push_back(std::make_unique<Ctl>());
        REQUIRE_OK(rk.back()->open(job, r, 4));
    }
    CHECK_EQ(rk[2]->ledger_limit(), 10 * G);
    /* Each rank first reserves 1 GiB on its own, so every row holds something however the race
     * below falls (rank 0's thread may start last and find the limit taken): the peak check and
     * the 1 GiB reserve after ranks 0 and 3 give their room back depend on it. Then four ranks
     * race 64 MiB reservations; exactly what fits under 10 GiB less the shared half is granted. */
    std::atomic<int64_t> granted{ 0 };
    for (int r = 0; r < 4; ++r) {
        CHECK_OK(rk[(size_t)r]->ledger_reserve(G));
        granted += G;
    }
    std::vector<std::thread> ts;
    for (int r = 0; r < 4; ++r)
        ts.emplace_back([&, r] {
            for (int i = 0; i < 100; ++i)
                if (rk[(size_t)r]->ledger_reserve(64 * kMiB) == RAD_OK) granted += 64 * kMiB;
        });
    for (auto& t : ts) t.join();
    CHECK_EQ(granted.load(), (10 * G - G / 2) / (64 * kMiB) * (64 * kMiB));
    CHECK_EQ(sup.ledger()->total.load(), granted.load() + G / 2);
    CHECK(sup.ledger()->refusals.load() > 0);
    /* However the race fell, the rows add up to what was granted. */
    int64_t rows = 0;
    for (int r = 0; r < 4; ++r) rows += sup.ledger()->row[r].pinned.load();
    CHECK_EQ(rows, granted.load());
    std::string why;
    CHECK_EQ(rk[1]->ledger_reserve(G, &why), (int)RAD_E_NOMEM);
    CHECK(has(why, "10.00 GiB limit"));
    CHECK(has(why, "rank 1"));
    /* A release gives the room back; a dead rank's row is cleared by the supervisor. */
    rk[0]->ledger_release(sup.ledger()->row[0].pinned.load());
    CHECK_EQ(sup.ledger()->row[0].pinned.load(), (int64_t)0);
    CHECK(sup.ledger()->row[0].peak.load() > 0);
    sup.ledger_clear_rank(3);
    CHECK_EQ(sup.ledger()->total.load(),
             G / 2 + sup.ledger()->row[1].pinned.load() + sup.ledger()->row[2].pinned.load());
    CHECK_OK(rk[1]->ledger_reserve(G));
    rk[1]->ledger_plan(5 * G);
    CHECK_EQ(sup.ledger()->row[1].planned.load(), 5 * G);
}

/* The architecture review's zero-cap finding (2026-12-13): a new section's job limit is -1 (none),
 * not 0, and a limit of 0 is no room: the ledger refuses every reserve and the PINS agreement
 * refuses the job, where 0 used to read as "none" in both. */
TEST(a_zero_job_limit_is_no_room_and_a_new_section_has_none) {
    const int64_t G = kGiB;
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 12));
    CHECK_EQ(sup.ledger_limit(), (int64_t)-1);
    Ctl r0, r1;
    REQUIRE_OK(r0.open(job, 0, 2));
    REQUIRE_OK(r1.open(job, 1, 2));
    CHECK_OK(r0.ledger_reserve(4 * G));                 /* no limit: granted */
    r0.ledger_release(4 * G);
    sup.ledger_set_limit(0);
    std::string why;
    CHECK_EQ(r0.ledger_reserve(1, &why), (int)RAD_E_NOMEM);
    CHECK(has(why, "0.00 GiB limit"));
    CHECK_EQ(sup.ledger()->total.load(), (int64_t)0);
    CHECK_EQ(sup.ledger()->row[0].pinned.load(), (int64_t)0);
    CHECK_OK(r0.ledger_reserve(0));                     /* nothing asked, nothing refused */
    /* The PINS agreement over both ranks: refused on each, before anything is pinned. */
    std::vector<int> st(2, 1);
    std::vector<std::string> said(2);
    std::vector<std::thread> ts;
    Ctl* rk[2] = { &r0, &r1 };
    for (int r = 0; r < 2; ++r)
        ts.emplace_back([&, r] {
            RankPlan p;
            p.pool = G / 4;
            p.proc_cap = -1;
            JobAdmitOut o;
            st[(size_t)r] = rk[r]->agree_pins(p, 0, &o);
            said[(size_t)r] = o.what;
        });
    for (auto& t : ts) t.join();
    for (int r = 0; r < 2; ++r) {
        CHECK_EQ(st[(size_t)r], (int)RAD_E_NOMEM);
        CHECK_EQ(said[(size_t)r], std::string("job-limit"));
    }
}

TEST(the_pins_agreement_gives_every_rank_one_verdict) {
    const int64_t G = kGiB;
    for (int round = 0; round < 2; ++round) {
        const bool over = round == 0;
        const std::string job = fresh_job();
        Ctl sup;
        REQUIRE_OK(sup.create(job, 4, 128 << 10, 11));
        sup.ledger_set_limit(10 * G);
        std::atomic<int> refused{ 0 }, ok{ 0 };
        std::vector<std::string> why(4);
        std::vector<std::thread> ts;
        for (int r = 0; r < 4; ++r)
            ts.emplace_back([&, r] {
                Ctl c;
                if (c.open(job, r, 4) < 0) return;
                RankPlan p;
                p.pool = over ? 3 * G : G / 4;          /* 4 x 3 GiB is over 10 GiB */
                p.pinned_other = G / 8;
                p.proc_cap = 97 * G;
                JobAdmitOut o;
                const int st = c.agree_pins(p, 64 * kMiB, &o);
                if (st == RAD_E_NOMEM) ++refused; else if (st == RAD_OK) ++ok;
                why[(size_t)r] = o.why;
            });
        for (auto& t : ts) t.join();
        if (over) {
            CHECK_EQ(refused.load(), 4);
            CHECK(has(why[0], "job limit"));
            CHECK(has(why[0], "a rank"));
            for (int r = 1; r < 4; ++r) CHECK_EQ(why[(size_t)r], why[0]);   /* one verdict */
        } else {
            CHECK_EQ(ok.load(), 4);
            /* The mailboxes are charged once a rank (ppc3): in each rank's plan and pinned row. */
            CHECK_EQ(sup.ledger()->shared.load(), (int64_t)0);
            CHECK_EQ(sup.ledger()->row[2].planned.load(), 64 * kMiB + G / 4 + G / 8);
            CHECK_EQ(sup.ledger()->row[2].pinned.load(), 64 * kMiB);
            CHECK_EQ(sup.ledger()->total.load(), 4 * 64 * kMiB);
        }
    }
}

/* The supervisor's reading of Available from before the ranks started: the leader takes it once, posts
 * it with its plan, and every rank reaches the verdict it gives. */
TEST(the_pins_agreement_counts_an_allowance_once) {
    const int64_t G = kGiB;
    const std::string job = fresh_job();
    Ctl sup, r0, r1;
    REQUIRE_OK(sup.create(job, 2, 128 << 10, 13));
    REQUIRE_OK(r0.open(job, 0, 2));
    REQUIRE_OK(r1.open(job, 1, 2));
    CHECK_EQ(r0.ledger_take_before().avail, (int64_t)-1);      /* nobody set it */
    sup.ledger_set_before(77 * G, 5000);
    const BeforeStart b = r0.ledger_take_before();
    CHECK_EQ(b.avail, 77 * G);
    CHECK_EQ(b.at_ns, (uint64_t)5000);
    CHECK_EQ(r1.ledger_take_before().avail, (int64_t)-1);      /* once a job */

    /* Real readings: `before` far above what this machine has free, so the whole allowance counts. */
    JobAdmitOut out[2];
    int st[2] = { 1, 1 };
    std::vector<std::thread> ts;
    Ctl* rk[2] = { &r0, &r1 };
    for (int r = 0; r < 2; ++r)
        ts.emplace_back([&, r] {
            RankPlan p;
            p.misc = r ? kFollowerMisc : kLeaderMisc;
            p.before = r ? 1 : (int64_t)1 << 50;               /* a follower's is not read */
            st[r] = rk[r]->agree_pins(p, 0, &out[r]);
        });
    for (auto& t : ts) t.join();
    CHECK_EQ(st[0], st[1]);
    for (const JobAdmitOut& o : out) {
        CHECK_EQ(o.taken, kLeaderMisc + kFollowerMisc);
        CHECK_EQ(o.left, out[0].left);
        CHECK_EQ(o.why, out[0].why);
    }
}

TEST(no_job_ledger_outside_a_rank) {
    CHECK(link_ctl() == nullptr);
    CHECK_OK(job_pin_reserve(kGiB));
    job_pin_release(kGiB);
    CHECK(!link_stop_requested());
    CHECK(!link_abort_requested());
}

TEST(gate_watch_stops_cleanly_before_section_unmap) {
    for (int iter = 0; iter < 40; ++iter) {
        const std::string job = fresh_job();
        Ctl sup, rank;
        REQUIRE_OK(sup.create(job, 2, 64 << 10, (uint64_t)(iter + 1)));
        REQUIRE_OK(rank.open(job, 0, 2));
        std::atomic<int> aborts{ 0 };
        GateWatch watch;
        watch.start(&rank, [&](bool) -> bool {
            aborts.fetch_add(1, std::memory_order_relaxed);
            return false;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        watch.stop();
        CHECK(!watch.running());
        CHECK_EQ(aborts.load(), 0);
        rank.close();
        CHECK(!rank.on());
    }
    /* Abort path still invokes the callback promptly and joins cleanly on stop(). */
    const std::string job = fresh_job();
    Ctl sup, rank;
    REQUIRE_OK(sup.create(job, 2, 64 << 10, 999));
    REQUIRE_OK(rank.open(job, 0, 2));
    std::atomic<int> first_hits{ 0 }, repeat_hits{ 0 };
    GateWatch watch;
    watch.start(&rank, [&](bool first) -> bool {
        if (first) first_hits.fetch_add(1, std::memory_order_release);
        else repeat_hits.fetch_add(1, std::memory_order_release);
        return true;
    });
    sup.set_abort(1, kAbortRankError);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (repeat_hits.load(std::memory_order_acquire) < 1 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    watch.stop();
    CHECK(!watch.running());
    CHECK_EQ(first_hits.load(), 1);
    CHECK(repeat_hits.load() >= 1);
    rank.close();
}

TEST(link_start_stop_joins_watchers_and_clears_link) {
    for (int iter = 0; iter < 20; ++iter) {
        const std::string job = fresh_job();
        Ctl sup;
        REQUIRE_OK(sup.create(job, 2, 64 << 10, (uint64_t)(iter + 100)));
        REQUIRE_OK(link_start(job, 0, 2));
        Ctl* linked = link_ctl();
        REQUIRE(linked != nullptr);
        CHECK(!link_leaving_requested());
        std::atomic<int> aborts{ 0 };
        GateWatch watch;
        watch.start(linked, [&](bool) -> bool {
            aborts.fetch_add(1, std::memory_order_relaxed);
            return false;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        link_leaving();
        CHECK(link_leaving_requested());
        watch.stop();
        CHECK(!watch.running());
        CHECK_EQ(aborts.load(), 0);
        link_stop();
        CHECK(link_ctl() == nullptr);
        link_stop();   /* idempotent */
        CHECK(link_ctl() == nullptr);
        CHECK_OK(job_pin_reserve(kGiB));
        job_pin_release(kGiB);
    }
    CHECK(!link_stop_requested());
    CHECK(!link_abort_requested());
}

/* Hold the callback lock across both publications. Even a worker which
 * noticed the abort immediately can only count pulses after leaving. */
static void check_drain_pulses(bool late) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 64 << 10, 1001));
    RankLink owner;
    REQUIRE_OK(owner.start(job, late ? 0 : 1, 2));
    Ctl* rank = owner.get();
    REQUIRE(rank != nullptr);
    std::mutex mu;
    std::condition_variable cv;
    int firsts = 0, repeats = 0;
    bool valid = true;
    GateWatch watch;
    {
        std::unique_lock<std::mutex> lk(mu);
        watch.start(rank, [&](bool first) {
            std::lock_guard<std::mutex> guard(mu);
            valid = valid && rank == link_ctl() && rank->on() && link_leaving_requested()
                    && rank->aborted() && (first ? firsts == 0 : firsts == 1);
            if (first) ++firsts;
            else ++repeats;
            cv.notify_one();
            return true;
        });
        if (late) {
            leader_stopped(*rank);
            rank_leaving(*rank, false);
            CHECK(sup.stopped());
            CHECK_EQ(sup.header()->abort.load(), uint64_t{0});
            sup.request_stop();   /* the manual-reset STOP must not mask the next event */
            sup.set_abort(1, kAbortRankError);
        } else {
            CHECK_EQ(rank_fault(*rank, RAD_E_STATE, 7), (int)RAD_E_STATE);
            rank_leaving(*rank, true);
        }
        CHECK(link_leaving_requested());
        CHECK(cv.wait_for(lk, std::chrono::seconds(3), [&] {
            return repeats >= 2 && link_abort_requested();
        }));
        CHECK(watch.running());
        if (late) CHECK(link_stop_requested());
    }
    watch.stop();   /* end of the simulated drain, before transport and link release */
    CHECK(!watch.running());
    CHECK(valid);
    CHECK_EQ(firsts, 1);
    CHECK(repeats >= 2);
    CHECK_EQ(sup.header()->abort.load(), abort_word(1, kAbortRankError));
    CHECK(link_ctl() == rank && rank->on());
}

TEST(gate_watch_repulses_during_aborted_follower_drain) {
    check_drain_pulses(false);
    CHECK(link_ctl() == nullptr);
}

TEST(gate_watch_opens_on_peer_abort_after_leader_leaving) {
    check_drain_pulses(true);
    CHECK(link_ctl() == nullptr);
}

TEST(gate_watch_callback_stop_retains_owner_join) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 64 << 10, 1002));
    RankLink owner;
    REQUIRE_OK(owner.start(job, 1, 2));
    REQUIRE(owner.get() != nullptr);
    rank_leaving(*owner.get(), false);
    std::mutex mu;
    std::condition_variable cv;
    bool requested = false, still_owned = false;
    GateWatch watch;
    watch.start(owner.get(), [&](bool) {
        watch.stop();
        std::lock_guard<std::mutex> lk(mu);
        still_owned = watch.running() && link_ctl() == owner.get();
        requested = true;
        cv.notify_one();
        return true;
    });
    sup.set_abort(0, kAbortRankError);
    {
        std::unique_lock<std::mutex> lk(mu);
        CHECK(cv.wait_for(lk, std::chrono::seconds(3), [&] { return requested; }));
    }
    watch.stop();
    CHECK(still_owned);
    CHECK(!watch.running());
}

TEST(rank_entry_exception_publishes_before_link_release) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 64 << 10, 1003));
    bool reported = false;
    const int rc = run_rank_entry([&](RankLink& link) -> int {
        if (link.start(job, 1, 2) < 0) return 90;
        throw std::runtime_error("rank startup");
    }, [&](Ctl* ctl) {
        REQUIRE(ctl && ctl == link_ctl() && ctl->on());
        /* Publication must already be visible through the supervisor view.
         * The diagnostic callback does not write any part of the record. */
        const Fault fault = read_fault(sup);
        CHECK_EQ(fault.rank, 1);
        CHECK_EQ(fault.reason, (uint32_t)kAbortRankError);
        CHECK_EQ(fault.err_rank, 1);
        CHECK_EQ(fault.err, (int)RAD_E_STATE);
        CHECK_EQ(fault.step, kStartStep);
        CHECK_EQ(sup.header()->rank[1].state.load(), (int32_t)kRankFailed);
        CHECK(link_ctl() == ctl && ctl->on());
        reported = true;
    });
    CHECK_EQ(rc, 2);
    CHECK(reported);
    CHECK(link_ctl() == nullptr);
    CHECK_EQ(sup.header()->abort.load(), abort_word(1, kAbortRankError));
}

TEST(rank_entry_preserves_first_abort_if_reporting_throws) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 64 << 10, 1005));
    struct ReportError {};
    bool caught = false;
    try {
        (void)run_rank_entry([&](RankLink& link) -> int {
            if (link.start(job, 1, 2) < 0 || !link.get()) return 90;
            rank_leaving(*link.get(), false);
            sup.set_abort(0, kAbortRankError);
            throw std::runtime_error("final launch check");
        }, [&](Ctl* ctl) {
            CHECK(ctl && ctl == link_ctl() && ctl->on());
            CHECK_EQ(sup.status(1)->err_step.load(), kStartStep);
            CHECK_EQ(sup.status(1)->err.load(), (int)RAD_E_STATE);
            throw ReportError{};
        });
    } catch (const ReportError&) {
        caught = true;
    }
    CHECK(caught);
    CHECK(link_ctl() == nullptr);
    CHECK_EQ(sup.header()->abort.load(), abort_word(0, kAbortRankError));
}

TEST(rank_entry_rejected_second_open_preserves_the_owner) {
    const std::string job = fresh_job();
    Ctl sup;
    REQUIRE_OK(sup.create(job, 2, 64 << 10, 1004));
    bool reported = false;
    const int rc = run_rank_entry([&](RankLink& link) {
        if (link.start(job, 1, 2) < 0) return 90;
        const int inner = run_rank_entry([&](RankLink& other) {
            return other.start(job, 1, 2);
        }, [&](Ctl*) { reported = true; });
        CHECK_EQ(inner, (int)RAD_E_STATE);
        CHECK(link_ctl() && link_ctl() == link.get());
        return 0;
    }, [&](Ctl*) { reported = true; });
    CHECK_EQ(rc, 0);
    CHECK(!reported);
    CHECK(link_ctl() == nullptr);
    CHECK_EQ(sup.header()->abort.load(), uint64_t{0});
}

/* ------------------------------------------------------------------ sessions (session.h) */

namespace {
/* A job of `n` processes, all in this one: the supervisor's section and each process's view. */
struct OneJob {
    Ctl sup;
    std::vector<std::unique_ptr<Ctl>> at;
    explicit OneJob(int n) {
        const std::string j = fresh_job();
        CHECK_EQ(sup.create(j, n, 1 << 20, 7), RAD_OK);
        for (int r = 0; r < n; ++r) {
            at.push_back(std::make_unique<Ctl>());
            CHECK_EQ(at.back()->open(j, r, n), RAD_OK);
        }
    }
};
}  /* namespace */

TEST(a_session_open_record_round_trips_and_refuses_damage) {
    SessionOpen o;
    o.id = 3; o.rank = 2; o.world = 4; o.name = "j1-2.s3"; o.model = "a model"; o.text = "x: 1\n";
    o.path = "C:/models/a/m.rad";
    std::vector<uint8_t> b = encode_session_open(o);
    SessionOpen g;
    std::string why;
    CHECK(decode_session_open(b.data(), (int64_t)b.size(), &g, &why));
    CHECK_EQ(g.id, 3u);
    CHECK_EQ(g.rank, 2);
    CHECK_EQ(g.world, 4);
    CHECK_EQ(g.name, o.name);
    CHECK_EQ(g.model, o.model);
    CHECK_EQ(g.text, o.text);
    CHECK_EQ(g.path, o.path);
    CHECK(!decode_session_open(b.data(), (int64_t)b.size() - 1, &g, &why));
    CHECK(!decode_session_open(b.data(), 8, &g, &why));
    o.rank = 0;                                 /* the leader is never told */
    b = encode_session_open(o);
    CHECK(!decode_session_open(b.data(), (int64_t)b.size(), &g, &why));
    o.rank = 1; o.name = "../x";
    b = encode_session_open(o);
    CHECK(!decode_session_open(b.data(), (int64_t)b.size(), &g, &why));
    CHECK_EQ(session_name("j1-2", 9), std::string("j1-2.s9"));
    CHECK(session_name(std::string(64, 'a'), 9).empty());
}

TEST(a_job_opens_a_session_again_after_it_closed_and_holds_two_at_once) {
    OneJob j(3);
    std::atomic<int> ran{ 0 }, wrong{ 0 };
    auto body = [&](const SessionOpen& o, Session& s) {
        Ctl* c = s.ctl();
        int64_t sum = 0;
        if (!c || c->rank() != o.rank || c->agree_sum("t.sum", o.rank, &sum) < 0 ||
            sum != o.world * (o.world - 1) / 2) ++wrong;
        const uint8_t* p = nullptr;
        uint16_t type = 0;
        int64_t n = 0;
        if (c && (c->ring_next(&p, &type, &n, 20000) != RAD_E_CANCELLED || c->aborted())) ++wrong;
        ++ran;
    };
    int rc[3] = {};
    std::vector<std::thread> hosts;
    for (int r = 1; r < 3; ++r)
        hosts.emplace_back([&, r] { SessionHost h; rc[r] = h.run(*j.at[(size_t)r], body); });
    auto load = [&](Session& s, const char* model, std::vector<int> procs) {
        CHECK_EQ(s.open(*j.at[0], model, "", procs, 1 << 20), RAD_OK);
        int64_t sum = 0;
        CHECK_EQ(s.ctl()->agree_sum("t.sum", 0, &sum), RAD_OK);
        CHECK_EQ(sum, (int64_t)(procs.size() * (procs.size() - 1) / 2));
    };
    uint32_t first = 0;
    for (int k = 0; k < 3; ++k) {               /* load, unload, load again */
        Session s;
        load(s, "a", { 0, 1, 2 });
        CHECK(s.id() > first);
        first = s.id();
        leader_stopped(*s.ctl());
        CHECK_EQ(s.close(20000), RAD_OK);
        CHECK(!j.at[0]->aborted());
        CHECK_EQ(ran.load(), 2 * (k + 1));
    }
    {
        Session a, b;                           /* b is rank 1 on process 2: ranks are not processes */
        load(a, "a", { 0, 1, 2 });
        load(b, "b", { 0, 2 });
        leader_stopped(*a.ctl());
        CHECK_EQ(a.close(20000), RAD_OK);
        CHECK(!b.ctl()->aborted());
        leader_stopped(*b.ctl());
        CHECK_EQ(b.close(20000), RAD_OK);
    }
    leader_stopped(*j.at[0]);
    for (auto& t : hosts) t.join();
    CHECK_EQ(rc[1], RAD_OK);
    CHECK_EQ(rc[2], RAD_OK);
    CHECK_EQ(wrong.load(), 0);
    CHECK_EQ(ran.load(), 9);
    CHECK_EQ(SessionHost::live(), 0);
}

TEST(a_failed_session_ends_alone_and_a_rank_that_keeps_its_card_ends_the_job) {
    OneJob j(2);
    std::atomic<bool> keep{ false }, release{ false };
    std::thread host([&] {
        SessionHost h;
        (void)h.run(*j.at[1], [&](const SessionOpen&, Session& s) {
            (void)rank_fault(*s.ctl(), RAD_E_NOMEM, kStartStep);
            while (keep.load() && !release.load())
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    });
    {
        Session s;
        CHECK_EQ(s.open(*j.at[0], "a", "", { 0, 1 }, 1 << 20), RAD_OK);
        int64_t v = 0;
        CHECK_EQ(s.ctl()->agree_min("t.min", 1, &v), RAD_E_CANCELLED);
        int who = -1, step = 0;
        CHECK_EQ(s.ctl()->follower_error(&who, &step), RAD_E_NOMEM);
        CHECK_EQ(who, 1);
        CHECK_EQ(s.close(20000), RAD_OK);
        CHECK(!j.at[0]->aborted());             /* the server goes on */
    }
    keep.store(true);
    {
        Session s;
        CHECK_EQ(s.open(*j.at[0], "a", "", { 0, 1 }, 1 << 20), RAD_OK);
        CHECK_EQ(s.close(300), RAD_E_STATE);
        CHECK(j.at[0]->aborted());
    }
    release.store(true);
    host.join();
}

/* A rank's fault that ends the job: the leader reads the reason in its session, whichever abort it saw. */
TEST(a_fault_that_ends_the_job_keeps_its_reason_in_the_session) {
    for (bool half : { false, true }) {   /* half: read between the job's abort and the session's */
        OneJob j(2);
        std::thread host([&] {
            SessionHost h;
            (void)h.run(*j.at[1], [&](const SessionOpen&, Session& s) {
                if (!half) {
                    CHECK_EQ(session_fault(*s.ctl(), true, RAD_E_NOMEM, kStartStep), (int)RAD_E_NOMEM);
                    return;
                }
                s.ctl()->post_error(RAD_E_NOMEM, kStartStep);
                (void)rank_fault(*j.at[1], RAD_E_NOMEM, kStartStep);
            });
        });
        Session s;
        CHECK_EQ(s.open(*j.at[0], "a", "", { 0, 1 }, 1 << 20), RAD_OK);
        while (!j.at[0]->aborted()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK_EQ(fault_text(read_fault(*s.ctl())), std::string("rank 1 ran out of memory"));
        CHECK_EQ(fault_text(read_fault(*j.at[0])), std::string("rank 1 ran out of memory"));
        (void)s.close(20000);
        host.join();
    }
    OneJob j(2);                          /* no rank said why: the job's own fault */
    std::thread host([&] {
        SessionHost h;
        (void)h.run(*j.at[1], [&](const SessionOpen&, Session& s) {
            while (!s.ctl()->aborted() && !j.at[1]->aborted())
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    });
    Session s;
    CHECK_EQ(s.open(*j.at[0], "a", "", { 0, 1 }, 1 << 20), RAD_OK);
    j.at[0]->set_abort(-1, kAbortStopTimeout);
    CHECK_EQ(read_fault(*s.ctl()).reason, (uint32_t)kAbortStopTimeout);
    (void)s.close(20000);
    host.join();
}

TEST(a_followers_figures_answer_the_leaders_ask) {
    OneJob j(3);
    CardRow one;
    one.card = 7; one.vram = 1ll << 35; one.free = 5; one.used = 6; one.queues = 4; one.queues_idle = 3;
    one.integrated = true; one.busy = 12.5; one.power_w = 225; one.name = std::string(80, 'n');
    one.arch = "gfx1201"; one.bdf = "0000:03:00.0";
    int64_t raw[kStatFigures] = { 0 };
    card_pack(one, raw);
    CardRow got;
    card_unpack(raw, &got);
    CHECK_EQ(got.card, one.card);
    CHECK_EQ(got.vram, one.vram);
    CHECK_EQ(got.used, one.used);
    CHECK_EQ(got.queues_idle, one.queues_idle);
    CHECK(got.integrated);
    CHECK_EQ(got.busy, 12.5);
    CHECK_EQ(got.power_w, 225.0);
    CHECK_EQ(got.temp_c, -1.0);                 /* not known stays not known */
    CHECK_EQ(got.name, std::string(63, 'n'));   /* cut, never run on */
    CHECK_EQ(got.arch, one.arch);
    CHECK_EQ(got.bdf, one.bdf);

    std::atomic<int64_t> asked{ 0 }, in_full{ 0 };
    int64_t v[kStatFigures] = { 0 };
    bool fresh = true;
    CHECK(!stat_read(*j.at[0], 1, stat_ask(*j.at[0], false), false, v, 2, 20, &fresh));   /* nobody answers */
    CHECK(!fresh);
    {
        StatPoster p;
        p.start(j.at[1].get(), [&](int64_t* o, bool full) {
            if (full) in_full.fetch_add(1);
            o[0] = asked.fetch_add(1) + 1;
            o[kStatFigures - 1] = -o[0];
        });
        for (int k = 0; k < 50; ++k) {
            const int64_t before = asked.load();
            const bool full = k % 10 == 9;
            const uint64_t n = stat_ask(*j.at[0], full);
            REQUIRE(stat_read(*j.at[0], 1, n, full, v, kStatFigures, 20000, &fresh));
            CHECK(fresh);
            CHECK(v[0] > before || k == 0);     /* a fresh answer, not the last one */
            CHECK_EQ(v[kStatFigures - 1], -v[0]);
        }
        CHECK(in_full.load() >= 5);
        const uint64_t n = stat_ask(*j.at[0], false);
        CHECK(!stat_read(*j.at[0], 2, n, false, v, 2, 20));                       /* the third has none */
    }
    /* Its process is gone or busy: the last figures it gave, within the bound, and marked as old. */
    const int64_t last = asked.load();
    CHECK(stat_read(*j.at[0], 1, stat_ask(*j.at[0], false), false, v, 1, 20, &fresh));
    CHECK_EQ(v[0], last);
    CHECK(!fresh);
}

TEST(a_session_pins_in_the_jobs_one_ledger_and_admission_counts_the_other_models) {
    OneJob j(3);
    j.sup.ledger_set_limit(100);
    Ctl own, a, b;
    const std::string n = session_name(j.sup.job(), 77);
    CHECK_EQ(own.create(n, 2, 1 << 20, 7), RAD_OK);
    CHECK_EQ(a.open(n, 0, 2), RAD_OK);
    CHECK_EQ(b.open(n, 1, 2), RAD_OK);
    a.set_home(j.at[0].get());
    b.set_home(j.at[1].get());
    CHECK_EQ(a.ledger_limit(), (int64_t)100);
    CHECK_EQ(j.at[0]->ledger_reserve(30), RAD_OK);      /* another model's */
    CHECK_EQ(a.ledger_reserve(40), RAD_OK);
    CHECK_EQ(b.ledger_reserve(20), RAD_OK);
    CHECK_EQ(j.sup.ledger()->total.load(), (int64_t)90);
    CHECK_EQ(j.sup.ledger()->row[0].pinned.load(), (int64_t)70);
    CHECK_EQ(j.sup.ledger()->row[1].pinned.load(), (int64_t)20);
    std::string why;
    CHECK_EQ(b.ledger_reserve(11, &why), RAD_E_NOMEM);
    b.ledger_release(20);
    a.ledger_release(40);
    CHECK_EQ(j.sup.ledger()->total.load(), (int64_t)30);
    /* 6 GiB held outside this session's ranks' own plans: 2 x 0.5 GiB fit under 8, 2 x 2 do not. */
    j.at[0]->ledger_release(30);
    j.sup.ledger_set_limit(8 * kGiB);
    j.sup.ledger()->floor.store(0);
    CHECK_EQ(j.at[2]->ledger_reserve(6 * kGiB), RAD_OK);
    auto admit = [&](int64_t pool) {
        RankPlan p{};
        p.pool = pool;
        JobAdmitOut o0, o1;
        int s1 = 0;
        std::thread t([&] { s1 = b.agree_pins(p, 0, &o1); });
        const int s0 = a.agree_pins(p, 0, &o0);
        t.join();
        CHECK_EQ(s0, s1);
        return s0;
    };
    CHECK_EQ(admit(kGiB / 2), RAD_OK);
    CHECK_EQ(admit(2 * kGiB), RAD_E_NOMEM);
    /* The same 6 GiB in rank 1's own process count once, through its row. */
    j.at[2]->ledger_release(6 * kGiB);
    CHECK_EQ(j.at[1]->ledger_reserve(6 * kGiB), RAD_OK);
    b.set_home(j.at[1].get());
    CHECK_EQ(admit(kGiB / 2), RAD_OK);
    CHECK_EQ(admit(2 * kGiB), RAD_E_NOMEM);
}

TEST(a_session_pins_use_the_live_ledger_and_count_this_loads_ngram_once) {
    OneJob j(3);
    j.sup.ledger_set_limit(20 * kGiB);
    j.sup.ledger()->floor.store(0);
    /* Another model held 2 GiB in rank 0's process when the session opened, then freed it. */
    CHECK_EQ(j.at[0]->ledger_reserve(2 * kGiB), RAD_OK);
    Ctl own, a, b;
    const std::string n = session_name(j.sup.job(), 88);
    CHECK_EQ(own.create(n, 2, 1 << 20, 7), RAD_OK);
    CHECK_EQ(a.open(n, 0, 2), RAD_OK);
    CHECK_EQ(b.open(n, 1, 2), RAD_OK);
    a.set_home(j.at[0].get());
    b.set_home(j.at[1].get());
    auto admit = [&](int64_t limit, int64_t cap, int expected, int64_t pins) {
        j.sup.ledger_set_limit(limit);
        RankPlan p{};
        p.pool = kGiB;
        p.pinned_now = kGiB;  /* this load's planned n-gram charge on each rank */
        p.proc_cap = cap;
        JobAdmitOut o0, o1;
        int s1 = 0;
        std::thread t([&] { s1 = b.agree_pins(p, 0, &o1); });
        const int s0 = a.agree_pins(p, 0, &o0);
        t.join();
        CHECK_EQ(s0, expected);
        CHECK_EQ(s1, expected);
        CHECK_EQ(o0.pins, pins);
        CHECK_EQ(o1.pins, pins);
        CHECK_EQ(o0.what, o1.what);
    };
    j.at[0]->ledger_release(2 * kGiB);
    CHECK_EQ(j.at[2]->ledger_reserve(kGiB), RAD_OK);  /* outside the session */
    admit(5 * kGiB, 2 * kGiB, RAD_OK, 4 * kGiB);
    /* New live pins in just one participating process affect both job and process limits. */
    CHECK_EQ(j.at[0]->ledger_reserve(2 * kGiB), RAD_OK);
    admit(6 * kGiB, 4 * kGiB, RAD_E_NOMEM, 6 * kGiB);
    admit(7 * kGiB, 3 * kGiB, RAD_E_NOMEM, 6 * kGiB);
    admit(7 * kGiB, 4 * kGiB, RAD_OK, 6 * kGiB);
    j.at[0]->ledger_release(2 * kGiB);
    admit(5 * kGiB, 2 * kGiB, RAD_OK, 4 * kGiB);
}

/* ------------------------------------------------------------------ the stand-in child */
static int child_main(int argc, char** argv) {
    const std::string role = argc > 2 ? argv[2] : "";
    if (role == "follow" && argc >= 6) {
        Ctl c;
        if (c.open(argv[3], 1, 2) < 0) return 20;
        return follow_frames(c, std::strtoull(argv[4], nullptr, 10), std::strtoll(argv[5], nullptr, 10));
    }
    return 30;
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--ppc-child")) return child_main(argc, argv);
    return ::radtest::run_all(argc, argv);
}

#else

RAD_TEST_MAIN()

#endif
