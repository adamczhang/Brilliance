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
#include "ppc/wire.h"
#include "rad_types.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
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
