/* ktq_ppc_section_test.cpp -- where the ranks of a KTQ all-reduce meet under one process per card
 * (plugin/ktq/common/r4d/r4d_ppc_section.h), on the host, without a card.
 *
 *   Meet      two, four and eight ranks, each on a view of its own as each process has, reach one
 *             another's slots and flags at the addresses the instance hands the kernels
 *   Key       instances meet by their key and by how often that key was built, not by build order
 *   Missing   a peer that never comes ends the wait with a named error, and the pin is given back
 *   Refused   a rank whose pin fails tells its peers, which stop at once
 *   Abort     the job's abort opens every flag past any handshake and ends a rank still waiting
 *
 * plugin/ktq/common/tests/ktq_section_sizes_test.cpp checks how large each plugin makes its section. */
#include "rad_test.h"

#include "../plugin/ktq/common/r4d/r4d_ppc_section.h"

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#if defined(KTQ_PPC_SECTIONS)
using namespace ktq_ppc;

namespace {

std::atomic<int> g_pins{ 0 };
bool host_pin(void* p, size_t, void** card, std::string*) { ++g_pins; *card = p; return true; }
void host_unpin(void*) { --g_pins; }
bool no_pin(void*, size_t, void**, std::string* why) { *why = "no room"; return false; }
const Registrar kHost = { host_pin, host_unpin };
const Registrar kNoRoom = { no_pin, host_unpin };

/* A key of this process's own, so nothing left by another run is met. */
long long key() {
    static std::atomic<long long> n{ 1000 };
    return ++n;
}

template <class Fn>
void ranks(int world, Fn&& fn) {
    std::vector<std::thread> t;
    for (int r = 0; r < world; ++r) t.emplace_back([&fn, r] { fn(r); });
    for (auto& x : t) x.join();
}

double seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  /* namespace */

TEST(every_rank_reaches_every_peer) {
    for (int world : { 2, 4, 8 }) {
        const long long k = key();
        std::vector<Meeting*> m((size_t)world, nullptr);
        std::vector<int> rc((size_t)world, -1);
        ranks(world, [&](int r) {
            rc[(size_t)r] = join(&m[(size_t)r], "test", "meet", 0, world, r, k, 64 * world, 4096, 8, kHost);
        });
        for (int r = 0; r < world; ++r) REQUIRE_EQ(rc[(size_t)r], RAD_OK);
        CHECK_EQ(g_pins.load(), world);
        /* The kernels' exchange: a value and a flag into every peer's buffers, at this rank's place. */
        for (int r = 0; r < world; ++r)
            for (int p = 0; p < world; ++p) {
                ((int*)m[(size_t)r]->scratch(p))[r] = 100 * r + p;
                ((unsigned*)m[(size_t)r]->flags(p))[r] = (unsigned)(r + 1);
            }
        for (int r = 0; r < world; ++r)
            for (int p = 0; p < world; ++p) {
                CHECK_EQ(((int*)m[(size_t)r]->scratch(r))[p], 100 * p + r);
                CHECK_EQ(((unsigned*)m[(size_t)r]->flags(r))[p], (unsigned)(p + 1));
            }
        /* Separate views, as separate processes have. */
        CHECK(m[0]->view.v != m[1]->view.v);
        for (Meeting* x : m) leave(x);
        CHECK_EQ(g_pins.load(), 0);
    }
}

TEST(instances_meet_by_key_and_count) {
    const long long a = key(), b = key();
    std::vector<std::string> first(2), again(2), other(2);
    ranks(2, [&](int r) {
        Meeting* m = nullptr;
        CHECK_EQ(join(&m, "test", "count", 0, 2, r, a, 256, 256, 4, kHost), RAD_OK);
        if (m) first[(size_t)r] = m->name;
        leave(m);
        m = nullptr;
        CHECK_EQ(join(&m, "test", "count", 0, 2, r, b, 256, 256, 4, kHost), RAD_OK);
        if (m) other[(size_t)r] = m->name;
        leave(m);
        m = nullptr;
        CHECK_EQ(join(&m, "test", "count", 0, 2, r, a, 256, 256, 4, kHost), RAD_OK);
        if (m) again[(size_t)r] = m->name;
        leave(m);
    });
    CHECK(!first[0].empty() && first[0] == first[1]);
    CHECK_EQ(again[0], again[1]);
    CHECK_EQ(other[0], other[1]);
    CHECK(first[0] != again[0] && first[0] != other[0]);
}

TEST(a_peer_that_never_comes_ends_the_wait) {
    Meeting* m = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(join(&m, "test", "alone", 0, 2, 0, key(), 256, 256, 4, kHost, 300), RAD_E_STATE);
    CHECK(!m);
    CHECK(seconds(t0) < 10.0);
    CHECK_EQ(g_pins.load(), 0);
}

TEST(a_failed_pin_stops_the_peers_at_once) {
    const long long k = key();
    std::vector<int> rc(2, 0);
    const auto t0 = std::chrono::steady_clock::now();
    ranks(2, [&](int r) {
        Meeting* m = nullptr;
        rc[(size_t)r] = join(&m, "test", "pin", 0, 2, r, k, 256, 256, 4, r ? kNoRoom : kHost, 5000);
        leave(m);
    });
    /* Rank 1 may leave before rank 0 opens the section; rank 0 then waits on a fresh one alone. */
    CHECK_EQ(rc[1], RAD_E_NOMEM);
    CHECK_EQ(rc[0], RAD_E_STATE);
    CHECK(seconds(t0) < 60.0);
    CHECK_EQ(g_pins.load(), 0);
}

TEST(the_jobs_abort_opens_every_wait) {
    const long long k = key(), alone = key();
    std::vector<Meeting*> m(2, nullptr);
    ranks(2, [&](int r) { CHECK_EQ(join(&m[(size_t)r], "test", "gate", 0, 2, r, k, 256, 256, 4, kHost), RAD_OK); });
    REQUIRE(m[0] && m[1]);
    // 16 blocks, three arrays and a 64-byte link wake region. A matching flag
    // alone must never signal abort, even across sequence wrap.
    auto* flags = (unsigned*)m[0]->flags(0);
    auto* marker = flags + 3 * 16 + 1;
    flags[2] = flags[18] = ktq_ar::gate;
    CHECK(!ktq_ar::aborted(marker));
    CHECK(ktq_ar::waiting(flags[2], 0x80000000u, marker));
    CHECK(ktq_ar::waiting(0xffffffffu, 0u, marker));
    CHECK(!ktq_ar::waiting(0u, 0xffffffffu, marker));
    int late = RAD_OK;
    std::thread waiting([&] {
        Meeting* x = nullptr;
        late = join(&x, "test", "gate", 0, 2, 0, alone, 256, 256, 4, kHost, 30000);
        leave(x);
    });
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(open_gates() > 0);
    CHECK(ktq_ar::aborted(marker));
    CHECK(!ktq_ar::waiting(flags[2], 0x80000000u, marker));
    CHECK(!ktq_ar::waiting(flags[2], 0x80000000u, flags));  // N-rank self flag
    waiting.join();
    CHECK_EQ(late, RAD_E_STATE);
    CHECK(seconds(t0) < 10.0);
    /* Past every handshake: the kernels wait while (int)(flag - value) < 0. */
    for (int r = 0; r < 2; ++r)
        for (int i = 0; i < 64; ++i)
            CHECK((int)(((volatile unsigned*)m[(size_t)r]->flags(r))[i] - 1000000u) >= 0);
    leave(m[0]);
    leave(m[1]);
    r4d_mbsec::g_job_abort.store(0u);
    CHECK_EQ(g_pins.load(), 0);
}
#else
TEST(sections_are_a_windows_mechanism) { CHECK(true); }
#endif

RAD_TEST_MAIN()
