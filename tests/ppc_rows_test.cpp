/* ppc_rows_test.cpp -- PPC-1's rows section (core/ppc/rows.h): what the leader prepared for every
 * card, and a follower's lane back.
 *
 * A payload several times the section reaches two followers whole, in order, at different speeds; a
 * leader that names no piece is told to; the job's abort and a follower that never reads end the
 * leader's wait; a follower's lane is its own; a section of another job is refused; the size
 * follows from the world alone and is in the job's host plan. CPU only, nothing pinned. Windows
 * only (a PPC job is). */
#include "rad_test.h"
#include "ppc/ctl.h"
#include "ppc/rows.h"
#include "ppc/wire.h"
#include "rad_types.h"

#include <atomic>
#include <chrono>
#include <cstring>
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

TEST(the_section_is_sized_by_the_world_and_planned_once) {
    CHECK_EQ(rows_section_bytes(1), (int64_t)0);
    CHECK_EQ(rows_section_bytes(2), 4096 + kRowsDownBytes + kRowsUpBytes + kRowsReplyBytes);
    CHECK_EQ(rows_section_bytes(4) - rows_section_bytes(3), kRowsUpBytes + kRowsReplyBytes);
    CHECK_EQ(job_misc(4), kLeaderMisc + 3 * kFollowerMisc + rows_section_bytes(4));
    CHECK_EQ(job_misc(1), kLeaderMisc);
}

TEST(the_checksum_sees_every_byte_and_the_length) {
    std::vector<uint8_t> b(100);
    for (size_t i = 0; i < b.size(); ++i) b[i] = (uint8_t)(i * 7);
    const uint64_t h = rows_sum(b.data(), 100);
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] ^= 0x10;
        CHECK(rows_sum(b.data(), 100) != h);
        b[i] ^= 0x10;
    }
    CHECK_EQ(rows_sum(b.data(), 100), h);
    CHECK(rows_sum(b.data(), 99) != h);
    std::vector<uint8_t> zeros(64, 0);
    CHECK(rows_sum(zeros.data(), 32) != rows_sum(zeros.data(), 64));
}

#if defined(_WIN32)
namespace {

struct Job {
    std::string id;
    Ctl sup;
    std::vector<std::unique_ptr<Ctl>> ctl;
    std::vector<std::unique_ptr<Rows>> rows;
    bool ok = false;
    explicit Job(int world) {
        static std::atomic<int> n{ 0 };
        id = "rows" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n.fetch_add(1));
        if (sup.create(id, world, 1 << 20, 1234) < 0) return;
        for (int r = 0; r < world; ++r) {
            ctl.push_back(std::make_unique<Ctl>());
            rows.push_back(std::make_unique<Rows>());
            if (ctl.back()->open(id, r, world) < 0) return;
        }
        ok = rows[0]->create(ctl[0].get()) == RAD_OK;
        for (int r = 1; r < world; ++r) ok = ok && rows[(size_t)r]->open(ctl[(size_t)r].get()) == RAD_OK;
    }
};

uint8_t byte_at(int64_t i) { return (uint8_t)((uint64_t)i * 2654435761u >> 13); }

}  /* namespace */

TEST(a_payload_larger_than_the_section_arrives_whole) {
    Job j(3);
    REQUIRE(j.ok);
    /* Odd piece sizes, so pieces end anywhere and the area wraps in the middle of nothing. */
    constexpr int64_t kTotal = 5 * kRowsDownBytes / 2 + 12345;
    std::vector<uint8_t> src((size_t)kTotal);
    for (int64_t i = 0; i < kTotal; ++i) src[(size_t)i] = byte_at(i);
    std::atomic<int> bad{ 0 };
    std::vector<std::thread> th;
    for (int f = 1; f < 3; ++f)
        th.emplace_back([&, f] {
            std::vector<uint8_t> got((size_t)kTotal, 0);
            int64_t have = 0;
            while (have < kTotal) {
                const uint8_t* p = nullptr;
                uint16_t type = 0;
                int64_t n = 0;
                if (j.ctl[(size_t)f]->ring_next(&p, &type, &n, 20000) < 0) { ++bad; return; }
                for (; n >= (int64_t)sizeof(SecRows); n -= sizeof(SecRows), p += sizeof(SecRows)) {
                    SecRows s;
                    std::memcpy(&s, p, sizeof s);
                    const uint8_t* q = j.rows[(size_t)f]->at(s.off, s.bytes);
                    if (!q || s.at != have || rows_sum(q, s.bytes) != s.sum) { ++bad; return; }
                    std::memcpy(got.data() + s.at, q, (size_t)s.bytes);
                    j.rows[(size_t)f]->done(s.off, s.bytes);
                    if (j.rows[(size_t)f]->at(s.off, s.bytes)) ++bad;   /* its bytes may be reused now */
                    have += s.bytes;
                }
                j.ctl[(size_t)f]->ring_done();
                if (f == 2) std::this_thread::sleep_for(std::chrono::milliseconds(3));
            }
            if (std::memcmp(got.data(), src.data(), (size_t)kTotal)) ++bad;
        });
    std::vector<SecRows> named;
    int sends = 0;
    auto send = [&] {
        for (int f = 1; f < 3; ++f)
            if (j.ctl[0]->ring_write(f, kFrameRaw, named.data(), (int64_t)(named.size() * sizeof(SecRows)),
                                     20000) < 0) ++bad;
        j.rows[0]->sent();
        named.clear();
        ++sends;
    };
    for (int64_t at = 0; at < kTotal && !bad;) {
        if (j.rows[0]->must_send()) send();
        SecRows s{};
        s.at = at;
        s.bytes = std::min<int64_t>(kTotal - at, at % 3 ? Rows::kPiece : Rows::kPiece - 4097);
        s.sum = rows_sum(src.data() + at, s.bytes);
        if (j.rows[0]->put(src.data() + at, s.bytes, &s.off, 20000) < 0) { ++bad; break; }
        named.push_back(s);
        at += s.bytes;
    }
    send();
    if (bad) j.ctl[0]->set_abort(0, kAbortTest);
    for (auto& t : th) t.join();
    CHECK_EQ(bad.load(), 0);
    CHECK(sends >= 4);
}

TEST(pieces_nobody_was_told_of_are_never_waited_for) {
    Job j(2);
    REQUIRE(j.ok);
    std::vector<uint8_t> b((size_t)Rows::kPiece, 1);
    uint64_t off = 0;
    CHECK_EQ(j.rows[0]->put(b.data(), Rows::kPiece, &off, 100), RAD_OK);
    CHECK(!j.rows[0]->must_send());
    CHECK_EQ(j.rows[0]->put(b.data(), Rows::kPiece, &off, 100), RAD_OK);
    CHECK(j.rows[0]->must_send());
    CHECK_EQ(j.rows[0]->put(b.data(), 1, &off, 100), RAD_E_STATE);
    CHECK_EQ(j.rows[0]->put(b.data(), Rows::kPiece + 1, &off, 100), RAD_E_INVAL);
    /* Told, and not reading: the wait ends at its bound, and at once on the job's abort. */
    j.rows[0]->sent();
    CHECK_EQ(j.rows[0]->put(b.data(), Rows::kPiece, &off, 100), RAD_OK);
    CHECK_EQ(j.rows[0]->put(b.data(), Rows::kPiece, &off, 100), RAD_OK);
    j.rows[0]->sent();
    CHECK_EQ(j.rows[0]->put(b.data(), 1, &off, 50), RAD_E_FULL);
    std::thread t([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        j.ctl[1]->set_abort(1, kAbortTest);
    });
    CHECK_EQ(j.rows[0]->put(b.data(), 1, &off, 20000), RAD_E_CANCELLED);
    t.join();
}

TEST(a_reply_names_its_request_and_is_cut_to_its_cell) {
    Job j(4);
    REQUIRE(j.ok);
    std::memset(j.rows[3]->lane(3), 0xff, (size_t)kRowsUpBytes);   /* the last lane ends before the cells */
    int st = 7;
    std::string why = "untouched";
    for (int f = 1; f < 4; ++f) CHECK(!j.rows[0]->answered(f, 1, &st, &why));
    j.rows[1]->answer(1, RAD_OK, "");
    j.rows[2]->answer(1, RAD_E_NOTFOUND, "no such file");
    j.rows[3]->answer(1, RAD_E_SHAPE, std::string(10000, 'x'));
    REQUIRE(j.rows[0]->answered(1, 1, &st, &why));
    CHECK_EQ(st, RAD_OK);
    CHECK(why.empty());
    REQUIRE(j.rows[0]->answered(2, 1, &st, &why));
    CHECK_EQ(st, RAD_E_NOTFOUND);
    CHECK_EQ(why, std::string("no such file"));
    REQUIRE(j.rows[0]->answered(3, 1, &st, &why));
    CHECK_EQ(st, RAD_E_SHAPE);
    CHECK(why.size() > 1000 && why.size() < (size_t)kRowsReplyBytes);
    CHECK(!j.rows[0]->answered(1, 2, &st, &why));
    CHECK(!j.rows[0]->answered(0, 1, &st, &why));
    CHECK(!j.rows[0]->answered(4, 1, &st, &why));
}

TEST(a_follower_has_a_lane_of_its_own_and_cannot_send_down) {
    Job j(3);
    REQUIRE(j.ok);
    for (int f = 1; f < 3; ++f) std::memset(j.rows[(size_t)f]->lane(f), f, (size_t)kRowsUpBytes);
    for (int f = 1; f < 3; ++f) {
        const uint8_t* p = j.rows[0]->lane(f);
        REQUIRE(p != nullptr);
        CHECK_EQ((int)p[0], f);
        CHECK_EQ((int)p[kRowsUpBytes - 1], f);
    }
    CHECK(j.rows[0]->lane(0) == nullptr);
    CHECK(j.rows[0]->lane(3) == nullptr);
    uint64_t off = 0;
    CHECK_EQ(j.rows[1]->put("x", 1, &off, 100), RAD_E_STATE);
    CHECK(j.rows[1]->at(1, 8) == nullptr);                        /* not where a piece starts */
    CHECK(j.rows[1]->at((uint64_t)kRowsDownBytes - 64, 128) == nullptr);   /* past the end */
}

TEST(a_section_that_is_not_the_jobs_is_refused) {
    Job j(2);
    REQUIRE(j.ok);
    Rows again;
    CHECK(again.create(j.ctl[0].get()) < 0);      /* it exists */
    CHECK(again.open(j.ctl[0].get()) < 0);        /* the leader makes it, it does not join it */
    Job other(2);
    REQUIRE(other.ok);
    other.rows[0]->close();
    other.rows[1]->close();
    CHECK(again.open(other.ctl[1].get()) < 0);    /* its leader's section is gone */
}
#endif

RAD_TEST_MAIN()
