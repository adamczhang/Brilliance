/* ppc_load_share_test.cpp -- the read of the container a process-per-card job's ranks share
 * (core/ppc/load_share.h).
 *
 * Brilliance. Each rank is a thread with its own view of the job's control section, on the host
 * backend. The sweep itself (core/engine_load.cpp) is run for every rank over one file, and what it
 * placed and how much of the file each rank read are held to one process's sweep; then the read's
 * own rules: where it is cut, when the ranks read for themselves, and what a rank that fails or
 * dies in the middle does to the others. Windows only (a process-per-card job is). */
#include "rad_test.h"

#define RAD_LOADER_INTERNALS_TEST 1
#include "../core/engine_load.cpp"
#undef RAD_LOADER_INTERNALS_TEST

#include "format/radfile.h"
#include "ppc/load_share.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

using rad::ppc::Ctl;
using rad::ppc::LoadShare;
using Unit = LoadShare::Unit;

namespace {

/* A job of `world` ranks in this process: the supervisor's section and a view for each rank. */
struct Job {
    std::string id;
    Ctl owner;
    std::vector<std::unique_ptr<Ctl>> rank;
    bool ok = false;
    explicit Job(int world) {
        static int n = 0;
        id = "ls" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(n++);
        ok = owner.create(id, world, 64 * 1024, 1) == RAD_OK;
        for (int r = 0; ok && r < world; ++r) {
            rank.emplace_back(new Ctl());
            ok = rank.back()->open(id, r, world) == RAD_OK;
        }
    }
    void each(const std::function<void(int, Ctl*)>& run) {
        std::vector<std::thread> t;
        for (size_t r = 0; r < rank.size(); ++r)
            t.emplace_back([&, r] {
                rad_dev_set(0);
                run((int)r, rank[r].get());
            });
        for (std::thread& x : t) x.join();
    }
};

/* One weight of `rows` rows of 512 bytes; the byte at `at` is a function of `at`. */
constexpr int64_t kRow = 512;
uint8_t byte_at(int64_t at) { return (uint8_t)((uint64_t)at * 0x9e3779b97f4a7c15ull >> 56); }

struct File {
    std::string path;
    rad::RadFile file;
    int64_t offset = 0, rows = 0;
    bool ok = false;
    explicit File(int64_t n) : path(radtest::tmp_path("share.rad")), rows(n) {
        std::vector<uint8_t> data((size_t)(rows * kRow));
        for (size_t i = 0; i < data.size(); ++i) data[i] = byte_at((int64_t)i);
        rad::RadWriter w;
        if (w.begin(path.c_str()) != RAD_OK) return;
        w.set_arch("radtest");
        rad::RadWriter::Weight s;
        s.name = "w";
        s.enc = rad_enc_plain(RAD_BF16);
        s.rank = 2;
        s.shape[0] = rows;
        s.shape[1] = kRow / 2;
        const void* planes[] = { data.data() };
        if (w.add_weight(s, planes) < 0 || w.finish() != RAD_OK || file.open(path.c_str()) != RAD_OK) return;
        const auto* e = file.find("w");
        if (!e) return;
        offset = (int64_t)file.plane(*e, 0).offset;
        ok = true;
    }
    ~File() { file.close(); std::remove(path.c_str()); }
};

/* Rank `r` of `world`'s sweep of the file: its columns, or its rows. The bytes it read; -1 when it
 * failed or placed a wrong byte. */
int64_t sweep(File& f, int r, int world, bool columns, Ctl* job, int64_t* total = nullptr) {
    const int64_t wb = columns ? kRow / world : kRow, rows = columns ? f.rows : f.rows / world;
    const int64_t first = columns ? r * wb : r * rows * kRow;
    auto* dst = (uint8_t*)rad_dev_alloc(rows * wb, RAD_MEM_DEVICE);
    if (!dst) return -1;
    std::vector<rad::loader_test::LoadRun> runs;
    if (columns)
        runs.push_back({ f.offset + first, (rows - 1) * kRow + wb, dst, wb, kRow, rows, 0, 1, -1 });
    else
        runs.push_back({ f.offset + first, rows * wb, dst, rows * wb, rows * wb, 1, 0, 1, -1 });
    std::vector<rad::loader_test::StagedWeight> none;
    rad::loader_test::RelayoutPool pool(none);
    pool.start(2, 1 << 20);
    int64_t read = 0;
    rad::LoadProgress progress;
    bool good = rad::loader_test::sweep_container(&f.file, runs, { 0 }, &pool, &read, {}, &progress, 0, job) == RAD_OK;
    good = pool.finish() == RAD_OK && good;
    for (int64_t y = 0; good && y < rows; ++y)
        for (int64_t x = 0; good && x < wb; ++x) good = dst[y * wb + x] == byte_at(first + y * kRow + x);
    if (total) *total = progress.total.load();
    if (good && progress.read.load() != progress.total.load()) good = false;
    rad_dev_free(dst, RAD_MEM_DEVICE);
    return good ? read : -1;
}

}  // namespace

/* The point of it: a file of several windows is read once by the job, whatever the number of ranks,
 * and every rank has its own columns of it. */
TEST(the_ranks_read_the_container_once_between_them) {
    if (!rad::device_is_host()) SKIP("host backend only");
    File f((700ll << 20) / kRow);
    REQUIRE(f.ok);
    const int64_t whole = sweep(f, 0, 1, true, nullptr);
    REQUIRE(whole >= f.rows * kRow);
    for (int world : { 2, 4 }) {
        Job job(world);
        REQUIRE(job.ok);
        /* Twice: the second load's sections are its own. */
        for (int turn = 0; turn < 2; ++turn) {
            std::vector<int64_t> read((size_t)world, -1), total((size_t)world, 0);
            job.each([&](int r, Ctl* c) { read[(size_t)r] = sweep(f, r, world, true, c, &total[(size_t)r]); });
            int64_t sum = 0;
            for (int r = 0; r < world; ++r) {
                CHECK(read[(size_t)r] >= 0);
                CHECK_EQ(total[(size_t)r], whole);
                sum += read[(size_t)r];
            }
            CHECK_EQ(sum, whole);
        }
    }
}

/* Row shares overlap nowhere: nothing to share, and each rank reads its own. */
TEST(ranks_that_read_nothing_twice_read_for_themselves) {
    if (!rad::device_is_host()) SKIP("host backend only");
    File f((64ll << 20) / kRow);
    REQUIRE(f.ok);
    Job job(2);
    REQUIRE(job.ok);
    int64_t read[2] = {};
    job.each([&](int r, Ctl* c) { read[r] = sweep(f, r, 2, false, c); });
    CHECK_EQ(read[0], f.rows * kRow / 2);
    CHECK_EQ(read[1], f.rows * kRow / 2);
}

/* A rank whose windows cannot be mapped: every rank then reads for itself, and serves. The names
 * are taken here by events, which a section cannot be made over. */
TEST(a_rank_that_cannot_join_leaves_each_rank_its_own_read) {
    if (!rad::device_is_host()) SKIP("host backend only");
    File f((32ll << 20) / kRow);
    REQUIRE(f.ok);
    for (const char* what : { "-units", "-win" }) {
        Job job(2);
        REQUIRE(job.ok);
        std::vector<HANDLE> taken;
        for (int k = 1; k < 200; ++k)
            taken.push_back(CreateEventA(nullptr, TRUE, FALSE,
                                         rad::ppc::object_name(job.id, "load-" + std::to_string(k) + what).c_str()));
        int64_t read[2] = {};
        job.each([&](int r, Ctl* c) { read[r] = sweep(f, r, 2, true, c); });
        CHECK(read[0] >= f.rows * kRow - kRow);
        CHECK(read[1] >= f.rows * kRow - kRow);
        for (HANDLE h : taken) CloseHandle(h);
    }
}

namespace {
constexpr int64_t kWindow = 64 << 10;
/* Both ranks of `job` want the first `n` bytes; the shared read of them. */
std::vector<std::unique_ptr<LoadShare>> open_pair(Job& job, int64_t n, uint32_t stall_ms,
                                                  const std::vector<Unit>& more = {}) {
    std::vector<std::unique_ptr<LoadShare>> s(2);
    job.each([&](int r, Ctl* c) {
        std::vector<Unit> mine{ { 0, n, 0 } };
        if (r == 1) mine.insert(mine.end(), more.begin(), more.end());
        CHECK_OK(LoadShare::open(c, mine, n, kWindow, 8192, &s[(size_t)r], stall_ms));
    });
    return s;
}
}  // namespace

TEST(a_read_ends_before_a_weight_it_would_split) {
    if (!rad::device_is_host()) SKIP("host backend only");
    Job job(2);
    REQUIRE(job.ok);
    /* Overlapping weights of the two cards, one ahead of the other, and one longer than a window. */
    auto s = open_pair(job, 40 * kWindow, 1000,
                       { { 60000, 70000, 1 }, { 58000, 61000, 1 }, { 300000, 300000 + 2 * kWindow, 1 } });
    REQUIRE(s[0] && s[1]);
    for (auto& x : s) {
        CHECK_EQ(x->bytes(), 40 * kWindow);
        CHECK_EQ(x->windows(), LoadShare::kMaxWindows);
        CHECK_EQ(x->cut(0, 65536), 58000);
        CHECK_EQ(x->cut(0, 59000), 58000);
        CHECK_EQ(x->cut(0, 70000), 70000);
        CHECK_EQ(x->cut(58000, 60500), 60500);   /* nothing would be left before it */
        CHECK_EQ(x->cut(290000, 310000), 310000);
    }
}

/* Rank 1 takes a read and is gone: rank 0's waits end within the bound, by themselves; at once when
 * rank 1 says so, or the job is aborted (what the supervisor does when a rank's process ends). */
TEST(a_rank_that_dies_in_the_read_does_not_leave_the_others_waiting) {
    if (!rad::device_is_host()) SKIP("host backend only");
    enum { Dies, Fails, Aborted };
    for (int how : { Dies, Fails, Aborted }) {
        Job job(2);
        REQUIRE(job.ok);
        auto s = open_pair(job, 20 * kWindow, how == Dies ? 500 : LoadShare::kStallMs);
        REQUIRE(s[0] && s[1]);
        std::vector<size_t> reads;
        for (size_t k = 0; k < 20; ++k) reads.push_back(k);
        for (auto& x : s) x->plan(reads);
        s[0]->go();
        size_t k = 99;
        REQUIRE_EQ(s[1]->take(&k, {}), 1);
        CHECK_EQ(k, (size_t)0);
        const auto t0 = std::chrono::steady_clock::now();
        std::thread late([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (how == Fails) s[1]->fail(RAD_E_IO);
            if (how == Aborted) job.owner.set_abort(1, rad::ppc::kAbortRankDied);
        });
        /* Rank 0's reader goes on as far as there are free windows, then waits as its copies do. */
        int reader = 1;
        std::thread rd([&] {
            size_t mine = 0;
            while ((reader = s[0]->take(&mine, {})) == 1) s[0]->filled(mine, 1);
        });
        const int rc = s[0]->wait_read(0);
        rd.join();
        late.join();
        const int want = how == Dies ? RAD_E_STATE : how == Fails ? RAD_E_IO : RAD_E_CANCELLED;
        CHECK_EQ(rc, want);
        CHECK_EQ(reader, want);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30));
        CHECK_EQ(s[0]->read_bytes(), 7);   /* the seven other windows, and no further */
    }
}
#endif

RAD_TEST_MAIN()
