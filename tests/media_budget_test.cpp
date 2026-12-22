/* media_budget_test.cpp -- Brilliance: what preparing media may take (core/mm/media_budget.h) and
 * how much of a video is read and decoded (core/mm/video_work.h).
 *
 * The budget is driven directly, with byte counts of a few hundred. The video limits run against a
 * counted fake decoder, so a case can state how many frames were decoded and converted. The last
 * cases put the real decoder on the small clips of tests/data/media under small limits. */
#include "rad_test.h"
#include "rad_types.h"
#include "mm/media.h"
#include "mm/media_budget.h"
#include "mm/video_work.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace rad;
using namespace rad::mm;

namespace {

MediaBudgetLimits small(int64_t bytes, int32_t slots = 4, int32_t max_waiting = 8,
                        int64_t wait_ms = 20000) {
    MediaBudgetLimits l;
    l.bytes = bytes;
    l.slots = slots;
    l.max_waiting = max_waiting;
    l.wait_ms = wait_ms;
    return l;
}

/* One of the process's budgets under other limits for a case. */
struct Limits {
    MediaBudget&      b;
    MediaBudgetLimits before;
    Limits(MediaBudget& b_, const MediaBudgetLimits& l) : b(b_), before(b_.set_limits(l)) {}
    ~Limits() { b.set_limits(before); }
};

/* Until `n` wait in line, ten seconds at most. */
bool line_is(const MediaBudget& b, int64_t n) {
    for (int i = 0; i < 10000; ++i) {
        if (b.waiting() == n) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

std::vector<uint8_t> media_file(const char* name) {
    std::ifstream f(std::string(RAD_MEDIA_FIXTURES) + "/" + name, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::vector<int64_t> first_and_last(const VideoInfo& info, const void*) {
    if (info.n_frames <= 1) return { 0 };
    return { 0, info.n_frames - 1 };
}

/* 16-bit mono PCM at 16 kHz, `n` samples of a square wave. */
std::vector<uint8_t> wav(uint32_t n) {
    std::vector<uint8_t> b;
    auto text = [&](const char* s) { b.insert(b.end(), s, s + 4); };
    auto u = [&](uint32_t v, int bytes) {
        for (int i = 0; i < bytes; ++i) b.push_back((uint8_t)(v >> (8 * i)));
    };
    text("RIFF"); u(36 + 2 * n, 4); text("WAVE");
    text("fmt "); u(16, 4); u(1, 2); u(1, 2); u(16000, 4); u(32000, 4); u(2, 2); u(16, 2);
    text("data"); u(2 * n, 4);
    for (uint32_t i = 0; i < n; ++i) u(i / 40 % 2 ? 8000 : 57536, 2);
    return b;
}

/* A stream of `n` frames, each `w` x `h`, decoded in order as media.cpp's loop does: a packet is
 * read, its frame counted, then offered to the sampler. Counts what it did. */
struct FakeDecoder {
    int64_t n = 0, w = 4, h = 2;
    int     extra_packets = 0;      /* another stream's, before each frame */
    int64_t read = 0, decoded = 0, converted = 0;

    int run(Video* v, VideoWork* work, int64_t rgb_limit, std::string* why) {
        FrameSampler kept(v, rgb_limit);
        for (int64_t i = 0; i < n; ++i) {
            for (int k = 0; k <= extra_packets; ++k) {
                if (const int s = work->packet(why); s < 0) return s;
                ++read;
            }
            ++decoded;
            if (const int s = work->frame(w, h, why); s < 0) return s;
            const int s = kept.take(i, w, h, [&](Frame* to, std::string*) {
                ++converted;
                to->w = (int32_t)w;
                to->h = (int32_t)h;
                to->rgb.assign((size_t)(w * h * 3), (uint8_t)i);
                return (int)RAD_OK;
            }, why);
            if (s < 0) return s;
            if (s == 1) break;
        }
        return kept.finish(why);
    }
};

/* The frame each slot holds, by the value its pixels carry. */
std::vector<int> shown(const Video& v) {
    std::vector<int> out;
    for (const Frame& f : v.frames) out.push_back(f.rgb.empty() ? -1 : (int)f.rgb[0]);
    return out;
}

}  /* namespace */

/* ================================================================== the budget */

TEST(a_lease_counts_until_it_is_gone_however_it_ends) {
    MediaBudget b(small(1000, 4, 8, 0));
    std::string why;
    {
        MediaLease a;
        REQUIRE_EQ(b.acquire(600, 2, &a, &why), RAD_OK);
        CHECK_EQ(b.used(), (int64_t)600);
        CHECK_EQ(b.active_slots(), 2);
        MediaLease moved = std::move(a);
        CHECK(!a);
        CHECK_EQ(b.used(), (int64_t)600);
        MediaLease c;
        REQUIRE_EQ(b.acquire(100, 1, &c, &why), RAD_OK);
        c = std::move(moved);                        /* gives back its own 100 */
        CHECK_EQ(b.used(), (int64_t)600);
        CHECK_EQ(b.active_slots(), 2);
    }
    CHECK_EQ(b.used(), (int64_t)0);
    CHECK_EQ(b.active_slots(), 0);
}

TEST(a_full_budget_refuses_at_once_without_a_wait_and_serves_after_a_release) {
    MediaBudget b(small(1000, 2, 8, 0));
    std::string why;
    MediaLease a, c;
    REQUIRE_EQ(b.acquire(700, 1, &a, &why), RAD_OK);
    CHECK_EQ(b.acquire(400, 1, &c, &why), RAD_E_FULL);
    CHECK(!c);
    CHECK(why.find("retry") != std::string::npos);
    CHECK_EQ(b.used(), (int64_t)700);
    CHECK(!b.try_acquire(400, &c));
    CHECK_EQ(b.refused(), (int64_t)2);
    CHECK_EQ(b.acquire(300, 2, &c, &why), RAD_E_FULL);   /* the bytes fit, the slots do not */
    a.reset();
    CHECK_EQ(b.acquire(400, 1, &c, &why), RAD_OK);
}

TEST(a_cost_over_the_whole_budget_is_refused_even_when_idle) {
    MediaBudget b(small(1000, 2, 8, 0));
    std::string why;
    MediaLease big, other;
    CHECK_EQ(b.acquire(INT64_MAX, 9, &big, &why), RAD_E_INVAL);
    CHECK(!b.try_acquire(1001, &big));
    CHECK_EQ(b.used(), (int64_t)0);
    REQUIRE_EQ(b.acquire(1000, 9, &big, &why), RAD_OK);
    CHECK_EQ(b.used(), (int64_t)1000);
    CHECK_EQ(b.active_slots(), 2);
    CHECK(!big.grow(INT64_MAX));
    CHECK_EQ(b.resize(&big, 1001, &why), RAD_E_INVAL);
    CHECK_EQ(b.used(), (int64_t)1000);
    CHECK_EQ(b.acquire(1, 1, &other, &why), RAD_E_FULL);
    big.reset();
    REQUIRE_EQ(b.acquire(1, 1, &other, &why), RAD_OK);
    CHECK_EQ(b.acquire(INT64_MAX, 1, &big, &why), RAD_E_INVAL);
}

TEST(waiters_are_served_first_come_first_served) {
    MediaBudget b(small(1000));
    std::string why;
    MediaLease a;
    REQUIRE_EQ(b.acquire(1000, 1, &a, &why), RAD_OK);
    std::mutex m;
    std::vector<int> order;
    auto waiter = [&](int id, int64_t bytes) {
        MediaLease l;
        std::string w;
        const int s = b.acquire(bytes, 1, &l, &w);
        std::lock_guard<std::mutex> lk(m);
        order.push_back(s == RAD_OK ? id : -id);
    };
    std::thread first(waiter, 1, 900);
    const bool one = line_is(b, 1);
    std::thread second(waiter, 2, 200);                  /* fits sooner, and still waits its turn */
    const bool two = line_is(b, 2);
    MediaLease late;
    CHECK(!b.try_acquire(0, &late));                     /* nobody passes the line */
    CHECK_EQ(b.resize(&a, 500, &why), RAD_OK);           /* room for the second, not the first */
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_EQ(b.waiting(), (int64_t)2);
    a.reset();
    first.join();
    second.join();
    CHECK(one && two);
    CHECK(order == std::vector<int>({ 1, 2 }));
    CHECK_EQ(b.used(), (int64_t)0);
    CHECK_EQ(b.waiting(), (int64_t)0);
}

TEST(the_line_is_bounded_in_length_and_in_time) {
    std::string why;
    MediaBudget b(small(100, 4, /*max_waiting=*/1));
    MediaLease a;
    REQUIRE_EQ(b.acquire(100, 1, &a, &why), RAD_OK);
    int got = 1;
    std::thread w([&] {
        MediaLease l;
        std::string y;
        got = b.acquire(100, 1, &l, &y);
    });
    const bool waited = line_is(b, 1);
    MediaLease c;
    CHECK_EQ(b.acquire(1, 1, &c, &why), RAD_E_FULL);     /* the line is full */
    a.reset();
    w.join();
    CHECK(waited);
    CHECK_EQ(got, RAD_OK);

    MediaBudget t(small(100, 4, 8, /*wait_ms=*/30));
    MediaLease d, e;                                     /* gone before `t` is */
    REQUIRE_EQ(t.acquire(100, 1, &d, &why), RAD_OK);
    CHECK_EQ(t.acquire(1, 1, &e, &why), RAD_E_FULL);     /* the wait ran out */
    CHECK_EQ(t.waiting(), (int64_t)0);
    d.reset();
    CHECK_EQ(t.acquire(1, 1, &e, &why), RAD_OK);
}

TEST(a_client_that_left_leaves_the_line) {
    MediaBudget b(small(100));
    std::string why;
    MediaLease a, c;
    REQUIRE_EQ(b.acquire(100, 1, &a, &why), RAD_OK);
    std::atomic<bool> gone{false};
    const std::function<bool()> closed = [&] { return gone.load(); };
    int got = 0;
    std::thread w([&] {
        MediaCancelScope scope(&closed);
        MediaLease l;
        std::string y;
        got = b.acquire(100, 1, &l, &y);
    });
    const bool waited = line_is(b, 1);
    gone = true;
    w.join();
    CHECK(waited);
    CHECK_EQ(got, RAD_E_CANCELLED);
    CHECK_EQ(b.waiting(), (int64_t)0);
    CHECK_EQ(b.used(), (int64_t)100);
    a.reset();
    CHECK_EQ(b.acquire(100, 1, &c, &why), RAD_OK);
    /* The scope was that thread's alone, and nests. */
    CHECK(!MediaCancelScope::cancelled());
    {
        MediaCancelScope outer(&closed);
        CHECK(MediaCancelScope::cancelled());
        { MediaCancelScope inner(nullptr); CHECK(!MediaCancelScope::cancelled()); }
        CHECK(MediaCancelScope::cancelled());
    }
    CHECK(!MediaCancelScope::cancelled());
}

TEST(a_resize_shrinks_in_place_and_gives_up_its_share_to_grow) {
    MediaBudget b(small(1000, 4, 8, 0));
    std::string why;
    MediaLease a, c;
    REQUIRE_EQ(b.acquire(800, 2, &a, &why), RAD_OK);
    REQUIRE_EQ(b.resize(&a, 300, &why), RAD_OK);
    CHECK_EQ(b.used(), (int64_t)300);
    CHECK_EQ(b.active_slots(), 2);
    REQUIRE_EQ(b.acquire(600, 1, &c, &why), RAD_OK);
    CHECK(a.grow(100));
    CHECK(!a.grow(1));                                   /* full, and unchanged */
    CHECK_EQ(a.bytes(), (int64_t)400);
    CHECK_EQ(b.resize(&a, 500, &why), RAD_E_FULL);
    CHECK(!a);
    CHECK_EQ(b.used(), (int64_t)600);
    c.reset();
    CHECK_EQ(b.used(), (int64_t)0);
}

/* The header stated less than the frames turn out to be. */
TEST(media_larger_than_its_header_takes_the_rest_or_is_refused) {
    MediaBudget b(small(1000, 4, 8, 0));
    std::string why;
    {
        MediaLease a, other;
        int64_t charged = 200;
        REQUIRE_EQ(b.acquire(charged, 1, &a, &why), RAD_OK);
        REQUIRE_EQ(b.acquire(500, 1, &other, &why), RAD_OK);
        CHECK_EQ(media_cover(&a, &charged, 150, &why), RAD_OK);
        CHECK_EQ(b.used(), (int64_t)700);
        CHECK_EQ(media_cover(&a, &charged, 450, &why), RAD_OK);
        CHECK_EQ(charged, (int64_t)450);
        CHECK_EQ(b.used(), (int64_t)950);
        CHECK_EQ(media_cover(&a, &charged, 600, &why), RAD_E_FULL);
        CHECK_EQ(charged, (int64_t)450);
        other.reset();
        CHECK_EQ(media_cover(&a, &charged, 5000, &why), RAD_E_FULL);
        CHECK_EQ(media_cover(&a, &charged, 1000, &why), RAD_OK);
        CHECK_EQ(b.used(), (int64_t)1000);
    }
    CHECK_EQ(b.used(), (int64_t)0);
}

TEST(many_threads_never_pass_the_budget_and_all_finish) {
    MediaBudget b(small(1000, 3, 64));
    std::atomic<int64_t> now{0}, peak{0};
    std::atomic<int> ok{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([&, t] {
            for (int i = 0; i < 25; ++i) {
                const int64_t bytes = 100 + 97 * ((t + i) % 7);
                MediaLease l;
                std::string why;
                /* A small open cost, then the real one: decode_video's two steps. */
                if (b.acquire(10, 1, &l, &why) != RAD_OK || b.resize(&l, bytes, &why) != RAD_OK)
                    continue;
                const int64_t at = now.fetch_add(bytes) + bytes;
                for (int64_t p = peak.load(); at > p && !peak.compare_exchange_weak(p, at);) {}
                std::this_thread::yield();
                now.fetch_sub(bytes);
                ++ok;
            }
        });
    for (auto& t : ts) t.join();
    CHECK_EQ(ok.load(), 200);
    CHECK(peak.load() <= 1000);
    CHECK_EQ(b.used(), (int64_t)0);
    CHECK_EQ(b.active_slots(), 0);
}

TEST(a_cost_that_overflows_is_the_largest_there_is) {
    CHECK_EQ(media_bytes(1920, 1080, 3), (int64_t)6220800);
    CHECK_EQ(media_bytes(INT64_MAX, 2), INT64_MAX);
    CHECK_EQ(media_bytes(-1, 2), INT64_MAX);
    CHECK_EQ(media_sum(INT64_MAX, 1), INT64_MAX);
    CHECK_EQ(media_video_cost(INT64_MAX, 32768, 32768), INT64_MAX);
}

/* ================================================================== a video's work */

TEST(a_short_video_samples_as_it_did_and_stops_at_the_last_index) {
    FakeDecoder d;
    d.n = 100;
    Video v;
    v.index = { 0, 3, 3, 7 };
    VideoWork work;
    std::string why;
    REQUIRE_EQ(d.run(&v, &work, 1 << 20, &why), RAD_OK);
    CHECK(shown(v) == std::vector<int>({ 0, 3, 3, 7 }));
    CHECK_EQ(d.decoded, (int64_t)8);                     /* 92 frames were never decoded */
    CHECK_EQ(d.converted, (int64_t)3);                   /* a repeated index is a copy */
    CHECK_EQ(work.frames(), (int64_t)8);
}

TEST(a_stream_shorter_than_its_header_repeats_the_last_frame_kept) {
    FakeDecoder d;
    d.n = 5;
    Video v;
    v.index = { 0, 4, 8, 12 };
    VideoWork work;
    std::string why;
    REQUIRE_EQ(d.run(&v, &work, 1 << 20, &why), RAD_OK);
    CHECK(shown(v) == std::vector<int>({ 0, 4, 4, 4 }));

    d = FakeDecoder{};                                   /* nothing at all decoded */
    Video none;
    none.index = { 0 };
    CHECK_EQ(d.run(&none, &work, 1 << 20, &why), RAD_E_INVAL);
}

TEST(a_header_that_states_too_long_a_video_is_refused_before_the_decode) {
    VideoLimits l;
    l.frames = 100;
    l.pixels = 1000;
    const VideoWork work(l);
    std::string why;
    CHECK_EQ(work.plan(99, 5, 2, &why), RAD_OK);         /* 100 frames of 10 pixels */
    CHECK_EQ(work.plan(100, 1, 1, &why), RAD_E_INVAL);
    CHECK(why.find("limit of 100 frames") != std::string::npos);
    CHECK_EQ(work.plan(99, 11, 1, &why), RAD_E_INVAL);
    CHECK_EQ(work.plan(INT64_MAX, 32768, 32768, &why), RAD_E_INVAL);
    CHECK_EQ(work.counted(100, &why), RAD_OK);
    CHECK_EQ(work.counted(101, &why), RAD_E_INVAL);
}

/* The header is absent or wrong, so only the work itself can be counted. */
TEST(the_decode_ends_at_its_limit_whatever_the_header_said) {
    std::string why;
    VideoLimits l;
    l.frames = 10;
    {
        FakeDecoder d;
        d.n = 1000000;
        Video v;
        v.index = { 0, 999999 };
        VideoWork work(l);
        CHECK_EQ(d.run(&v, &work, 1 << 20, &why), RAD_E_INVAL);
        CHECK_EQ(d.decoded, (int64_t)11);
        CHECK_EQ(d.converted, (int64_t)1);
    }
    {
        /* Frames larger than the header's: their own size counts. */
        FakeDecoder d;
        d.n = 1000000;
        d.w = d.h = 10;
        Video v;
        v.index = { 999999 };
        VideoLimits p;
        p.pixels = 500;
        VideoWork work(p);
        CHECK_EQ(d.run(&v, &work, 1 << 20, &why), RAD_E_INVAL);
        CHECK_EQ(d.decoded, (int64_t)6);
    }
    {
        /* Packets of a stream nobody decodes count as well. */
        FakeDecoder d;
        d.n = 1000000;
        d.extra_packets = 9;
        Video v;
        v.index = { 999999 };
        VideoLimits p;
        p.packets = 25;
        VideoWork work(p);
        CHECK_EQ(d.run(&v, &work, 1 << 20, &why), RAD_E_INVAL);
        CHECK_EQ(d.read, (int64_t)25);
        CHECK_EQ(d.decoded, (int64_t)2);
    }
}

TEST(the_kept_frames_stay_inside_their_memory_limit) {
    std::string why;
    VideoWork work;
    FakeDecoder d;                                       /* 24 bytes a kept frame */
    d.n = 10;
    Video v;
    v.index = { 0, 1, 2 };
    CHECK_EQ(d.run(&v, &work, 71, &why), RAD_E_INVAL);
    CHECK_EQ(d.converted, (int64_t)2);
    d.n = 1;                                             /* the repeated tail counts too */
    CHECK_EQ(d.run(&v, &work, 71, &why), RAD_E_INVAL);
    CHECK_EQ(d.run(&v, &work, 72, &why), RAD_OK);
}

TEST(a_client_that_left_ends_the_decode_soon) {
    FakeDecoder d;
    d.n = 1000000;
    Video v;
    v.index = { 999999 };
    VideoWork work;
    std::string why;
    const std::function<bool()> closed = [&] { return d.decoded >= 50; };
    {
        MediaCancelScope scope(&closed);
        CHECK_EQ(d.run(&v, &work, 1 << 20, &why), RAD_E_CANCELLED);
    }
    CHECK(d.decoded >= 50 && d.decoded < 70);
    CHECK_EQ(why, std::string(kMediaCancelled));
}

/* ================================================================== the real decoder */

TEST(a_picture_waits_for_the_budget_before_it_is_decoded) {
#if defined(_WIN32)
    if (!image_decoder_available()) SKIP("no picture decoder in this build");
#else
    if (!decoder_available()) SKIP("no media decoder in this build");
#endif
    const std::vector<uint8_t> png = media_file("red.png");
    REQUIRE(!png.empty());
    MediaBudget& b = media_budget();
    Limits limits(b, small((int64_t)64 << 20, 4, 8, 0));
    std::string why;
    Frame f;
    FrameRGBA fa;
    MediaLease all;
    REQUIRE_EQ(b.acquire(b.capacity(), 1, &all, &why), RAD_OK);
    CHECK_EQ(decode_image(png.data(), png.size(), 1 << 20, &f, &why), RAD_E_FULL);
    CHECK_EQ(decode_image_rgba(png.data(), png.size(), 1 << 20, &fa, &why), RAD_E_FULL);
    CHECK(f.rgb.empty() && fa.rgba.empty());
    all.reset();

    /* A bad file, a refused size, then a good one: each gives its share back. */
    const std::vector<uint8_t> noise(256, 0x5a);
    CHECK(decode_image(noise.data(), noise.size(), 1 << 20, &f, &why) < 0);
    CHECK_EQ(b.used(), (int64_t)0);
    CHECK(decode_image(png.data(), png.size(), 32 * 32 - 1, &f, &why) < 0);
    CHECK_EQ(b.used(), (int64_t)0);
    REQUIRE_EQ(decode_image(png.data(), png.size(), 1 << 20, &f, &why), RAD_OK);
    CHECK_EQ(f.w, 32);
    CHECK_EQ(b.used(), (int64_t)0);
    CHECK_EQ(b.active_slots(), 0);

    /* A caller that goes on with the pixels keeps the share, sized for the picture. */
    MediaLease kept;
    REQUIRE_EQ(decode_image(png.data(), png.size(), 1 << 20, &f, &why, &kept), RAD_OK);
    CHECK_EQ(b.used(), media_image_cost(32, 32));
    kept.reset();
    CHECK_EQ(b.used(), (int64_t)0);
}

/* Four frames of 64 x 64: a container that states its length and one that does not (.ts), whose
 * packets are counted first. */
TEST(real_clips_decode_inside_their_limits_and_are_refused_past_them) {
    if (!decoder_available()) SKIP("no media decoder in this build");
    MediaBudget& b = media_budget();
    for (const char* name : { "red-h264.mp4", "red-h264.ts", "red-h264.mkv", "red-vp9.webm" }) {
        const std::vector<uint8_t> clip = media_file(name);
        REQUIRE(!clip.empty());
        auto decode = [&](const VideoLimits& l, Video* v, std::string* why) {
            const int s = decode_video(clip.data(), clip.size(), first_and_last, nullptr, 1 << 20,
                                       v, why, nullptr, &l);
            if (b.used() != 0 || b.active_slots() != 0) return 1;   /* a lease was left behind */
            return s;
        };
        std::string why;
        {
            Video v;
            const int s = decode(VideoLimits{}, &v, &why);
            if (s != RAD_OK) std::printf("  %s: %s\n", name, why.c_str());
            CHECK_EQ(s, RAD_OK);
            CHECK(v.frames.size() == 2 && v.frames[1].w == 64);
        }
        VideoLimits l;
        l.frames = 2;
        Video v;
        CHECK_EQ(decode(l, &v, &why), RAD_E_INVAL);
        l = VideoLimits{};
        l.pixels = 64 * 64 * 2;
        CHECK_EQ(decode(l, &v, &why), RAD_E_INVAL);
        l = VideoLimits{};
        l.packets = 1;
        CHECK_EQ(decode(l, &v, &why), RAD_E_INVAL);
        l = VideoLimits{};
        l.rgb_bytes = 64 * 64 * 3;
        CHECK_EQ(decode(l, &v, &why), RAD_E_INVAL);

        const std::function<bool()> closed = [] { return true; };
        MediaCancelScope scope(&closed);
        CHECK_EQ(decode(VideoLimits{}, &v, &why), RAD_E_CANCELLED);
    }
}

TEST(video_and_audio_wait_for_the_same_budget) {
    if (!decoder_available()) SKIP("no media decoder in this build");
    const std::vector<uint8_t> clip = media_file("red-h264.mp4"), sound = wav(1600);
    REQUIRE(!clip.empty());
    MediaBudget& b = media_budget();
    Limits limits(b, small((int64_t)64 << 20, 4, 8, 0));
    std::string why;
    Video v;
    std::vector<float> pcm;
    {
        MediaLease all;
        REQUIRE_EQ(b.acquire(b.capacity(), 1, &all, &why), RAD_OK);
        CHECK_EQ(decode_video(clip.data(), clip.size(), first_and_last, nullptr, 1 << 20, &v, &why),
                 RAD_E_FULL);
        CHECK(v.frames.empty());
        CHECK_EQ(decode_audio(sound.data(), sound.size(), 16000, 16000, &pcm, &why), RAD_E_FULL);
        CHECK(pcm.empty());
    }
    {
        const std::function<bool()> closed = [] { return true; };
        MediaCancelScope scope(&closed);
        CHECK_EQ(decode_audio(sound.data(), sound.size(), 16000, 16000, &pcm, &why),
                 RAD_E_CANCELLED);
        CHECK_EQ(b.used(), (int64_t)0);
    }
    CHECK_EQ(decode_video(clip.data(), clip.size(), first_and_last, nullptr, 1 << 20, &v, &why),
             RAD_OK);
    CHECK_EQ(decode_audio(sound.data(), sound.size(), 16000, 16000, &pcm, &why), RAD_OK);
    CHECK_EQ(pcm.size(), (size_t)1600);
    CHECK_EQ(b.used(), (int64_t)0);
    CHECK_EQ(b.active_slots(), 0);
}
