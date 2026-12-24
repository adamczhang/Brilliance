#include "ppc/stats.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace rad {
namespace ppc {

namespace {
void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

void put_text(const std::string& s, int64_t* v, int words) {
    char b[64] = { 0 };
    const size_t n = std::min(s.size(), (size_t)words * 8 - 1);
    std::memcpy(b, s.data(), n);
    std::memcpy(v, b, (size_t)words * 8);
}
std::string get_text(const int64_t* v, int words) {
    char b[65] = { 0 };
    std::memcpy(b, v, (size_t)words * 8);
    return b;
}
int64_t milli(double x) { return x < 0 ? -1 : (int64_t)std::llround(x * 1000); }
double  unmilli(int64_t x) { return x < 0 ? -1 : (double)x / 1000; }
}  /* namespace */

void StatPoster::start(Ctl* ctl, Fill fill) {
    stop();
    if (!ctl || !ctl->on() || ctl->rank() < 1) return;
    quit_.store(false);
    thread_ = std::thread([this, ctl, fill = std::move(fill)] {
        RankStatus& asks = *ctl->status(0);
        RankStatus& me = *ctl->status(ctl->rank());
        int64_t v[kStatFigures] = { 0 };
        int quiet = 1000;
        while (!quit_.load(std::memory_order_acquire)) {
            const int64_t full = asks.stat[1].load(std::memory_order_acquire);
            const int64_t n = asks.stat[0].load(std::memory_order_acquire);
            const bool want_full = full != me.stat[1].load(std::memory_order_relaxed);
            if (n == me.stat[0].load(std::memory_order_relaxed) && !want_full) {
                /* Quick while someone is looking, slow once nobody has for a second. */
                quiet = std::min(quiet + 1, 1000);
                nap(quiet < 500 ? 1 : 20);
                continue;
            }
            quiet = 0;
            fill(v, want_full);
            me.stats_seq.fetch_add(1, std::memory_order_acq_rel);
            for (int i = 0; i < kStatFigures; ++i) me.stat[2 + i].store(v[i], std::memory_order_release);
            me.stats_seq.fetch_add(1, std::memory_order_acq_rel);
            if (want_full) me.stat[1].store(full, std::memory_order_release);
            me.stat[0].store(n, std::memory_order_release);
        }
    });
}

void StatPoster::stop() {
    quit_.store(true, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
}

uint64_t stat_ask(Ctl& ctl, bool full) {
    RankStatus* s = ctl.status(0);
    if (!s) return 0;
    if (full) s->stat[1].fetch_add(1, std::memory_order_acq_rel);
    return (uint64_t)s->stat[0].fetch_add(1, std::memory_order_acq_rel) + 1;
}

bool stat_read(Ctl& ctl, int r, uint64_t n, bool full, int64_t* v, int count, uint32_t wait_ms, bool* fresh) {
    if (fresh) *fresh = false;
    RankStatus* s = ctl.status(r);
    RankStatus* asks = ctl.status(0);
    if (!s || !asks || r < 1 || count > kStatFigures) return false;
    const int64_t f = asks->stat[1].load(std::memory_order_acquire);
    const auto t0 = std::chrono::steady_clock::now();
    auto answered = [&] {
        return (uint64_t)s->stat[0].load(std::memory_order_acquire) >= n &&
               (!full || s->stat[1].load(std::memory_order_acquire) >= f);
    };
    while (!answered() && !ctl.aborted() && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(wait_ms))
        nap(1);
    if (!s->stat[0].load(std::memory_order_acquire)) return false;
    const bool now = answered();   /* before the figures: a later answer only makes them newer */
    for (int k = 0; k < 100; ++k) {
        const uint64_t a = s->stats_seq.load(std::memory_order_acquire);
        if (!(a & 1)) {
            for (int i = 0; i < count; ++i) v[i] = s->stat[2 + i].load(std::memory_order_acquire);
            if (s->stats_seq.load(std::memory_order_acquire) == a) {
                if (fresh) *fresh = now;
                return true;
            }
        }
        nap(1);
    }
    return false;
}

void card_pack(const CardRow& c, int64_t* v) {
    v[0] = c.card;
    v[1] = c.vram;
    v[2] = c.free;
    v[3] = c.used;
    v[4] = c.queues;
    v[5] = c.queues_idle;
    v[6] = c.integrated;
    v[7] = milli(c.busy);
    v[8] = milli(c.power_w);
    v[9] = milli(c.temp_c);
    put_text(c.name, v + 10, 8);
    put_text(c.arch, v + 18, 3);
    put_text(c.bdf, v + 21, 3);
}
void card_unpack(const int64_t* v, CardRow* c) {
    c->card = v[0];
    c->vram = v[1];
    c->free = v[2];
    c->used = v[3];
    c->queues = v[4];
    c->queues_idle = v[5];
    c->integrated = v[6] != 0;
    c->busy = unmilli(v[7]);
    c->power_w = unmilli(v[8]);
    c->temp_c = unmilli(v[9]);
    c->name = get_text(v + 10, 8);
    c->arch = get_text(v + 18, 3);
    c->bdf = get_text(v + 21, 3);
}

}  /* namespace ppc */
}  /* namespace rad */
