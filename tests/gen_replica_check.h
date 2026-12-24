/* gen_replica_check.h -- Brilliance: a generator driver's next pass, also carried to a rank in another
 * process (core/gen/replica.h) and compared there.
 *
 * `crossed(drv, step)` stands for `drv.next(step)` in the drivers' tests, so every pass they stage is
 * checked: the record is made and applied to a replica whose slabs start out different, and every
 * number of the batch, every pointer's place and every byte the pass staged must be the leader's. */
#pragma once
#include "gen/replica.h"
#include "rad_test.h"

#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gen_replica_check {

using namespace rad;

struct Pointers {
    std::vector<std::pair<std::string, const char*>> all;
    template <class T> void operator()(T*& p, const char* name) {
        all.emplace_back(name, reinterpret_cast<const char*>(p));
        p = nullptr;
    }
};

/* The batch taken apart: every pointer in the lists' order, and what is left of each struct. */
inline Pointers take_apart(const RadBatch& src, std::string* rest) {
    Pointers ps;
    auto add = [&](auto s) {
        gen::each_pointer(s, ps);
        rest->append(reinterpret_cast<const char*>(&s), sizeof s);
    };
    RadBatch b = src;
    if (b.gen_b) add(*b.gen_b);
    if (b.agen_b) add(*b.agen_b);
    if (b.vgen_b) add(*VideoGenPass::of(b.vgen_b));
    if (b.sgen_b) add(*b.sgen_b);
    if (b.filt_b) add(*b.filt_b);
    for (int g = 0; b.kv && g < b.n_kv_groups; ++g) add(b.kv[g]);
    b.gen_b = nullptr; b.agen_b = nullptr; b.vgen_b = nullptr; b.sgen_b = nullptr; b.filt_b = nullptr;
    b.kv = nullptr;
    add(b);
    return ps;
}

inline void check(gen::IPassDriver& drv, const RadBatch& b, gen::Replica& rep) {
    gen::IPassDriver::Staged s;
    REQUIRE(drv.staged(&s));
    REQUIRE(s.host != nullptr && s.dev != nullptr && s.bytes > 0);
    std::vector<uint8_t> rec;
    std::string why;
    const int st = gen::pass_record(b, s, drv.lora_slot(), &rec, &why);
    if (st < 0) fprintf(stderr, "    pass kind %d: %s\n", (int)b.gen, why.c_str());
    REQUIRE_EQ(st, (int)RAD_OK);
    if (rep.bytes() != s.bytes) {
        REQUIRE_EQ(rep.init(s.bytes, 0, nullptr), (int)RAD_OK);
        std::memset(rep.host(), 0x5a, (size_t)s.bytes);
    }
    for (const gen::StagedRange& u : s.used) std::memcpy(rep.host() + u.off, s.host + u.off, (size_t)u.bytes);
    const RadBatch* f = rep.apply(rec.data(), (int64_t)rec.size(), &why);
    if (!f) fprintf(stderr, "    pass kind %d: %s\n", (int)b.gen, why.c_str());
    REQUIRE(f != nullptr);
    CHECK_EQ(rep.lora_slot(), drv.lora_slot());

    std::string lead_rest, rest;
    const Pointers lead = take_apart(b, &lead_rest), mine = take_apart(*f, &rest);
    CHECK(lead_rest == rest);
    REQUIRE_EQ(lead.all.size(), mine.all.size());
    for (size_t i = 0; i < lead.all.size(); ++i) {
        const char* const a = lead.all[i].second;
        const char* const c = mine.all[i].second;
        bool same = !a == !c;
        /* The bytes from here to the end of the part it is in, as the leader's plugin reads them. */
        auto bytes_at = [&](const char* base, int64_t n) {
            if (a && c && a >= base && a < base + n) same = same && !std::memcmp(a, c, (size_t)(base + n - a));
        };
        for (const gen::StagedRange& u : s.used) {
            bytes_at(s.host + u.off, u.bytes);
            bytes_at(s.dev + u.off, u.bytes);
        }
        for (const gen::StagedArray& v : s.arrays) bytes_at(static_cast<const char*>(v.p), v.bytes);
        /* Never the leader's own memory. */
        same = same && (!a || a != c);
        if (!same) fprintf(stderr, "    pass kind %d: '%s' is not the leader's\n", (int)b.gen, lead.all[i].first.c_str());
        CHECK(same);
    }
    /* Damaged records are refused, not applied. */
    CHECK(rep.apply(rec.data(), (int64_t)rec.size() - 8, &why) == nullptr);
    CHECK(rep.done() >= 0);
}

template <class D> const RadBatch* crossed(D& drv, int step) {
    /* One replica a driver, kept from pass to pass as a follower keeps it. */
    static std::map<const void*, std::unique_ptr<gen::Replica>> reps;
    const RadBatch* b = drv.next(step);
    if (!b) return b;
    /* The first pass of a driver at a freed one's address starts over. */
    std::unique_ptr<gen::Replica>& rep = reps[&drv];
    if (!rep || step == 0) rep = std::make_unique<gen::Replica>();
    check(drv, *b, *rep);
    return b;
}

}  /* namespace gen_replica_check */
