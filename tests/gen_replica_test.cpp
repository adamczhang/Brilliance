/* gen_replica_test.cpp -- Brilliance: a generator's staged pass, carried to a rank in another process
 * (core/gen/replica.h).
 *
 * The lists of pointer fields are held to abi/rad_runtime.h, so a pointer added there cannot cross as
 * the leader's address; a pointer outside what the driver stated, a group that streams and a record
 * that does not fit are refused. The drivers' own tests carry every pass they stage
 * (tests/gen_replica_check.h). Host only. */
#include "rad_test.h"
#include "device/device.h"
#include "gen/replica.h"

#include <cctype>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace rad;

namespace {

struct Names {
    std::set<std::string> all;
    template <class T> void operator()(T*&, const char* name) { all.insert(name); }
};

/* The members of `struct name` that are pointers, by the header's own text. */
std::set<std::string> declared(const std::string& header, const std::string& name) {
    std::string t;
    for (size_t i = 0; i < header.size();) {
        if (!header.compare(i, 2, "/*")) {
            const size_t e = header.find("*/", i + 2);
            i = e == std::string::npos ? header.size() : e + 2;
        } else {
            t += header[i++];
        }
    }
    std::set<std::string> out;
    const size_t at = t.find("typedef struct " + name + " {");
    const size_t end = t.find("\n} " + name + ";", at);
    if (at == std::string::npos || end == std::string::npos) return out;
    for (size_t i = at; i < end; ++i) {
        if (t[i] != '*') continue;
        while (i < end && (t[i] == '*' || t[i] == ' ')) ++i;
        std::string id;
        while (i < end && (std::isalnum((unsigned char)t[i]) || t[i] == '_')) id += t[i++];
        out.insert(id);
    }
    return out;
}

template <class S> void check_list(const std::string& header, const char* name,
                                   const std::set<std::string>& whole = {}) {
    S s{};
    Names n;
    gen::each_pointer(s, n);
    n.all.insert(whole.begin(), whole.end());
    const std::set<std::string> want = declared(header, name);
    CHECK(!want.empty());
    for (const std::string& f : want)
        if (!n.all.count(f)) fprintf(stderr, "    %s::%s is a pointer core/gen/replica.h does not list\n", name, f.c_str());
    CHECK(n.all == want);
}

/* A pass of an image generator over a 1 KiB staging. */
struct Pass {
    std::vector<char> host = std::vector<char>(1024, 1), dev = std::vector<char>(1024, 2);
    std::vector<int32_t> array = { 4, 5, 6 };
    RadBatch b{};
    RadGenBatch g{};
    RadKVGroupBatch kv{};
    gen::IPassDriver::Staged s;
    Pass() {
        b.step = 3;
        b.token_ids = reinterpret_cast<const int32_t*>(dev.data());
        g.seg_h = reinterpret_cast<const int32_t*>(host.data() + 256);
        g.px_h = array.data() + 1;
        g.sigma = reinterpret_cast<const float*>(dev.data() + 1024);   /* an empty part at the end */
        b.gen_b = &g;
        b.kv = &kv;
        b.n_kv_groups = 1;
        s.host = host.data();
        s.dev = dev.data();
        s.bytes = 1024;
        s.used = { { 0, 64 }, { 256, 16 } };
        s.arrays = { { array.data(), 12 } };
    }
};

}  /* namespace */

TEST(every_pointer_of_a_batch_is_listed) {
    const std::string h = read_file(std::string(RAD_PPC_SOURCE_ROOT) + "/abi/rad_runtime.h");
    REQUIRE(!h.empty());
    check_list<RadBatch>(h, "RadBatch", { "kv", "gen_b", "agen_b", "vgen_b", "sgen_b", "filt_b" });
    check_list<RadKVGroupBatch>(h, "RadKVGroupBatch", { "stream" });
    check_list<RadGenBatch>(h, "RadGenBatch");
    check_list<RadAudioGenBatch>(h, "RadAudioGenBatch");
    check_list<RadVideoGenBatch>(h, "RadVideoGenBatch");
    check_list<RadVideoGenCont>(h, "RadVideoGenCont");
    check_list<RadShapeGenBatch>(h, "RadShapeGenBatch");
    check_list<RadFilterBatch>(h, "RadFilterBatch");
}

TEST(a_pass_names_this_ranks_own_places) {
    Pass p;
    std::vector<uint8_t> rec;
    std::string why;
    REQUIRE_EQ(gen::pass_record(p.b, p.s, 2, &rec, &why), (int)RAD_OK);
    RadStream stream = nullptr;
    REQUIRE_OK(rad_stream_create(&stream, 0));
    gen::Replica r;
    REQUIRE_EQ(r.init(1024, 0, stream), (int)RAD_OK);
    std::memset(r.host(), 7, 1024);
    const RadBatch* f = r.apply(rec.data(), (int64_t)rec.size(), &why);
    if (!f) fprintf(stderr, "    %s\n", why.c_str());
    REQUIRE(f != nullptr);
    REQUIRE_OK(r.done());
    CHECK_EQ((int)reinterpret_cast<const char*>(f->token_ids)[63], 7);
    CHECK_EQ(f->step, 3);
    CHECK_EQ(r.lora_slot(), 2);
    REQUIRE(f->gen_b != nullptr && f->gen_b != &p.g);
    CHECK(reinterpret_cast<const char*>(f->gen_b->seg_h) == r.host() + 256);
    REQUIRE(f->gen_b->px_h != nullptr && f->gen_b->px_h != p.g.px_h);
    CHECK_EQ(f->gen_b->px_h[1], 6);
    CHECK_EQ((int64_t)(reinterpret_cast<const char*>(f->gen_b->sigma) -
                       reinterpret_cast<const char*>(f->token_ids)), (int64_t)1024);
    CHECK(f->gen_b->rope == nullptr);
    CHECK(f->kv != nullptr && f->kv != &p.kv);
    r.fini();
    (void)rad_stream_destroy(stream);
}

/* A long video's later window: a plugin asks for the state beside its batch (rad_video_gen_cont),
 * so a rank's own copy must hold it, with the blend weights at the rank's own place. */
TEST(a_video_pass_brings_its_continuation_state) {
    Pass p;
    VideoGenPass v;
    v.v.step = 5;
    v.v.seed = reinterpret_cast<const uint32_t*>(p.dev.data() + 16);
    v.v.step_seed = reinterpret_cast<const uint32_t*>(p.dev.data() + 32);
    v.v.er_sde = reinterpret_cast<const int32_t*>(p.dev.data() + 48);
    v.cont.cont_has_cond = 1;
    v.cont.cont_copy_v = 77;
    v.cont.cont_blend_a_total = 9;
    v.cont.cont_weights = reinterpret_cast<const float*>(p.dev.data() + 256);
    p.b.gen_b = nullptr;
    p.b.vgen_b = &v.v;
    std::vector<uint8_t> rec;
    std::string why;
    REQUIRE_EQ(gen::pass_record(p.b, p.s, -1, &rec, &why), (int)RAD_OK);
    RadStream stream = nullptr;
    REQUIRE_OK(rad_stream_create(&stream, 0));
    gen::Replica r;
    REQUIRE_EQ(r.init(1024, 0, stream), (int)RAD_OK);
    const RadBatch* f = r.apply(rec.data(), (int64_t)rec.size(), &why);
    if (!f) fprintf(stderr, "    %s\n", why.c_str());
    REQUIRE(f != nullptr && f->vgen_b != nullptr && f->vgen_b != &v.v);
    CHECK_EQ(f->vgen_b->step, 5);
    const char* dev = reinterpret_cast<const char*>(f->token_ids);
    CHECK(reinterpret_cast<const char*>(f->vgen_b->seed) == dev + 16);
    CHECK(reinterpret_cast<const char*>(f->vgen_b->step_seed) == dev + 32);
    CHECK(reinterpret_cast<const char*>(f->vgen_b->er_sde) == dev + 48);
    const RadVideoGenCont& c = VideoGenPass::of(f->vgen_b)->cont;
    CHECK_EQ(c.cont_has_cond, 1);
    CHECK_EQ(c.cont_copy_v, 77);
    CHECK_EQ(c.cont_blend_a_total, 9);
    CHECK(reinterpret_cast<const char*>(c.cont_weights) == dev + 256);
    CHECK(c.cont_weights != v.cont.cont_weights);
    REQUIRE_OK(r.done());
    r.fini();
    (void)rad_stream_destroy(stream);
    /* Weights outside what the driver staged do not cross. */
    const float stray = 0;
    v.cont.cont_weights = &stray;
    CHECK_EQ(gen::pass_record(p.b, p.s, -1, &rec, &why), (int)RAD_E_UNSUPPORTED);
    CHECK(why.find("'cont_weights'") != std::string::npos);
}

TEST(what_cannot_cross_is_refused_by_name) {
    std::vector<uint8_t> rec;
    std::string why;
    {
        Pass p;
        const int32_t stray = 0;
        p.g.lane_h = &stray;
        CHECK_EQ(gen::pass_record(p.b, p.s, -1, &rec, &why), (int)RAD_E_UNSUPPORTED);
        CHECK(why.find("'lane_h'") != std::string::npos);
    }
    {
        Pass p;
        RadKVStream stream{};
        p.kv.stream = &stream;
        CHECK_EQ(gen::pass_record(p.b, p.s, -1, &rec, &why), (int)RAD_E_UNSUPPORTED);
    }
    {
        Pass p;
        p.b.gen_b = nullptr;
        CHECK_EQ(gen::pass_record(p.b, p.s, -1, &rec, &why), (int)RAD_E_STATE);
    }
    Pass p;
    REQUIRE_EQ(gen::pass_record(p.b, p.s, -1, &rec, &why), (int)RAD_OK);
    gen::Replica small;
    REQUIRE_EQ(small.init(512, 0, nullptr), (int)RAD_OK);
    CHECK(small.apply(rec.data(), (int64_t)rec.size(), &why) == nullptr);
    gen::Replica r;
    REQUIRE_EQ(r.init(1024, 0, nullptr), (int)RAD_OK);
    CHECK(r.apply(rec.data(), 8, &why) == nullptr);
    CHECK(r.apply(rec.data(), (int64_t)rec.size() - 8, &why) == nullptr);
    /* A region past the slab: the first range follows the header. */
    std::vector<uint8_t> bad = rec;
    const int64_t past = 1020;
    std::memcpy(bad.data() + sizeof(ppc::SecGenPass), &past, sizeof past);
    CHECK(r.apply(bad.data(), (int64_t)bad.size(), &why) == nullptr);
}

RAD_TEST_MAIN()
