/* xstats_test.cpp -- --expert-stats: the expert map across ranks, the per-rank tally and its merge,
 * and the file (place/xstats.h). Pure host code: the engine's drain hands the tally the same rows
 * these cases hand it. */
#include "rad_test.h"

#include "place/expert_history.h"
#include "place/xstats.h"

#include "util/json.h"

#include <dirent.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

namespace {

using Ids = std::vector<std::vector<std::vector<int32_t>>>;   /* [rank][layer][local] */

std::vector<int32_t> iota_from(int32_t base, int32_t n) {
    std::vector<int32_t> v((size_t)n);
    for (int32_t i = 0; i < n; ++i) v[(size_t)i] = base + i;
    return v;
}

/* Credits one model-wide histogram `global` of `layer` at `step` on every rank, each rank's row
 * being its slice in the order its map names the experts, as moe_scatter would write it. */
void credit_all(ExpertStats& xs, const Ids& ids, int layer, int step,
                const std::vector<int32_t>& global, int reports, int top_k) {
    for (size_t r = 0; r < ids.size(); ++r) {
        XsTally* t = xs.tally((int)r);
        if (!t) continue;
        std::vector<int32_t> row;
        for (int32_t g : ids[r][(size_t)layer]) row.push_back(global[(size_t)g]);
        std::lock_guard<std::mutex> lk(t->mutex());
        t->credit(layer, step, row.data(), (int64_t)row.size(), reports, top_k);
    }
}

void issued_all(ExpertStats& xs, int n_rank, int step, int draft_pass, int64_t n_seq,
                int64_t n_seq_decode, int64_t n_tok, int64_t n_tok_decode) {
    for (int r = 0; r < n_rank; ++r)
        if (XsTally* t = xs.tally(r)) t->issued(step, draft_pass, n_seq, n_seq_decode, n_tok, n_tok_decode);
}

uint64_t sum(const std::vector<uint64_t>& v) {
    uint64_t s = 0;
    for (uint64_t x : v) s += x;
    return s;
}

/* A trunk decode snapshot for expert_history_update. Empty `rows` give zero counts. `model` holds
 * sensitive text to prove it never reaches the cache. */
XsSnapshot eh_sample(int32_t layers, int32_t experts, uint64_t decode_tokens,
                     const std::vector<std::vector<uint64_t>>& rows = {}) {
    XsSnapshot s;
    s.model = "/models/private-secret-name.gguf";
    s.arch = "private-arch";
    s.tp = 2;
    s.n_layer = layers;
    s.n_trunk = layers;
    s.n_expert = experts;
    s.layer_experts.assign((size_t)layers, experts);
    s.top_k.assign((size_t)layers, 2);
    s.tokens[kXsDecode] = decode_tokens;
    s.counts[kXsDecode] = rows.empty()
        ? std::vector<std::vector<uint64_t>>((size_t)layers,
                                             std::vector<uint64_t>((size_t)experts, 0))
        : rows;
    return s;
}

float eh_share(const std::vector<RadFileProfile>& prof, int32_t layer, int32_t expert) {
    for (const RadFileProfile& p : prof)
        if (p.layer == layer && p.expert == expert) return p.share;
    return -1.0f;
}

/* Pins BRILLIANCE_EXPERT_HISTORY_DIR to a test-owned absolute directory and restores it. */
struct EhOverride {
    std::string saved;
    bool had = false;
    explicit EhOverride(const std::string& dir) {
        if (const char* v = std::getenv("BRILLIANCE_EXPERT_HISTORY_DIR")) {
            saved = v;
            had = true;
        }
        setenv("BRILLIANCE_EXPERT_HISTORY_DIR", dir.c_str(), 1);
    }
    ~EhOverride() {
        if (had) setenv("BRILLIANCE_EXPERT_HISTORY_DIR", saved.c_str(), 1);
        else     unsetenv("BRILLIANCE_EXPERT_HISTORY_DIR");
    }
};

/* The 64-byte header: magic[8], version/layers/experts/reserved u32[16], 32 bytes of hashed
 * identity, checksum u64 at 56; counts start at 64. */
constexpr size_t kEhHeader = 64;
constexpr size_t kEhKeyOff = 24;
constexpr size_t kEhChecksumOff = 56;

uint32_t eh_u32(const std::string& buf, size_t off) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)(uint8_t)buf[off + (size_t)i] << (i * 8);
    return v;
}

/* Windows iterator paths use backslashes while our constructed directory paths use slashes. */
std::string eh_norm(std::string s) {
    for (char& c : s) if (c == '\\') c = '/';
    return s;
}

}  /* namespace */

/* A key is a 128-bit hash of identity + dimensions under the override directory. No file or
 * directory is created by keying, and no identity text or prompt can appear in the stored bytes. */
TEST(expert_history_key_is_opaque_and_confined_to_the_override_dir) {
    radtest::TempDir tmp("eh_key");
    const std::string dir = tmp / "not-created";
    EhOverride env(dir);

    const ExpertHistory h = expert_history_key("/models/private-secret-name.gguf", 3, 8);
    REQUIRE_EQ(h.layers, 3);
    REQUIRE_EQ(h.experts, 8);
    CHECK_EQ(h.key.size(), 32u);
    CHECK_EQ(h.path, dir + "/" + h.key + ".eh");
    for (char c : h.key) CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    CHECK(!std::filesystem::exists(dir));   /* keying never creates anything */

    CHECK_EQ(expert_history_key("/models/private-secret-name.gguf", 3, 8).key, h.key);
    CHECK(expert_history_key("/models/another-model.gguf", 3, 8).key != h.key);
    CHECK(expert_history_key("/models/private-secret-name.gguf", 4, 8).key != h.key);
    CHECK(expert_history_key("/models/private-secret-name.gguf", 3, 16).key != h.key);

    /* Invalid inputs and a relative override never name a file (so cannot touch the real cache). */
    CHECK(expert_history_key("", 3, 8).path.empty());
    CHECK(expert_history_key(std::string("a\0b", 3), 3, 8).path.empty());
    CHECK(expert_history_key("id", 0, 8).path.empty());
    CHECK(expert_history_key("id", 3, 0).path.empty());
    CHECK(expert_history_key("id", 3, 1 << 21).path.empty());
    CHECK(expert_history_key("id", 4097, 8).path.empty());
    {
        EhOverride relative("relative/history");
        const ExpertHistory bad = expert_history_key("id", 2, 4);
        CHECK(bad.key.empty() && bad.path.empty());
        CHECK(!expert_history_update(bad, eh_sample(2, 4, 64)));
        std::vector<RadFileProfile> out;
        CHECK(!expert_history_load(bad, &out));
    }

    /* Once a session is recorded, the stored bytes name neither the model nor the directory. */
    REQUIRE(expert_history_update(h, eh_sample(3, 8, 64, {
        { 1, 2, 3, 4, 5, 6, 7, 8 },
        { 8, 7, 6, 5, 4, 3, 2, 1 },
        { 1, 0, 1, 0, 1, 0, 1, 0 },
    })));
    const std::string bytes = ::read_file(h.path);
    REQUIRE(!bytes.empty());
    for (const char* secret : { "private", "secret", "model", ".gguf", "not-created" })
        CHECK(bytes.find(secret) == std::string::npos);
    REQUIRE(bytes.size() >= kEhKeyOff + h.key.size());
    CHECK_EQ(bytes.substr(kEhKeyOff, h.key.size()), h.key);   /* opaque hash key at 24 */
}

/* Missing history is not an error, and neither a sample under 32 decoded tokens nor one with no
 * decode selections is learned. */
TEST(expert_history_starts_empty_and_ignores_tiny_or_silent_samples) {
    radtest::TempDir tmp("eh_empty");
    EhOverride env(tmp / "history");
    const ExpertHistory h = expert_history_key("tiny-test", 2, 4);
    REQUIRE(!h.path.empty());

    std::vector<RadFileProfile> out{ { 0, 0, 0.5f, 0.0f } };
    CHECK(!expert_history_load(h, &out));
    CHECK(out.empty());
    CHECK(!std::filesystem::exists(h.path));

    const std::vector<std::vector<uint64_t>> rows = { { 10, 30, 0, 0 }, { 0, 0, 4, 12 } };
    CHECK(!expert_history_update(h, eh_sample(2, 4, 31, rows)));
    CHECK(!std::filesystem::exists(h.path));
    CHECK(!expert_history_update(h, eh_sample(2, 4, 32)));   /* 32 tokens, zero selections */
    CHECK(!std::filesystem::exists(h.path));

    REQUIRE(expert_history_update(h, eh_sample(2, 4, 32, rows)));
    REQUIRE(expert_history_load(h, &out));
    REQUIRE_EQ(out.size(), 4u);
    CHECK_EQ(out[0].layer, 0); CHECK_EQ(out[0].expert, 0); CHECK_NEAR(out[0].share, 0.25, 1e-6);
    CHECK_EQ(out[1].layer, 0); CHECK_EQ(out[1].expert, 1); CHECK_NEAR(out[1].share, 0.75, 1e-6);
    CHECK_EQ(out[2].layer, 1); CHECK_EQ(out[2].expert, 2); CHECK_NEAR(out[2].share, 0.25, 1e-6);
    CHECK_EQ(out[3].layer, 1); CHECK_EQ(out[3].expert, 3); CHECK_NEAR(out[3].share, 0.75, 1e-6);
}

/* Each clean session halves the stored counts and adds its own trunk decode counts, with a bounded
 * per-layer mass. Prefill and draft counts are ignored. */
TEST(expert_history_updates_decay_prior_decode_counts_and_bound_mass) {
    radtest::TempDir tmp("eh_decay");
    EhOverride env(tmp / "history");
    const ExpertHistory h = expert_history_key("decay-test", 2, 4);
    REQUIRE(!h.path.empty());

    const auto first = eh_sample(2, 4, 100, { { 10, 30, 0, 0 }, { 0, 0, 4, 12 } });
    REQUIRE(expert_history_update(h, first));
    {
        std::vector<RadFileProfile> out;
        REQUIRE(expert_history_load(h, &out));
        CHECK_NEAR(eh_share(out, 0, 0), 0.25, 1e-6);
        CHECK_NEAR(eh_share(out, 0, 1), 0.75, 1e-6);
        CHECK_NEAR(eh_share(out, 1, 2), 0.25, 1e-6);
        CHECK_NEAR(eh_share(out, 1, 3), 0.75, 1e-6);
    }

    /* Only the decode row matters: prefill and draft pass counts must not leak into the shares. */
    auto second = eh_sample(2, 4, 80, { { 0, 0, 40, 0 }, { 8, 0, 0, 0 } });
    second.tokens[kXsPrefill] = 999999;
    second.counts[kXsPrefill] = { { 1, 1, 1, 1 }, { 1, 1, 1, 1 } };
    second.counts[kXsDraft]   = { { 99, 99, 99, 99 }, { 99, 99, 99, 99 } };
    REQUIRE(expert_history_update(h, second));
    {
        std::vector<RadFileProfile> out;
        REQUIRE(expert_history_load(h, &out));
        /* Layer 0: decayed {5,15,0,0} + {0,0,40,0} = {5,15,40,0} -> /60.
         * Layer 1: decayed {0,0,2,6} + {8,0,0,0} = {8,0,2,6} -> /16. */
        CHECK_NEAR(eh_share(out, 0, 0), 5.0 / 60.0, 1e-6);
        CHECK_NEAR(eh_share(out, 0, 1), 15.0 / 60.0, 1e-6);
        CHECK_NEAR(eh_share(out, 0, 2), 40.0 / 60.0, 1e-6);
        CHECK_NEAR(eh_share(out, 0, 3), -1.0f, 1e-6);
        CHECK_NEAR(eh_share(out, 1, 0), 8.0 / 16.0, 1e-6);
        CHECK_NEAR(eh_share(out, 1, 2), 2.0 / 16.0, 1e-6);
        CHECK_NEAR(eh_share(out, 1, 3), 6.0 / 16.0, 1e-6);
    }

    /* Even an enormous session is bounded to a single layer's mass cap (16M decodes). */
    const uint64_t huge = 1ULL << 30;
    REQUIRE(expert_history_update(h, eh_sample(2, 4, huge, {
        { huge, huge, 0, 0 }, { huge, 0, huge, 0 },
    })));
    {
        std::vector<RadFileProfile> out;
        REQUIRE(expert_history_load(h, &out));
        float layer_sum[2] = {};
        for (const RadFileProfile& p : out) {
            CHECK(p.layer >= 0 && p.layer < 2);
            CHECK(p.expert >= 0 && p.expert < 4);
            CHECK(p.share > 0.0f && p.share <= 1.0f);
            layer_sum[p.layer] += p.share;
        }
        CHECK_NEAR(layer_sum[0], 1.0, 1e-4);
        CHECK_NEAR(layer_sum[1], 1.0, 1e-4);
    }
    const std::string bytes = ::read_file(h.path);
    REQUIRE(bytes.size() >= kEhHeader + (size_t)8 * 4);
    for (int32_t l = 0; l < 2; ++l) {
        uint64_t layer_sum = 0;
        for (int32_t e = 0; e < 4; ++e)
            layer_sum += eh_u32(bytes, kEhHeader + (size_t)(l * 4 + e) * 4);
        CHECK(layer_sum <= (1u << 24));
    }
}

/* floor(old/2) drops a lone stored count of 1 to 0, and UINT64_MAX session counts saturate
 * without overflowing the decay or the per-layer mass cap. */
TEST(expert_history_decay_floor_and_saturates_extreme_counts) {
    radtest::TempDir tmp("eh_extremes");
    EhOverride env(tmp / "history");
    {
        const ExpertHistory h = expert_history_key("floor-one", 1, 2);
        REQUIRE(!h.path.empty());
        REQUIRE(expert_history_update(h, eh_sample(1, 2, 32, { { 1, 0 } })));
        std::vector<RadFileProfile> out;
        REQUIRE(expert_history_load(h, &out));
        REQUIRE_EQ(out.size(), 1u);
        CHECK_NEAR(eh_share(out, 0, 0), 1.0, 1e-6);
        REQUIRE(expert_history_update(h, eh_sample(1, 2, 32, { { 0, 2 } })));
        REQUIRE(expert_history_load(h, &out));
        REQUIRE_EQ(out.size(), 1u);
        CHECK_EQ(out[0].expert, 1);
        CHECK_NEAR(out[0].share, 1.0, 1e-6);
        CHECK_NEAR(eh_share(out, 0, 0), -1.0f, 1e-6);
    }
    {
        const ExpertHistory h = expert_history_key("max-counts", 2, 3);
        REQUIRE(!h.path.empty());
        const uint64_t mx = UINT64_MAX;
        REQUIRE(expert_history_update(h, eh_sample(2, 3, mx, {
            { mx, mx, 0 }, { 0, mx, mx },
        })));
        std::vector<RadFileProfile> out;
        REQUIRE(expert_history_load(h, &out));
        float sums[2] = {};
        for (const RadFileProfile& p : out) {
            CHECK(p.layer >= 0 && p.layer < 2);
            CHECK(p.share > 0.0f && p.share <= 1.0f);
            sums[p.layer] += p.share;
        }
        CHECK_NEAR(sums[0], 1.0, 1e-4);
        CHECK_NEAR(sums[1], 1.0, 1e-4);
        REQUIRE(expert_history_update(h, eh_sample(2, 3, mx, {
            { 0, 0, mx }, { mx, 0, 0 },
        })));
        REQUIRE(expert_history_load(h, &out));
        sums[0] = sums[1] = 0.0f;
        for (const RadFileProfile& p : out) sums[p.layer] += p.share;
        CHECK_NEAR(sums[0], 1.0, 1e-4);
        CHECK_NEAR(sums[1], 1.0, 1e-4);
        const std::string bytes = ::read_file(h.path);
        REQUIRE(bytes.size() >= kEhHeader + (size_t)6 * 4);
        for (int32_t l = 0; l < 2; ++l) {
            uint64_t layer_sum = 0;
            for (int32_t e = 0; e < 3; ++e)
                layer_sum += eh_u32(bytes, kEhHeader + (size_t)(l * 3 + e) * 4);
            CHECK(layer_sum <= (1u << 24));
        }
    }
}

/* A different identity or set of dimensions has a different key; corrupt, wrong-sized or
 * mismatched files are refused without a stale profile, and a bad snapshot cannot change the file. */
TEST(expert_history_invalidates_on_identity_dims_shape_and_corruption) {
    radtest::TempDir tmp("eh_corrupt");
    EhOverride env(tmp / "history");
    const ExpertHistory h = expert_history_key("valid-identity", 2, 4);
    const auto good_sample = eh_sample(2, 4, 64, { { 10, 30, 0, 0 }, { 0, 0, 4, 12 } });
    REQUIRE(expert_history_update(h, good_sample));

    std::vector<RadFileProfile> out;
    const std::string good_bytes = ::read_file(h.path);
    REQUIRE(!good_bytes.empty());
    /* A different identity or dimensions has its own absent file; planting valid bytes under that
     * key is rejected on load because the file's key and dimensions do not match. */
    for (const ExpertHistory& other : {
             expert_history_key("other-identity", 2, 4),
             expert_history_key("valid-identity", 3, 4),
             expert_history_key("valid-identity", 2, 6),
         }) {
        REQUIRE(!other.path.empty());
        CHECK(other.path != h.path);
        out = { { 0, 0, 0.5f, 0.0f } };
        CHECK(!expert_history_load(other, &out));
        CHECK(out.empty());
        ::write_file(other.path, good_bytes);
        out = { { 0, 0, 0.5f, 0.0f } };
        CHECK(!expert_history_load(other, &out));
        CHECK(out.empty());
    }

    /* Malformed handles cannot be loaded or updated. */
    for (const ExpertHistory& bad_h : {
             ExpertHistory{},
             ExpertHistory{ h.key, "relative/path.eh", h.layers, h.experts },
             ExpertHistory{ "nothex", h.path, h.layers, h.experts },
         }) {
        out = { { 0, 0, 0.5f, 0.0f } };
        CHECK(!expert_history_load(bad_h, &out));
        CHECK(out.empty());
        CHECK(!expert_history_update(bad_h, good_sample));
    }

    /* Strict shape checks: a snapshot that does not fit h must not touch the stored file. */
    const std::string& good = good_bytes;
    {
        XsSnapshot s = good_sample; s.n_trunk = 1;
        CHECK(!expert_history_update(h, s));
    }
    {
        XsSnapshot s = good_sample; s.n_layer = 1;
        CHECK(!expert_history_update(h, s));
    }
    {
        XsSnapshot s = good_sample; s.n_expert = 5; s.layer_experts.assign(2, 5);
        s.counts[kXsDecode] = { { 10, 30, 0, 0, 0 }, { 0, 0, 4, 12, 0 } };
        CHECK(!expert_history_update(h, s));
    }
    {
        XsSnapshot s = good_sample; s.layer_experts = { 4 };
        CHECK(!expert_history_update(h, s));
    }
    {
        XsSnapshot s = good_sample; s.counts[kXsDecode] = { { 10, 30, 0, 0 } };
        CHECK(!expert_history_update(h, s));
    }
    {
        XsSnapshot s = good_sample; s.layer_experts[0] = 3;
        CHECK(!expert_history_update(h, s));
    }
    CHECK_EQ(::read_file(h.path), good);

    /* Corrupt header, checksum or payload: load clears `*out` and refuses; a later clean update
     * recovers by discarding the unreadable prior. */
    std::vector<std::string> bad;
    bad.push_back("");
    bad.push_back(good.substr(0, good.size() - 1));
    bad.push_back(std::string(300, 'X'));
    for (const size_t off : { (size_t)0, (size_t)8, (size_t)12, (size_t)16, (size_t)20,
                              (size_t)24, kEhChecksumOff, kEhHeader }) {
        REQUIRE(off + 1 <= good.size());
        std::string s = good;
        s[off] ^= 1;
        bad.push_back(std::move(s));
    }
    for (const std::string& bytes : bad) {
        ::write_file(h.path, bytes);
        out = { { 0, 0, 0.5f, 0.0f } };
        CHECK(!expert_history_load(h, &out));
        CHECK(out.empty());
    }
    ::write_file(h.path, bad.back());
    REQUIRE(expert_history_update(h, good_sample));
    REQUIRE(expert_history_load(h, &out));
    CHECK_NEAR(eh_share(out, 0, 1), 0.75, 1e-6);
}

/* Two isolated override directories do not see each other's history, and all writes stay under
 * the override. */
TEST(expert_history_isolates_override_directories) {
    radtest::TempDir tmp("eh_isolate");
    const std::string dir_a = tmp / "a";
    const std::string dir_b = tmp / "b";
    const std::string ident = "shared-model-identity";

    ExpertHistory a, b;
    {
        EhOverride env(dir_a);
        a = expert_history_key(ident, 2, 4);
        REQUIRE(!a.path.empty());
        REQUIRE(expert_history_update(a, eh_sample(2, 4, 64, { { 10, 30, 0, 0 }, { 0, 0, 4, 12 } })));
    }
    {
        EhOverride env(dir_b);
        b = expert_history_key(ident, 2, 4);
        REQUIRE(!b.path.empty());
        std::vector<RadFileProfile> out;
        CHECK(!expert_history_load(b, &out));
        CHECK(out.empty());
        REQUIRE(expert_history_update(b, eh_sample(2, 4, 64, { { 30, 10, 0, 0 }, { 0, 0, 12, 4 } })));
    }
    CHECK_EQ(a.key, b.key);
    CHECK(a.path != b.path);
    CHECK(::has(a.path, dir_a));
    CHECK(::has(b.path, dir_b));

    std::vector<RadFileProfile> pa, pb;
    REQUIRE(expert_history_load(a, &pa));
    REQUIRE(expert_history_load(b, &pb));
    CHECK_NEAR(eh_share(pa, 0, 1), 0.75, 1e-6);
    CHECK_NEAR(eh_share(pb, 0, 1), 0.25, 1e-6);
    CHECK_NEAR(eh_share(pa, 1, 3), 0.75, 1e-6);
    CHECK_NEAR(eh_share(pb, 1, 3), 0.25, 1e-6);
    /* Nothing was written outside the two override directories. */
    size_t files = 0;
    for (const auto& e : std::filesystem::recursive_directory_iterator(tmp.path)) {
        if (!e.is_regular_file()) continue;
        ++files;
        const std::string p = eh_norm(e.path().string());
        CHECK(::has(p, eh_norm(dir_a)) || ::has(p, eh_norm(dir_b)));
    }
    CHECK(files >= 2);
}

/* Memory-only mode (empty path) writes no statistics file at boot, on write() or at close. A
 * follower's rank part is merged by the leader only when marked final. */
TEST(memory_only_history_part_roundtrip_is_final_only_and_writes_no_default_file) {
    radtest::TempDir tmp("eh_parts");
    const Ids ids = { { { 0, 1 } }, { { 2, 3 } } };
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 4 }, 1, &m));
    const std::string part = tmp / "rank1.part";

    /* Follower counts only rank 1; empty path means memory-only. */
    ExpertStats follower;
    CHECK_OK(follower.init("", m, XsSnapshot{}, 30.0, 1));
    CHECK(follower.path().empty());
    issued_all(follower, 2, 3, 0, 2, 2, 2, 2);
    credit_all(follower, ids, 0, 3, { 0, 0, 5, 7 }, 1, 2);
    CHECK_EQ(follower.write(true), RAD_OK);
    CHECK_EQ(follower.write(false), RAD_OK);
    CHECK(!std::filesystem::exists(part));

    ExpertStats leader;
    CHECK_OK(leader.init("", m, XsSnapshot{}));
    /* Issued tokens come from the first counting rank (rank 0), not the rank-1 follower. */
    issued_all(leader, 2, 3, 0, 2, 2, 2, 2);
    CHECK_EQ(follower.save_history_part(1, "", true), (int)RAD_E_INVAL);
    CHECK_EQ(follower.save_history_part(-1, part, true), (int)RAD_E_INVAL);
    CHECK(!leader.load_history_part(1, ""));
    CHECK(!leader.load_history_part(2, part));
    CHECK(!leader.load_history_part(1, part));   /* no part yet */

    /* A non-final part is refused by the leader and does not appear in its snapshot. */
    CHECK_EQ(follower.save_history_part(1, part, false), RAD_OK);
    REQUIRE(std::filesystem::exists(part));
    CHECK(!leader.load_history_part(1, part));
    CHECK(leader.snapshot().counts[kXsDecode][0] == std::vector<uint64_t>({ 0, 0, 0, 0 }));

    /* A final part merges rank 1's counts and issued decode tokens into the leader's snapshot. */
    CHECK_EQ(follower.save_history_part(1, part, true), RAD_OK);
    CHECK(leader.load_history_part(1, part));
    const XsSnapshot s = leader.snapshot();
    CHECK(s.counts[kXsDecode][0] == std::vector<uint64_t>({ 0, 0, 5, 7 }));
    CHECK_EQ(s.tokens[kXsDecode], (uint64_t)2);   /* rank 1's part did not double the issued count */
    CHECK_EQ(s.steps[kXsDecode], (uint64_t)1);
    CHECK_EQ(leader.write(true), RAD_OK);
    /* No default stats file was written alongside the one named part. */
    size_t files = 0;
    for (const auto& e : std::filesystem::directory_iterator(tmp.path)) {
        if (e.is_regular_file()) {
            ++files;
            CHECK(eh_norm(e.path().string()) == eh_norm(part));
        }
    }
    CHECK_EQ(files, 1u);
}

/* Every rank holds every expert (a width slice of each): the container gives each rank the same
 * ids, so rank 0 counts them all and the other ranks count nothing. */
TEST(experts_every_rank_holds_are_counted_on_rank_zero_only) {
    Ids ids(3, { iota_from(0, 4), iota_from(0, 4) });
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 4, 4 }, 2, &m));
    REQUIRE_EQ(m.n_layer, 2);
    CHECK_EQ(m.n_expert[0], 4);
    CHECK_EQ(m.how[0], std::string("container"));
    CHECK(m.gid[0][1] == iota_from(0, 4));
    for (int r = 1; r < 3; ++r)
        for (int32_t g : m.gid[(size_t)r][0]) CHECK_EQ(g, XsMap::kElsewhere);
}

/* Expert parallelism as deepseek41 declares it at TP4: the trunk's 24 experts six a rank, the
 * DSpark head's 12 split 4/4/2/2 (the even floor, two more to the first ranks). Each rank's row is
 * its own slice from zero; the container's ids put each index at its model-wide expert. */
TEST(an_expert_parallel_split_maps_each_ranks_slice_to_the_models_ids) {
    const int32_t head_n[4] = { 4, 4, 2, 2 }, head_base[4] = { 0, 4, 8, 10 };
    Ids ids(4);
    for (int r = 0; r < 4; ++r)
        ids[(size_t)r] = { iota_from(6 * r, 6), iota_from(head_base[r], head_n[r]) };
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 24, 0 }, 1, &m));
    CHECK_EQ(m.n_trunk, 1);
    CHECK_EQ(m.n_expert[0], 24);
    CHECK_EQ(m.n_expert[1], 12);
    for (int r = 0; r < 4; ++r) {
        CHECK(m.gid[(size_t)r][0] == iota_from(6 * r, 6));
        CHECK(m.gid[(size_t)r][1] == iota_from(head_base[r], head_n[r]));
    }

    /* Any assignment the container states is taken as stated, interleaved included. */
    Ids odd = { { { 1, 3, 5 } }, { { 0, 2, 4 } } };
    CHECK_OK(xs_map_build(odd, { 6 }, 1, &m));
    CHECK(m.gid[0][0] == std::vector<int32_t>({ 1, 3, 5 }));
    CHECK(m.gid[1][0] == std::vector<int32_t>({ 0, 2, 4 }));
    CHECK_EQ(m.n_expert[0], 6);
}

/* Without the container's ids (a checkpoint served directly, or ids that cannot be right), the
 * map falls back: the indices themselves at one rank or where every rank holds the model's count,
 * the ranks' rows in rank order otherwise. */
TEST(without_ids_the_map_falls_back_to_the_indices_or_rank_order) {
    XsMap m;
    CHECK_OK(xs_map_build({ { std::vector<int32_t>(5, -1) } }, { 5 }, 1, &m));
    CHECK_EQ(m.how[0], std::string("index"));
    CHECK(m.gid[0][0] == iota_from(0, 5));

    CHECK_OK(xs_map_build({ { std::vector<int32_t>(4, -1) }, { std::vector<int32_t>(4, -1) } }, { 4 }, 1, &m));
    CHECK_EQ(m.how[0], std::string("replicated"));
    CHECK(m.gid[0][0] == iota_from(0, 4));
    CHECK(m.gid[1][0] == std::vector<int32_t>(4, XsMap::kElsewhere));

    CHECK_OK(xs_map_build({ { std::vector<int32_t>(3, -1) }, { std::vector<int32_t>(3, -1) } }, { 6 }, 1, &m));
    CHECK_EQ(m.how[0], std::string("rank order"));
    CHECK(m.gid[1][0] == iota_from(3, 3));
    CHECK_EQ(m.n_expert[0], 6);

    /* One id given twice within a rank is not an assignment: the layer falls back. */
    CHECK_OK(xs_map_build({ { { 0, 1 } }, { { 2, 2 } } }, { 4 }, 1, &m));
    CHECK_EQ(m.how[0], std::string("rank order"));
    CHECK(m.gid[1][0] == iota_from(2, 2));
}

/* The tally files each histogram under its step's kind, counts the head's under draft, and merges
 * the ranks' slices into model-wide rows whose sums are the tokens times top_k. */
TEST(the_tally_files_by_kind_and_merges_the_ranks_slices) {
    /* Two ranks: layer 0 a trunk layer of 4 experts (2 a rank), layer 1 a head of 2 (1 a rank). */
    const Ids ids = { { { 0, 1 }, { 0 } }, { { 2, 3 }, { 1 } } };
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 4, 0 }, 1, &m));
    ExpertStats xs;
    const std::string path = radtest::tmp_path("merge.json");
    XsSnapshot info;
    info.model = "tiny";
    CHECK_OK(xs.init(path, m, info));
    REQUIRE(xs.tally(0) && xs.tally(1));

    /* Step 0: a prefill of 3 tokens, top-2. */
    issued_all(xs, 2, 0, 0, 1, 0, 3, 0);
    credit_all(xs, ids, 0, 0, { 3, 1, 2, 0 }, 1, 2);
    /* Step 1: decode of 2 sequences, then two draft passes; the bank holds the last's 2 rows. */
    issued_all(xs, 2, 1, 0, 2, 2, 2, 2);
    issued_all(xs, 2, 1, -1, 2, 2, 2, 0);
    issued_all(xs, 2, 1, 2, 2, 2, 2, 0);
    credit_all(xs, ids, 0, 1, { 0, 2, 1, 1 }, 1, 2);
    credit_all(xs, ids, 1, 1, { 3, 1 }, 2, 2);
    /* Step 2: mixed, 1 decode row and a 4-token chunk. */
    issued_all(xs, 2, 2, 0, 2, 1, 5, 1);
    credit_all(xs, ids, 0, 2, { 4, 2, 3, 1 }, 1, 2);
    /* A histogram of a step nothing filed (it cannot be classified): mixed, and counted apart. */
    credit_all(xs, ids, 0, 7, { 1, 1, 0, 0 }, 1, 2);

    const XsSnapshot s = xs.snapshot();
    CHECK(s.counts[kXsPrefill][0] == std::vector<uint64_t>({ 3, 1, 2, 0 }));
    CHECK(s.counts[kXsDecode][0] == std::vector<uint64_t>({ 0, 2, 1, 1 }));
    CHECK(s.counts[kXsMixed][0] == std::vector<uint64_t>({ 5, 3, 3, 1 }));
    CHECK(s.counts[kXsDraft][1] == std::vector<uint64_t>({ 3, 1 }));
    CHECK(s.counts[kXsDraft][0] == std::vector<uint64_t>({ 0, 0, 0, 0 }));
    CHECK(s.counts[kXsPrefill][1] == std::vector<uint64_t>({ 0, 0 }));

    /* Selections are the tokens of the passes the banks hold times top_k. */
    for (int k : { kXsPrefill, kXsDecode })
        CHECK_EQ(s.selections[k][0], s.obs_tokens[k][0] * 2);
    CHECK_EQ(s.obs_tokens[kXsPrefill][0], (uint64_t)3);
    CHECK_EQ(s.obs_tokens[kXsDecode][0], (uint64_t)2);
    CHECK_EQ(s.obs_tokens[kXsMixed][0], (uint64_t)5);    /* the unclassified one adds no tokens */
    CHECK_EQ(s.selections[kXsMixed][0], (uint64_t)12);
    CHECK_EQ(s.obs_tokens[kXsDraft][1], (uint64_t)2);
    CHECK_EQ(s.selections[kXsDraft][1], (uint64_t)4);
    CHECK_EQ(s.passes[kXsDraft][1], (uint64_t)2);
    CHECK_EQ(s.histograms[kXsMixed][0], (uint64_t)2);

    /* Issued, once (not once a rank). */
    CHECK_EQ(s.steps[kXsPrefill], (uint64_t)1);
    CHECK_EQ(s.tokens[kXsPrefill], (uint64_t)3);
    CHECK_EQ(s.steps[kXsDecode], (uint64_t)1);
    CHECK_EQ(s.tokens[kXsDecode], (uint64_t)2);
    CHECK_EQ(s.tokens[kXsMixed], (uint64_t)5);
    CHECK_EQ(s.mixed_decode_tokens, (uint64_t)1);
    CHECK_EQ(s.draft_passes, (uint64_t)2);
    CHECK_EQ(s.draft_rows, (uint64_t)4);
    CHECK_EQ(s.top_k[0], 2);
    CHECK_EQ(s.rank_unclassified[0], (uint64_t)1);
    CHECK_EQ(s.rank_unclassified[1], (uint64_t)1);
    CHECK_EQ(sum(s.rank_unmapped), (uint64_t)0);
    CHECK_EQ(s.rank_credited[0], (uint64_t)5);
}

/* A replicated layer is drained on rank 0 only: the other ranks get no tally at all. And counts
 * past a rank's declared experts, or where the map has no id, are unmapped, not dropped silently. */
TEST(ranks_that_count_nothing_have_no_tally_and_strays_are_unmapped) {
    XsMap m;
    CHECK_OK(xs_map_build({ { iota_from(0, 3) }, { iota_from(0, 3) } }, { 3 }, 1, &m));
    ExpertStats xs;
    CHECK_OK(xs.init(radtest::tmp_path("repl.json"), m, XsSnapshot{}));
    CHECK(xs.tally(0) != nullptr);
    CHECK(xs.tally(1) == nullptr);

    XsTally* t = xs.tally(0);
    t->issued(4, 0, 1, 1, 1, 1);
    const int32_t row[5] = { 1, 0, 1, 7, -3 };   /* two past the declared three */
    {
        std::lock_guard<std::mutex> lk(t->mutex());
        t->credit(0, 4, row, 5, 1, 2);
    }
    const XsSnapshot s = xs.snapshot();
    CHECK(s.counts[kXsDecode][0] == std::vector<uint64_t>({ 1, 0, 1 }));
    CHECK_EQ(s.rank_unmapped[0], (uint64_t)7);
    CHECK_EQ(s.selections[kXsDecode][0], (uint64_t)2);
}

/* The file: JSON with the shape the report reads, there from boot, replaced whole through a
 * rename (no temporary left behind), and rewritten by the writer thread. */
TEST(the_file_is_json_written_at_boot_and_replaced_through_a_rename) {
    const Ids ids = { { { 0, 1 } }, { { 2, 3 } } };
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 4 }, 1, &m));
    const std::string path = radtest::tmp_path("stats.json");
    XsSnapshot info;
    info.model = "a \"quoted\" name";
    info.arch = "deepseek41";
    ExpertStats xs;
    CHECK_OK(xs.init(path, m, info, 0.05));

    Json j = Json::parse(read_file(path), nullptr, false);
    REQUIRE(!j.is_discarded());
    CHECK_EQ(j["format"].get<std::string>(), std::string("radiance-expert-stats/1"));
    CHECK_EQ(j["model"].get<std::string>(), info.model);
    CHECK_EQ(j["final"].get<bool>(), false);
    CHECK_EQ(j["n_layers"].get<int>(), 1);
    CHECK_EQ(j["n_experts"].get<int>(), 4);
    CHECK_EQ(j["tp"].get<int>(), 2);
    REQUIRE(j["counts"]["decode"].size() == 1);
    CHECK_EQ(j["counts"]["decode"][0].size(), (size_t)4);

    issued_all(xs, 2, 0, 0, 1, 1, 1, 1);
    credit_all(xs, ids, 0, 0, { 0, 1, 1, 0 }, 1, 2);
    xs.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    xs.stop();
    j = Json::parse(read_file(path), nullptr, false);
    REQUIRE(!j.is_discarded());
    CHECK(j["counts"]["decode"][0] == Json({ 0, 1, 1, 0 }));
    CHECK_EQ(j["selections"]["decode"][0].get<uint64_t>(), (uint64_t)2);
    CHECK_EQ(j["observed_tokens"]["decode"][0].get<uint64_t>(), (uint64_t)1);
    CHECK_EQ(j["tokens"]["decode"].get<uint64_t>(), (uint64_t)1);
    CHECK(j["uptime_s"].get<double>() > 0.0);

    CHECK_OK(xs.write(true));
    j = Json::parse(read_file(path), nullptr, false);
    REQUIRE(!j.is_discarded());
    CHECK_EQ(j["final"].get<bool>(), true);

    /* Only the file itself in the directory: every temporary was renamed or removed. */
    int others = 0;
    if (DIR* d = opendir(radtest::tmpdir().c_str())) {
        while (dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.find("stats.json.tmp") != std::string::npos) ++others;
        }
        closedir(d);
    }
    CHECK_EQ(others, 0);

    /* A path that cannot be written fails init. */
    ExpertStats bad;
    CHECK(bad.init(radtest::tmp_path("no/such/dir/x.json"), m, XsSnapshot{}) < 0);
}

/* One process a card: each rank counts in its own ExpertStats, a follower leaves its tally in a part
 * and the leader writes the file. It is the file one process writes, and a part that is missing,
 * damaged or another map's changes nothing. */
TEST(a_jobs_parts_make_one_processs_file) {
    /* Layer 0 is split over three ranks, layer 1 is held by all (counted on rank 0), layer 2 is a
     * draft head only ranks 1 and 2 hold. */
    const Ids ids = { { { 0, 1 }, { 0, 1, 2 }, {} },
                      { { 2, 3 }, { 0, 1, 2 }, { 0, 1 } },
                      { { 4, 5 }, { 0, 1, 2 }, { 2 } } };
    XsMap m;
    CHECK_OK(xs_map_build(ids, { 6, 3, 0 }, 2, &m));
    XsSnapshot info;
    info.model = "job";
    ExpertStats one, job[3];
    const std::string p1 = radtest::tmp_path("one.json"), pj = radtest::tmp_path("job.json");
    CHECK_OK(one.init(p1, m, info));
    for (int r = 2; r >= 0; --r) CHECK_OK(job[r].init(pj, m, info, 30.0, r));
    for (int r = 0; r < 3; ++r)
        for (int q = 0; q < 3; ++q) CHECK_EQ(job[r].tally(q) != nullptr, q == r && one.tally(q) != nullptr);

    auto count = [&](ExpertStats& xs, int step) {
        issued_all(xs, 3, step, 0, 2, step % 3, 7, step % 3);
        issued_all(xs, 3, step, 1, 2, 2, 5, 5);
        credit_all(xs, ids, 0, step, { 1, 0, step, 2, 0, 3 }, 1, 2);
        credit_all(xs, ids, 1, step, { 4, step, 1 }, 1, 4);
        credit_all(xs, ids, 2, step, { 1, 2, 3 }, 2, 1);
        for (int r = 0; r < 3; ++r)
            if (XsTally* t = xs.tally(r)) {
                std::lock_guard<std::mutex> lk(t->mutex());
                t->note_dropped((uint64_t)(step * 10 + r));
            }
    };
    auto same = [&](bool final_) {
        CHECK_OK(one.write(final_));
        for (int r = 2; r >= 0; --r) CHECK_OK(job[r].write(final_));
        Json a = Json::parse(read_file(p1), nullptr, false), b = Json::parse(read_file(pj), nullptr, false);
        REQUIRE(a.is_object() && b.is_object());
        for (Json* j : { &a, &b }) { (*j)["uptime_s"] = 0; (*j)["written_unix"] = 0; }
        CHECK_EQ(a.dump(), b.dump());
    };
    for (int step = 0; step < 5; ++step) {
        count(one, step);
        for (ExpertStats& x : job) count(x, step);
    }
    same(false);

    /* A damaged part keeps the figures read last; the next good one is read again. */
    const std::string before = read_file(pj), part = xs_part_path(pj, 2);
    std::string bytes = read_file(part);
    REQUIRE(bytes.size() > 64);
    bytes[bytes.size() - 1] ^= 1;
    CHECK_OK(xs_write_atomic(part, bytes));
    CHECK_OK(job[0].write(false));
    CHECK(Json::parse(read_file(pj))["counts"].dump() == Json::parse(before)["counts"].dump());
    CHECK_OK(xs_write_atomic(part, bytes.substr(0, 40)));
    CHECK_OK(job[0].write(false));
    CHECK(Json::parse(read_file(pj))["counts"].dump() == Json::parse(before)["counts"].dump());

    /* The end: the leader waits for the parts marked last, and names a rank that left without one. */
    count(one, 5);
    for (ExpertStats& x : job) count(x, 5);
    CHECK_OK(job[1].write(true));
    CHECK(job[0].collect([](int r) { return r == 2; }, 60000) == std::vector<int>({ 2 }));
    CHECK(job[0].collect([](int) { return false; }, 50) == std::vector<int>({ 2 }));
    std::thread late([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK_OK(job[2].write(true));
    });
    CHECK(job[0].collect([](int) { return false; }, 60000).empty());
    late.join();
    same(true);
    for (int r = 1; r < 3; ++r) CHECK(read_file(xs_part_path(pj, r)).empty());
}

/* The profile file is local data with a contract, and its tmp name is predictable. These pin
 * the loader's refusals -- a negative count (which read unsigned would wrap into a share near
 * 100%), an n_trunk_layers that truncates through int32 into exactly the "another model" match -- and
 * that the tmp name is created exclusively: a symlink planted there must survive untouched. */
TEST(the_profile_file_and_its_tmp_name_keep_their_contracts) {
    auto profile = [](const std::string& body) {
        const std::string p = radtest::tmp_path("xs_profile.json");
        if (FILE* f = std::fopen(p.c_str(), "wb")) {
            std::fwrite(body.data(), 1, body.size(), f);
            std::fclose(f);
        }
        return p;
    };

    const std::string ok = "{\"format\":\"radiance-expert-stats/1\",\"n_trunk_layers\":2,"
                           "\"counts\":{\"decode\":[[1,2],[0,0],[3,0]]}}";
    {
        std::vector<RadFileProfile> out;
        int32_t nt = -1;
        CHECK_EQ(xs_profile_load(profile(ok), &out, &nt), RAD_OK);
        CHECK_EQ(nt, 2);
        CHECK_EQ(out.size(), 3u);   /* the zero-sum row contributes nothing */
    }
    {   /* A draft head's layer (past n_trunk_layers) has no decode selections: it ranks by its
         * draft-pass counts. A trunk layer without decode selections does not borrow them. */
        std::vector<RadFileProfile> out;
        CHECK_EQ(xs_profile_load(profile("{\"format\":\"radiance-expert-stats/1\","
                                         "\"n_trunk_layers\":2,\"counts\":{"
                                         "\"decode\":[[1,3],[0,0],[0,0]],"
                                         "\"draft\":[[0,0],[5,5],[1,3]]}}"),
                                 &out, nullptr),
                 RAD_OK);
        REQUIRE_EQ(out.size(), 4u);
        CHECK_EQ(out[2].layer, 2);
        CHECK_EQ(out[2].expert, 0);
        CHECK(std::fabs(out[2].share - 0.25f) < 1e-6f);
        CHECK(std::fabs(out[3].share - 0.75f) < 1e-6f);
        for (const auto& p : out) CHECK(p.layer != 1);
        /* A negative draft count is refused like a decode one. */
        CHECK(xs_profile_load(profile("{\"format\":\"radiance-expert-stats/1\","
                                      "\"n_trunk_layers\":1,\"counts\":{"
                                      "\"decode\":[[1],[0]],\"draft\":[[0],[-2]]}}"),
                              &out, nullptr) < 0);
    }
    {   /* 2^32 + 2: read through int32 this lands on 2, and 2 layers is what the refusal
         * against would compare. */
        std::vector<RadFileProfile> out;
        int32_t nt = -1;
        CHECK(xs_profile_load(profile("{\"format\":\"radiance-expert-stats/1\","
                                      "\"n_trunk_layers\":4294967298,"
                                      "\"counts\":{\"decode\":[[1,2]]}}"),
                              &out, &nt) < 0);
    }
    {   std::vector<RadFileProfile> out;
        CHECK(xs_profile_load(profile("{\"format\":\"radiance-expert-stats/1\","
                                      "\"counts\":{\"decode\":[[-1,2]]}}"),
                              &out, nullptr) < 0);
    }

    /* Atomic writes use an exclusive unique temp name rather than following a predictable
     * <dest>.tmp.<pid> symlink. Planted as a symlink, the victim must stay untouched and the
     * unique temp file must be renamed onto dest without leaving any .tmp.* sibling behind. */
    const std::string victim = radtest::tmp_path("xs_victim.txt");
    if (FILE* v = std::fopen(victim.c_str(), "w")) { std::fputs("keep", v); std::fclose(v); }
    const std::string dest = radtest::tmp_path("xs_stats.json");
    const std::string tmp = dest + ".tmp." + std::to_string((long long)getpid());
    ::unlink(tmp.c_str());
    if (::symlink(victim.c_str(), tmp.c_str()) != 0) SKIP("cannot plant a symlink here");
    const std::string body = "{\"format\":\"radiance-expert-stats/1\"}\n";
    CHECK_EQ(xs_write_atomic(dest, body), RAD_OK);
    std::string kept;
    if (FILE* v = std::fopen(victim.c_str(), "r")) {
        char buf[16];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, v)) > 0) kept.append(buf, n);
        std::fclose(v);
    }
    CHECK_EQ(kept, std::string("keep"));
    std::string written;
    if (FILE* d = std::fopen(dest.c_str(), "r")) {
        char buf[64];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, d)) > 0) written.append(buf, n);
        std::fclose(d);
    }
    CHECK_EQ(written, body);
    ::unlink(tmp.c_str());
    int stray_tmps = 0;
    if (DIR* dir = ::opendir(radtest::tmpdir().c_str())) {
        while (struct dirent* de = ::readdir(dir)) {
            if (std::string(de->d_name).rfind("xs_stats.json.tmp.", 0) == 0) ++stray_tmps;
        }
        ::closedir(dir);
    }
    CHECK_EQ(stray_tmps, 0);   /* renamed away, not left behind */
}

TEST(xs_profile_load_validates_n_trunk_without_out_and_rejects_sum_overflow) {
    auto write_prof = [](const std::string& body) {
        const std::string p = radtest::tmp_path("xs_profile_edge.json");
        if (FILE* f = std::fopen(p.c_str(), "wb")) {
            std::fwrite(body.data(), 1, body.size(), f);
            std::fclose(f);
        }
        return p;
    };

    std::vector<RadFileProfile> out;
    /* Out-of-range n_trunk_layers must be rejected even when caller passes n_trunk == nullptr. */
    CHECK_EQ(xs_profile_load(write_prof("{\"format\":\"radiance-expert-stats/1\","
                                        "\"n_trunk_layers\":-1,"
                                        "\"counts\":{\"decode\":[[1,2]]}}"),
                             &out, nullptr),
             RAD_E_INVAL);
    CHECK_EQ(xs_profile_load(write_prof("{\"format\":\"radiance-expert-stats/1\","
                                        "\"n_trunk_layers\":4294967298,"
                                        "\"counts\":{\"decode\":[[1,2]]}}"),
                             &out, nullptr),
             RAD_E_INVAL);
    CHECK_EQ(xs_profile_load(write_prof("{\"format\":\"radiance-expert-stats/1\","
                                        "\"n_trunk_layers\":18446744073709551615,"
                                        "\"counts\":{\"decode\":[[1,2]]}}"),
                             &out, nullptr),
             RAD_E_INVAL);

    /* Wrapping uint64_t sum must be rejected instead of normalizing against a wrapped total. */
    CHECK_EQ(xs_profile_load(write_prof("{\"format\":\"radiance-expert-stats/1\","
                                        "\"n_trunk_layers\":1,"
                                        "\"counts\":{\"decode\":[[18446744073709551615,1]]}}"),
                             &out, nullptr),
             RAD_E_INVAL);
}

RAD_TEST_MAIN()
