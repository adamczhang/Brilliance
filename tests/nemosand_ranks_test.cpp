/* NemoSand's generated architecture on two and four ranks, and its per-step rendezvous. */
#define RAD_ARCH_NO_EXPORTS 1
#include "nemochonk_fixture.h"
#include "nemosand.cpp"   /* written by plugin/nemosand/overlay.py at configure time */
#include "dispatch.h"
#include <atomic>
#include <thread>

namespace {
using namespace std::chrono_literals;

/* The joined file's G128 trunk: GDP outputs keep a scale per 128 columns, so four ranks can split
 * their 1536 inputs. The other linears are read alike by every world. */
void sand_encs(RadBuilder& b) {
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto iq = rad_enc_iq8r();
    auto g128 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(g128.transform, "fwht128");
    auto draft = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&draft, "zero", RAD_U8, 1, 128);
    b.encs = {{"gdp_out.", g128}, {"ffn_up_exps", mx}, {"ffn_down_exps", mx},
              {"mtp.draft_head.weight", draft}, {"mtp.eh_proj.weight", iq},
              {"ffn_up.", iq}, {"ffn_down.", iq}, {"ffn_up_shexp.", iq}, {"ffn_down_shexp.", iq},
              {"gdp_in.", iq}, {"ffn_latent_in.", iq}, {"ffn_latent_out.", iq},
              {"attn_qkv.", iq}, {"attn_output.", iq}, {"attn_idx_wq_b.", iq},
              {"output.weight", iq}, {"", rad_enc_plain(RAD_BF16)}};
}

int find_issue(const std::vector<std::string>& ops, const char* name) {
    const auto at = std::find(ops.begin(), ops.end(), name);
    return at == ops.end() ? -1 : (int)(at - ops.begin());
}
}  // namespace

TEST(nemosand_injects_once_between_blocks_on_every_rank) {
    Chonk f;
    f.release().kv.m.quant = "ktq";
    for (int world : {2, 4}) for (int rank = 0; rank < world; ++rank) for (int spec : {0, 3}) {
        ScopedEnv mode("BRL_SAND_MODE", "on");
        RadBuilder b;
        sand_encs(b);
        auto ctx = build_ctx(rank, world);
        ctx.max_spec = spec;
        REQUIRE_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_OK);
        for (const char* op : {"sand_window", "sand_prepare", "sand_inject"}) CHECK_EQ(count_op(b, op), 1);
        const auto& m = *nemochonk_ktq::models[rank];
        REQUIRE_EQ(m.layers.size(), (size_t)40);
        CHECK_EQ(m.layers[1].mix_read_fused_rows, 0);
        for (bool prefill : {false, true}) {   /* decode rows, then a step past the 64-row fusions */
            auto batch = prefill ? kit(b, {1}, {80, 40}) : kit(b, {1, 1}, {});
            const auto passes = run_passes(b, nemochonk_ktq::step, {batch.get()}, rank, world);
            CHECK_PASSES(b, passes);
            const auto ops = issued_ops(b, *passes[0]);
            CHECK_EQ(count_issued(ops, "sand_prepare"), 1);
            CHECK_EQ(count_issued(ops, "sand_inject"), 1);
            /* Every rank rolls its own token window, once for the verify rows and once for the prefill. */
            CHECK_EQ(count_issued(ops, "sand_window"), prefill ? 2 : 1);
            CHECK(find_issue(ops, "sand_window") < find_issue(ops, "sand_prepare"));
            /* The gather runs beside block zero, so it is issued before the embedding. */
            CHECK(find_issue(ops, "sand_prepare") < find_issue(ops, "embed_lookup"));
            const int at = find_issue(ops, "sand_inject");
            REQUIRE(at > 0 && at + 1 < (int)ops.size());
            /* Block 0 writes the residual without also reading it for block 1. */
            CHECK(ops[at - 1].find("write") != std::string::npos);
            CHECK(ops[at - 1].find("read") == std::string::npos);
            CHECK(ops[at + 1].find("wres_read") == 0);
        }
        if (!spec) continue;
        auto ver = kit(b, {3}, {});
        auto hist = history_pass(b, *ver);
        const auto draft = run_passes(b, nemochonk_ktq::step, {ver.get(), hist.get()}, rank, world);
        CHECK_PASSES(b, draft);
        const auto ops = issued_ops(b, *draft[1]);
        CHECK(!ops.empty());
        for (const char* op : {"sand_window", "sand_prepare", "sand_inject"}) CHECK_EQ(count_issued(ops, op), 0);
    }
}

TEST(nemosand_mode_and_world_limits) {
    Chonk f;
    f.release().kv.m.quant = "ktq";
    auto declare = [&](RadBuilder& b, int world, const char* value) {
        ScopedEnv mode("BRL_SAND_MODE", value);
        sand_encs(b);
        auto ctx = build_ctx(world - 1, world);
        return nemochonk_ktq::declare(&b, f.meta(), &ctx);
    };
    for (int world : {2, 4}) {
        RadBuilder off;
        REQUIRE_EQ(declare(off, world, "off"), RAD_OK);
        for (const char* op : {"sand_window", "sand_prepare", "sand_inject"}) CHECK_EQ(count_op(off, op), 0);
        RadBuilder wrong;
        CHECK_EQ(declare(wrong, world, "maybe"), RAD_E_UNSUPPORTED);
    }
    for (int world : {1, 8}) for (const char* value : {"on", "off"}) {
        RadBuilder b;
        CHECK_EQ(declare(b, world, value), RAD_E_UNSUPPORTED);
    }
    /* The other limits, each alone. (No sequences at all is refused earlier, by the KTQ source.) */
    for (int world : {2, 4}) for (int limit = 0; limit < 3; ++limit) {
        ScopedEnv mode("BRL_SAND_MODE", "on");
        RadBuilder b;
        sand_encs(b);
        auto ctx = build_ctx(world - 1, world);
        if (limit == 0) ctx.max_seqs = 9;
        if (limit == 1) ctx.max_tok = 1024;
        if (limit == 2) ctx.tp_wire_lossy = 1;
        CHECK_EQ(nemochonk_ktq::declare(&b, f.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
    /* Drafting is the profile's choice, and the gather cannot follow a chained launch. */
    RadArchProbe probe{};
    REQUIRE_EQ(nemochonk_ktq::probe(f.meta(), &probe), RAD_OK);
    CHECK_EQ(probe.draft_depth, 0);
    CHECK_EQ(probe.chain_pays, (int)RAD_CHAIN_NONE);
}

TEST(nemosand_dispatch_waits_for_every_rank) {
    for (int world : {2, 4}) {
        sand::Dispatch d(world);
        std::mutex guard;
        std::condition_variable wake;
        const bool failed = false;
        const int steps = 500;
        std::vector<std::atomic<int>> entered(steps + 1);
        std::atomic<int> early{0}, refused{0};
        std::vector<std::thread> ranks;
        for (int rank = 0; rank < world; ++rank)
            ranks.emplace_back([&, rank] {
                try {
                    for (int step = 1; step <= steps; ++step) {
                        std::unique_lock lock(guard);
                        ++entered[step];
                        /* The last rank disagrees on every tenth step. */
                        const uint64_t digest = step % 10 || rank + 1 < world ? 7 : 9;
                        d.commit(lock, wake, failed, rank, step, digest);
                        if (entered[step] != world) ++early;
                    }
                } catch (const std::exception&) { ++refused; }
            });
        for (auto& t : ranks) t.join();
        CHECK_EQ(early.load(), 0);
        CHECK_EQ(refused.load(), 0);
        CHECK_EQ(d.finished, steps);
        CHECK_EQ(d.compared, (uint64_t)steps);
        CHECK_EQ(d.different, (uint64_t)steps / 10);
    }
}

/* One process per card: a group holds one rank, which never waits for the others, and the digests of
 * the ranks' residuals can still be compared by their chains. */
TEST(nemosand_dispatch_of_one_rank_waits_for_nobody) {
    for (int world : {2, 4}) {
        std::vector<uint64_t> chain;
        for (int rank = 0; rank < world; ++rank) {
            sand::Dispatch d(world, rank);
            CHECK_EQ(d.leader(), rank);
            std::mutex guard;
            std::condition_variable wake;
            const bool failed = false;
            for (int step = 1; step <= 50; ++step) {
                std::unique_lock lock(guard);
                d.commit(lock, wake, failed, rank, step, 1000 + step, 1ms);
            }
            CHECK_EQ(d.finished, 50);
            CHECK_EQ(d.compared, (uint64_t)0);
            chain.push_back(d.chain);
            bool refused = false;
            std::unique_lock lock(guard);
            try { d.commit(lock, wake, failed, (rank + 1) % world, 51, 0, 1ms); }
            catch (const std::runtime_error&) { refused = true; }
            CHECK(refused);   /* a rank this process does not hold */
        }
        for (uint64_t c : chain) CHECK(c != 0 && c == chain[0]);
        CHECK_EQ(sand::Dispatch(world).leader(), 0);
    }
}

TEST(nemosand_dispatch_refuses_a_bad_step) {
    for (int world : {1, 3, 8}) {
        bool refused = false;
        try { sand::Dispatch d(world); } catch (const std::runtime_error&) { refused = true; }
        CHECK(refused);
    }
    std::mutex guard;
    std::condition_variable wake;
    auto refuses = [&](sand::Dispatch& d, bool failed, int rank, int step) {
        std::unique_lock lock(guard);
        try { d.commit(lock, wake, failed, rank, step, 0, 1ms); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    for (int world : {2, 4}) {
        sand::Dispatch d(world);
        CHECK(refuses(d, false, -1, 1));
        CHECK(refuses(d, false, world, 1));   /* rank 2 of a pair must not count */
        CHECK(refuses(d, false, 0, 2));       /* a step ahead */
        CHECK(refuses(d, false, 0, 1));       /* alone: the wait ends */
        CHECK(refuses(d, false, 0, 1));       /* the same rank again */
        CHECK_EQ(d.finished, 0);
        CHECK_EQ(d.compared, (uint64_t)0);
        sand::Dispatch broken(world);
        CHECK(refuses(broken, true, 0, 1));
    }
}

RAD_TEST_MAIN()
