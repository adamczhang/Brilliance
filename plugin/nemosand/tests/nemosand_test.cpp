// Host checks of the token window (history.h), the adapter's shutdown (fast.h), the engine's launch
// guard and the saved cache's identity.
#include "rad_test.h"
#include "engine_priv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "../fast.h"
#include <random>

namespace rad {
// This binary's own body for the engine's test friend.
struct EngineQuietTestAccess {
    static int read(Engine& e, const RadFile& f) { return e.read_container_metadata(f); }
    static KVManager& serve(Engine& e, const std::string& path) {
        e.file_ = std::make_unique<RadFile>();
        if (e.file_->open(path.c_str()) != RAD_OK) throw std::runtime_error("fixture container");
        e.ranks_.push_back(std::make_unique<Engine::Rank>());
        return e.ranks_[0]->kv;
    }
    static std::string identity(Engine& e) { return e.prefix_file_identity(); }
};
}
using Access = rad::EngineQuietTestAccess;

namespace {
constexpr int spec = 4, W = sand_past + spec;

int32_t token(int64_t conversation, int64_t pos) {
    return int32_t(1000 + (conversation * 7919 + pos * 104729) % 200000);
}

// What a conversation has committed, its state slot, and the rows its last verify step kept: 0 while
// it prefills. The scheduler takes a checkpoint only at the end of a prefill chunk, and a sequence
// that has started to decode is prefilled again only after a restore or on a cleared slot.
struct Chat {
    std::vector<int32_t> tokens;
    int slot = 0, kept = 0;
};
struct Snapshot { std::vector<int32_t> tokens, window; };
struct Card {
    std::vector<int32_t> state = std::vector<int32_t>(16 * W, 0);
    Histories histories;
    int checked = 0;
    int32_t* window(int slot) { return state.data() + slot * W; }
    void hand_out(Chat& c, int slot) {
        c = Chat{};
        c.slot = slot;
        std::fill_n(window(slot), W, 0);   // the engine zeroes a slot it hands to a new sequence
    }
    Snapshot save(const Chat& c) {
        CHECK_EQ(c.kept, 0);
        return { c.tokens, std::vector<int32_t>(window(c.slot), window(c.slot) + W) };
    }
    void restore(Chat& c, int slot, const Snapshot& s) {
        c.tokens = s.tokens;
        c.kept = 0;
        c.slot = slot;
        std::copy(s.window.begin(), s.window.end(), window(slot));
    }
    // One step: each chat's fed rows, of which `keep` commit. Verify steps read the last step's count.
    struct Feed { Chat* chat; std::vector<int32_t> rows; int keep; bool verify; };
    void step(std::vector<Feed> feeds, int64_t offset = 0) {
        std::vector<int32_t> tok, pos, cu{ 0 }, past(feeds.size() * sand_past);
        for (auto& f : feeds) {
            const int64_t at = offset + (int64_t)f.chat->tokens.size();
            for (size_t i = 0; i < f.rows.size(); ++i) {
                tok.push_back(f.rows[i]);
                pos.push_back(int32_t(at + (int64_t)i));
            }
            cu.push_back((int32_t)tok.size());
        }
        for (size_t s = 0; s < feeds.size(); ++s) {
            Chat& c = *feeds[s].chat;
            REQUIRE(feeds[s].verify || c.kept == 0);
            sand_roll(tok.data(), cu[s], cu[s + 1], feeds[s].verify ? std::max(1, c.kept) : 0,
                      window(c.slot), W, past.data() + s * sand_past);
        }
        size_t seq = 0;
        histories.visit((int)tok.size(), (int)feeds.size(), cu.data(), past.data(), pos.data(), tok.data(),
                        [&](int row, const std::vector<int32_t>& h) {
            while (row >= cu[seq + 1]) ++seq;
            std::vector<int32_t> truth = feeds[seq].chat->tokens;
            truth.insert(truth.end(), feeds[seq].rows.begin(), feeds[seq].rows.begin() + (row - cu[seq] + 1));
            const size_t want = std::min<size_t>(8, truth.size());
            CHECK(h.size() >= want);
            CHECK(std::equal(truth.end() - (ptrdiff_t)want, truth.end(), h.end() - (ptrdiff_t)want));
            ++checked;
        });
        for (auto& f : feeds) {
            f.chat->tokens.insert(f.chat->tokens.end(), f.rows.begin(), f.rows.begin() + f.keep);
            f.chat->kept = f.verify ? f.keep : 0;
        }
    }
    void prefill(Chat& c, int64_t id, int64_t n) {
        std::vector<int32_t> rows;
        for (int64_t i = 0; i < n; ++i) rows.push_back(token(id, (int64_t)c.tokens.size() + i));
        step({ { &c, rows, (int)n, false } });
    }
};
std::vector<int32_t> draft(int64_t id, const Chat& c, int n, int wrong_from) {
    std::vector<int32_t> rows;
    for (int i = 0; i < n; ++i)
        rows.push_back(token(i < wrong_from ? id : id + 5000, (int64_t)c.tokens.size() + i));
    return rows;
}
template<class F> bool refused(F f) {
    try { f(); } catch (const std::runtime_error&) { return true; }
    return false;
}
}

TEST(windows_follow_prefill_drafts_and_rejections_past_32768) {
    Card card;
    Chat a;
    card.hand_out(a, 3);
    for (int n : { 1, 2, 3, 1, 5, 9, 512 }) card.prefill(a, 1, n);
    while (a.tokens.size() < 80000) card.prefill(a, 1, 512);
    for (int keep : { 1, 5, 2, 1, 1, 4, 3, 5, 1 })
        card.step({ { &a, draft(1, a, 1 + spec, keep), keep, true } });
    CHECK(a.tokens.size() > 80000);
    CHECK(card.checked > 80000);
}

TEST(a_restore_continues_from_the_checkpoint_not_from_the_rejected_draft) {
    Card card;
    Chat a, b;
    card.hand_out(a, 0);
    for (int i = 0; i < 80; ++i) card.prefill(a, 2, 512);   // 40,960: past the old limit
    const Snapshot prompt = card.save(a);
    card.step({ { &a, draft(2, a, 5, 1), 1, true } });      // four rejected rows are still stored
    card.step({ { &a, draft(2, a, 5, 3), 3, true } });
    card.hand_out(b, 5);
    card.prefill(b, 77, 600);                               // the slot's previous owner
    card.restore(b, 5, prompt);
    std::vector<int32_t> other;
    for (int i = 0; i < 40; ++i) other.push_back(token(9, i));
    card.step({ { &b, other, 40, false } });                // another next turn after one prefix
    card.step({ { &b, draft(9, b, 5, 2), 2, true } });
    card.restore(a, 0, prompt);                             // into the slot that held the drafts
    card.step({ { &a, draft(2, a, 5, 5), 5, true }, { &b, draft(9, b, 3, 1), 1, true } });
}

TEST(a_reused_slot_does_not_see_its_last_owner) {
    Card card;
    Chat a, b;
    card.hand_out(a, 2);
    card.prefill(a, 3, 100);
    card.hand_out(b, 2);
    for (int n : { 1, 1, 1, 6 }) card.prefill(b, 4, n);
    card.step({ { &b, draft(4, b, 5, 1), 1, true } });
}

TEST(random_mixed_batches_match_full_histories) {
    std::mt19937 rng(20261222);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    Card card;
    std::vector<Chat> chats(8);
    std::vector<int64_t> ids(8);
    std::vector<std::pair<int64_t, Snapshot>> saved;
    int64_t next = 100;
    for (int i = 0; i < 8; ++i) { card.hand_out(chats[i], i); ids[i] = next++; }
    for (int round = 0; round < 3000; ++round) {
        std::vector<Card::Feed> feeds;
        std::vector<int> order(8);
        for (int i = 0; i < 8; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        const int count = pick(1, 8), verify = pick(0, 1) ? pick(0, count) : 0;
        for (int i = 0; i < count; ++i) {
            const int k = order[i];
            const bool v = chats[k].kept || (i < verify && !chats[k].tokens.empty());
            const int n = v ? pick(1, 1 + spec) : pick(1, 20), keep = v ? pick(1, n) : n;
            feeds.push_back({ &chats[k], draft(ids[k], chats[k], n, keep), keep, v });
        }
        card.step(feeds);
        const int k = pick(0, 7);
        if (pick(0, 3) == 0 && !chats[k].kept && !chats[k].tokens.empty()) saved.push_back({ ids[k], card.save(chats[k]) });
        if (pick(0, 5) == 0) {
            if (saved.empty() || pick(0, 1)) { card.hand_out(chats[k], chats[k].slot); ids[k] = next++; }
            else {
                const auto& [id, s] = saved[(size_t)pick(0, (int)saved.size() - 1)];
                card.restore(chats[k], chats[k].slot, s);
                ids[k] = id;
            }
        }
    }
    CHECK(card.checked > 50000);
}

TEST(bad_windows_and_spans_are_refused) {
    int32_t tok[16]{}, win[W], past[sand_past];
    std::fill_n(win, W, 5);
    sand_roll(tok, 0, 5, spec + 2, win, W, past);   // past the window
    CHECK_EQ(past[0], -1);
    sand_roll(tok, 0, 6, 1, win, W, past);          // more rows than the draft depth allows
    CHECK_EQ(past[6], -1);
    CHECK(std::all_of(win, win + W, [](int32_t t) { return t == 5; }));

    Histories h;
    auto visit = [&](std::vector<int32_t> cu, std::vector<int32_t> pos, std::vector<int32_t> seven) {
        std::vector<int32_t> t(pos.size(), 2000);
        h.visit((int)pos.size(), (int)cu.size() - 1, cu.data(), seven.data(), pos.data(), t.data(),
                [](int, const auto&) {});
    };
    const std::vector<int32_t> good(7, 1500), missing(7, -1);
    CHECK(!refused([&] { visit({ 0, 2 }, { 70000, 70001 }, good); }));
    CHECK(!refused([&] { visit({ 0, 2 }, { 0, 1 }, missing); }));   // nothing before position 0
    CHECK(refused([&] { visit({ 0, 2 }, { 70000, 70001 }, missing); }));
    CHECK(refused([&] { visit({ 0, 2 }, { 70000, 70002 }, good); }));
    CHECK(refused([&] { visit({ 0, 1 }, { -1 }, good); }));
    CHECK(refused([&] { visit({ 0, 1 }, { 5, 6 }, good); }));
}

TEST(an_instance_closed_after_its_stream_does_not_wait_on_it) {
    // The engine's order at shutdown: drain, destroy the streams, then close the instances. The prepare
    // instances of ranks 1 to 3 allocate nothing, so the last step's report is set up by hand.
    for (int rank = 1; rank < 4; rank++) {
        RadStream q = nullptr;
        REQUIRE_EQ(rad_stream_create(&q, 0), (int)RAD_OK);
        auto last = std::make_unique<sand::Instance>(nullptr, rank, true);
        last->report.allocate(sizeof(float), RAD_MEM_HOST_PINNED);
        *static_cast<float*>(last->report.ptr) = 0.5f;
        last->done.create();
        REQUIRE_EQ(rad_event_record(last->done.ev, q), (int)RAD_OK);
        last->previous = last->last_count = 1;
        REQUIRE_EQ(rad_stream_sync(q), (int)RAD_OK);
        rad_stream_destroy(q);
        const int64_t waits = rad::rad_dev_host_blocks();
        last.reset();
        CHECK_EQ(rad::rad_dev_host_blocks() - waits, (int64_t)0);
    }
}

namespace {
std::string container(const char* arch) {
    const std::string path = radtest::tmp_path((std::string(arch) + "-guard.rad").c_str());
    rad::RadWriter w;
    if (w.begin(path.c_str()) != RAD_OK) throw std::runtime_error("fixture container");
    w.set_arch(arch);
    for (const char* k : { "n_layers", "n_embd", "n_head", "n_head_kv", "head_dim", "n_ff", "n_vocab" })
        w.meta_i(k, 16);
    rad::RadWriter::Weight t;
    t.name = "output.weight";
    t.enc = rad_enc_plain(RAD_BF16);
    t.rank = 2;
    t.shape[0] = t.shape[1] = 16;
    const std::vector<uint8_t> zeros(512);
    const void* planes[] = { zeros.data() };
    if (w.add_weight(t, planes) < 0 || w.finish() != RAD_OK) throw std::runtime_error("fixture container");
    return path;
}
int launch(const char* arch, bool prefix, int ppc_rank) {
    rad::Config c;
    c.prefix_cache = prefix;
    c.ppc_rank = ppc_rank;
    rad::Engine e(c);
    rad::RadFile f;
    if (f.open(container(arch).c_str()) != RAD_OK) return RAD_E_IO;
    return Access::read(e, f);
}
}

TEST(prefix_cache_and_a_process_per_card_are_served) {
    CHECK_EQ(launch("nemosand", true, -1), (int)RAD_OK);
    CHECK_EQ(launch("nemosand", false, -1), (int)RAD_OK);
    for (bool prefix : { false, true })
        for (int rank : { 0, 1 }) CHECK_EQ(launch("nemosand", prefix, rank), (int)RAD_OK);
    CHECK_EQ(launch("llama", true, 0), (int)RAD_OK);
}

namespace {
// A cache with a host tier over the groups NemoSand declares: with the adapter off, or in the
// releases before the window (which refused the prefix cache), there is no token group.
struct Rig {
    rad::Pools pools;
    rad::CheckpointStore ck;
    rad::KVManager kv;
    rad::PrefixCache pc;
    rad::IdleTiers tiers;
    rad::Config cfg;
    std::vector<rad::KVGroupInfo> groups;
    explicit Rig(bool window) {
        cfg.vram_weights_mib = cfg.vram_kv_mib = cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 2;
        cfg.checkpoint_interval = 32;
        cfg.checkpoint_slots = 4;
        cfg.prefix_cache = true;
        groups.resize(2);
        groups[1].name = "kv_sparse";
        groups[1].decl.kind = RAD_KV_FULL;
        groups[1].decl.dtype = RAD_BF16;
        groups[1].decl.n_head_kv = 2;
        groups[1].decl.head_dim = 8;
        groups[1].block_size = 16;
        groups[1].layers = { 0, 1 };
        if (window) {
            rad::KVGroupInfo g;
            g.name = "kv_sand_tokens";
            g.decl.kind = RAD_KV_CONV;
            g.decl.dtype = RAD_I32;
            g.decl.conv_width = sand_past + 1;
            g.decl.n_head_kv = g.decl.head_dim = 1;
            g.layers = { 2 };
            groups.push_back(g);
        }
        REQUIRE_EQ(pools.configure(cfg, 0, &rad::rad_malloc_allocator(), &rad::rad_malloc_allocator()), (int)RAD_OK);
        REQUIRE_EQ(kv.configure(groups, cfg, pools.kv()), (int)RAD_OK);
        if (kv.checkpoint_bytes() > 0) {
            REQUIRE_EQ(ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * 4), (int)RAD_OK);
            kv.set_checkpoint_store(&ck, 0);
        }
        REQUIRE_EQ(pc.configure(cfg, &kv, cfg.checkpoint_interval), (int)RAD_OK);
        rad::IdleTiers::Config t;
        t.entry_bytes = kv.plan(1)->bytes_per_block;
        t.host_cap_bytes = t.entry_bytes * 32;
        t.ckpt_bytes = kv.checkpoint_bytes();
        t.ckpt_slots = cfg.checkpoint_slots;
        t.block_tokens = pc.block_size();
        REQUIRE_EQ(tiers.configure(t), (int)RAD_OK);
        pc.set_tiers(&tiers);
    }
    void save(const std::string& path, const std::string& id) {
        std::vector<int32_t> prompt(64, 1234);
        REQUIRE_EQ(kv.add_sequence(1), (int)RAD_OK);
        REQUIRE_EQ(kv.ensure(1, 64), (int)RAD_OK);
        const std::vector<std::vector<int32_t>> blocks = { kv.block_table(1, 1) };
        REQUIRE_EQ(pc.insert(1, prompt, {}, blocks, 64), (int)RAD_OK);
        kv.free_sequence(1);
        for (int k = 0; k < 32; ++k) {
            std::vector<rad::TierJob> jobs;
            tiers.plan_writeback(1 << 20, &jobs);
            if (jobs.empty()) break;
            for (const auto& j : jobs) tiers.report(j, true);
        }
        rad::PrefixCache::FileStats st;
        REQUIRE_EQ(pc.save(path, id, ck.mem_arena(), &st), (int)RAD_OK);
        REQUIRE(st.entries > 0);
    }
};
std::string identity(bool window, const std::string& path) {
    const Rig rig(window);
    rad::Pools pools;   // the rig's manager holds the rig's own
    CHECK_EQ(pools.configure(rig.cfg, 0, &rad::rad_malloc_allocator(), &rad::rad_malloc_allocator()), (int)RAD_OK);
    rad::Engine e(rig.cfg);
    CHECK_EQ(Access::serve(e, path).configure(rig.groups, rig.cfg, pools.kv()), (int)RAD_OK);
    return Access::identity(e);
}
}

TEST(a_cache_saved_without_the_token_window_is_never_read) {
    const std::string model = container("nemosand"), file = radtest::tmp_path("nemosand-old.pcs");
    const std::string on = identity(true, model), off = identity(false, model);
    REQUIRE(!off.empty());
    CHECK(on != off);
    CHECK(on.find("kv_sand_tokens") != std::string::npos);
    rad::PrefixCache::FileStats st;
    { Rig(false).save(file, off); }
    {
        Rig now(true);
        CHECK_EQ(now.pc.load(file, on, now.ck.mem_arena(), &st), (int)RAD_E_FORMAT);
        CHECK_EQ(st.entries, 0);
        CHECK_EQ(now.pc.probe_hit(std::vector<int32_t>(65, 1234), {}).n_attn_tokens, 0);
    }
    // The same path and calls do load a file with the current layout.
    { Rig(true).save(file, on); }
    Rig again(true);
    CHECK_EQ(again.pc.load(file, on, again.ck.mem_arena(), &st), (int)RAD_OK);
    CHECK(st.entries > 0);
    // And a server with the adapter off refuses that one.
    { Rig(true).save(file, on); }
    Rig plain(false);
    CHECK_EQ(plain.pc.load(file, off, plain.ck.mem_arena(), &st), (int)RAD_E_FORMAT);
}

RAD_TEST_MAIN()
