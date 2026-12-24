/* ppc_wire_test.cpp -- PPC-1's step-command wire (core/ppc/wire.h), stage ppc2-seam.
 *
 * Round trips of every section a StepCmd carries, in the order written; refusal of a record that
 * is out of sequence, damaged, truncated, of an unknown kind or with a section running past its
 * payload; the fixed layouts ppc3 will place in named sections. Host only, no device. (The test
 * patterns follow the first Brilliance's split_test: encode, decode, compare, then corrupt.) */
#include "rad_test.h"
#include "ppc/wire.h"
#include "rad_types.h"
#include "rad_spechub.h"

#include <cstddef>
#include <cstring>
#include <vector>

using namespace rad;
using namespace rad::ppc;

namespace {

/* A record with one section of every kind, in the order the step loop writes them for an
 * issued-ahead MODEL release (upload, clears, restore, advance, arena, KV mark, stage) and a POST
 * (saves, then the acceptance). */
CmdWriter full_writer() {
    CmdWriter w;
    w.upload(41);
    const SecClear cl[2] = { { 3, 7 }, { 5, 1 } };
    w.clears(cl, 2);
    Ckpt r;
    r.ck_slot = 4;
    r.slots = { 7, -1, 2 };
    r.win = { 100, 101, 102, 103 };
    w.restore(r);
    SecAdvance a{};
    a.mode = 6;
    a.round = 0;
    a.rows = -1;
    a.from_proposal = 0;
    a.build = 41;
    w.advance(a);
    SecArena ar{};
    ar.level = 2;
    ar.first_layer = 9;
    ar.rows = 4096;
    ar.n_tok = 2048;
    ar.more = 1;
    ar.lend = 1;
    w.arena(ar);
    w.kv_marks({ 123456789012LL, 98765432109LL, 77 });
    const int32_t slots[3] = { 7, 8, 9 };
    w.ckpt_snap(true, slots, 3);
    Ckpt s;
    s.ck_slot = 2;
    s.inside = true;
    s.slots = { 1, 2 };
    w.save(s);
    return w;
}

}  /* namespace */

TEST(the_wire_layouts_are_fixed) {
    CHECK_EQ(sizeof(CmdHdr), (size_t)64);
    CHECK_EQ(sizeof(SecHdr), (size_t)8);
    CHECK_EQ(sizeof(SampHdr), (size_t)64);
    CHECK_EQ(sizeof(SecArena), (size_t)32);
    CHECK_EQ(sizeof(SecKvMarks), (size_t)24);
    CHECK_EQ(sizeof(SecAdvance), (size_t)24);
    CHECK_EQ(sizeof(SecCkpt), (size_t)16);
    CHECK_EQ(sizeof(SecTier), (size_t)24);
    CHECK_EQ(sizeof(SecTierWait), (size_t)16);
    CHECK_EQ(sizeof(SecStageRun), (size_t)24);
    CHECK_EQ(offsetof(CmdHdr, seq), (size_t)8);
    CHECK_EQ(offsetof(CmdHdr, checksum), (size_t)40);
    CHECK_EQ(offsetof(SampHdr, checksum), (size_t)56);
    /* The checksum is FNV-1a 64: its published value for "a". */
    CHECK_EQ(fnv1a("a", 1), 0xaf63dc4c8601ec8cull);
}

TEST(a_step_command_round_trips_every_section_in_order) {
    const CmdWriter w = full_writer();
    CHECK_EQ(w.sections(), 8);
    std::vector<uint8_t> sec(4096, 0xcd);
    const int64_t n = w.encode(sec.data(), (int64_t)sec.size(), kCmdModel, 17, 230, 0);
    REQUIRE(n > 0);
    CHECK_EQ(n, w.bytes());
    CHECK_EQ(n % 8, (int64_t)0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), (int64_t)sec.size(), 17, &v));
    CHECK_EQ((int)v.hdr.kind, (int)kCmdModel);
    CHECK_EQ(v.hdr.step, 230);
    REQUIRE_EQ(v.sec.size(), (size_t)8);
    const uint16_t order[8] = { kSecUpload, kSecClears, kSecRestores, kSecAdvance, kSecArena,
                                kSecKvMarks, kSecCkptSnap, kSecSaves };
    for (int i = 0; i < 8; ++i) CHECK_EQ((int)v.sec[(size_t)i].tag, (int)order[i]);

    SecUpload u{};
    REQUIRE(read_pod(v.sec[0], &u));
    CHECK_EQ(u.build, (uint64_t)41);
    std::vector<SecClear> cl;
    REQUIRE(read_clears(v.sec[1], &cl));
    REQUIRE_EQ(cl.size(), (size_t)2);
    CHECK_EQ(cl[1].group, 5);
    CHECK_EQ(cl[1].slot, 1);
    std::vector<Ckpt> ck;
    REQUIRE(read_ckpts(v.sec[2], &ck));
    REQUIRE_EQ(ck.size(), (size_t)1);
    CHECK_EQ(ck[0].ck_slot, 4);
    CHECK(!ck[0].inside);
    CHECK(ck[0].slots == std::vector<int32_t>({ 7, -1, 2 }));
    CHECK(ck[0].win == std::vector<int32_t>({ 100, 101, 102, 103 }));
    SecAdvance a{};
    REQUIRE(read_pod(v.sec[3], &a));
    CHECK_EQ(a.mode, 6);
    CHECK_EQ(a.rows, -1);
    CHECK_EQ(a.build, (uint64_t)41);
    SecArena ar{};
    REQUIRE(read_pod(v.sec[4], &ar));
    CHECK_EQ(ar.level, 2);
    CHECK_EQ(ar.first_layer, 9);
    CHECK_EQ(ar.rows, (int64_t)4096);
    CHECK_EQ(ar.more, 1u);
    CHECK_EQ(ar.lend, 1);
    SecKvMarks m{};
    REQUIRE(read_pod(v.sec[5], &m));
    CHECK_EQ(m.loan, 123456789012LL);
    CHECK_EQ(m.offer, 98765432109LL);
    CHECK_EQ(m.offer_seq, (uint64_t)77);
    bool armed = false;
    std::vector<int32_t> slots;
    REQUIRE(read_ckpt_snap(v.sec[6], &armed, &slots));
    CHECK(armed);
    CHECK(slots == std::vector<int32_t>({ 7, 8, 9 }));
    ck.clear();
    REQUIRE(read_ckpts(v.sec[7], &ck));
    CHECK(ck[0].inside);
    CHECK(ck[0].win.empty());
    /* A section read as the wrong kind is refused. */
    CHECK(!read_pod(v.sec[0], &ar));
    CHECK(!read_clears(v.sec[0], &cl));
}

/* A disarmed stage still carries its slots: Ctx::set_ckpt_snap keeps them either way, and the
 * follower must keep what rank 0 keeps. */
TEST(a_disarmed_stage_carries_its_slots) {
    CmdWriter w;
    const int32_t slots[2] = { 4, 5 };
    w.ckpt_snap(false, slots, 2);
    std::vector<uint8_t> sec(256);
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdAll, 1, 0, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), (int64_t)sec.size(), 1, &v));
    bool armed = true;
    std::vector<int32_t> got;
    REQUIRE(read_ckpt_snap(v.sec[0], &armed, &got));
    CHECK(!armed);
    CHECK(got == std::vector<int32_t>({ 4, 5 }));
}

TEST(an_empty_post_record_is_a_header_alone) {
    CmdWriter w;
    CHECK(w.empty());
    std::vector<uint8_t> sec(64);
    CHECK_EQ(w.encode(sec.data(), 64, kCmdPost, 3, -1, 0), (int64_t)64);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), 64, 3, &v));
    CHECK(v.sec.empty());
    CHECK_EQ((int)v.hdr.kind, (int)kCmdPost);
    CHECK_EQ(v.hdr.step, -1);
}

TEST(a_lost_reordered_damaged_or_truncated_record_is_refused) {
    const CmdWriter w = full_writer();
    std::vector<uint8_t> sec(4096);
    const int64_t n = w.encode(sec.data(), (int64_t)sec.size(), kCmdAll, 9, 1, 0);
    REQUIRE(n > 0);
    CmdView v;
    const char* why = nullptr;
    /* Out of sequence: a lost record (want 8, got 9) and a replay (want 10). */
    CHECK_EQ(decode_cmd(sec.data(), n, 8, &v, &why), RAD_E_STATE);
    CHECK(why && std::strcmp(why, "out of sequence") == 0);
    CHECK_EQ(decode_cmd(sec.data(), n, 10, &v), RAD_E_STATE);
    /* No sequence check asked: decodes. */
    CHECK_OK(decode_cmd(sec.data(), n, 0, &v));
    /* Every payload byte is covered by the checksum. */
    for (int64_t at = (int64_t)sizeof(CmdHdr); at < n; at += 7) {
        std::vector<uint8_t> bad(sec.begin(), sec.begin() + n);
        bad[(size_t)at] ^= 0x10;
        CHECK_EQ(decode_cmd(bad.data(), n, 9, &v), RAD_E_STATE);
    }
    /* Truncated: the section is shorter than the payload says. */
    CHECK_EQ(decode_cmd(sec.data(), n - 8, 9, &v, &why), RAD_E_STATE);
    CHECK(why && std::strcmp(why, "payload past the section") == 0);
    CHECK_EQ(decode_cmd(sec.data(), 32, 9, &v), RAD_E_STATE);
    /* A wrong magic, version or kind. */
    std::vector<uint8_t> bad(sec.begin(), sec.begin() + n);
    bad[0] ^= 1;
    CHECK_EQ(decode_cmd(bad.data(), n, 9, &v), RAD_E_STATE);
    bad = std::vector<uint8_t>(sec.begin(), sec.begin() + n);
    CmdHdr h;
    std::memcpy(&h, bad.data(), sizeof h);
    h.version = kWireVersion + 1;
    std::memcpy(bad.data(), &h, sizeof h);
    CHECK_EQ(decode_cmd(bad.data(), n, 9, &v), RAD_E_STATE);
    h.version = kWireVersion;
    h.kind = 99;
    std::memcpy(bad.data(), &h, sizeof h);
    CHECK_EQ(decode_cmd(bad.data(), n, 9, &v), RAD_E_STATE);
    /* A section count past the payload, even with a matching checksum. */
    h.kind = kCmdAll;
    h.n_sections += 1;
    std::memcpy(bad.data(), &h, sizeof h);
    CHECK_EQ(decode_cmd(bad.data(), n, 9, &v, &why), RAD_E_STATE);
    /* A record that does not fit its section is not written. */
    CHECK_EQ(w.encode(sec.data(), w.bytes() - 1, kCmdAll, 1, 0, 0), (int64_t)RAD_E_FULL);
}

/* A sampler packet's header: the follower takes the sequence and the checksum from it. */
TEST(a_sampler_packet_header_is_checked) {
    std::vector<uint8_t> pk(64 + 16, 0);
    SampHdr h{};
    h.magic = kSampMagic;
    h.version = kWireVersion;
    h.seq = 5;
    h.payload_bytes = 16;
    for (int i = 0; i < 16; ++i) pk[64 + (size_t)i] = (uint8_t)i;
    h.checksum = fnv1a(pk.data() + 64, 16);
    std::memcpy(pk.data(), &h, sizeof h);
    SampHdr out{};
    CHECK_OK(check_samp(pk.data(), (int64_t)pk.size(), 5, &out));
    CHECK_EQ(out.seq, (uint64_t)5);
    CHECK_EQ(check_samp(pk.data(), (int64_t)pk.size(), 6, &out), RAD_E_STATE);
    CHECK_EQ(check_samp(pk.data(), 70, 5, &out), RAD_E_STATE);
    pk[70] ^= 1;
    CHECK_EQ(check_samp(pk.data(), (int64_t)pk.size(), 5, &out), RAD_E_STATE);
}

/* A step's coupled draws travel once, as a section of their own ahead of the first draft pass: a
 * block head's one query and a serial head's rounds read the same rows. */
TEST(a_steps_draws_are_a_section_of_their_own) {
    CmdWriter w;
    const RadMtpCoupleDraw rows[] = {{7, 17, 81, 3, 1}, {99, 0, 82, 0, 0}};
    CHECK(!w.draws(4, nullptr, 2));
    CHECK(!w.draws(4, rows, 0));
    CHECK(w.empty());
    REQUIRE(w.draws(4, rows, 2));
    w.advance({6, 0, 2, 0, 41});
    std::vector<uint8_t> sec((size_t)w.bytes());
    REQUIRE(w.encode(sec.data(), w.bytes(), kCmdAll, 3, 4, 1) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), w.bytes(), 3, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)2);
    CHECK_EQ(std::string(sec_tag_name(v.sec[0].tag)), std::string("DRAWS"));
    SecDraws h{};
    const uint8_t* data = nullptr;
    REQUIRE(read_draws(v.sec[0], &h, &data));
    CHECK_EQ(h.step, 4);
    CHECK_EQ(h.n, 2);
    CHECK_EQ(std::memcmp(data, rows, sizeof rows), 0);
    /* The advance beside it is the plain one, and neither reads as the other. */
    SecAdvance a{};
    REQUIRE(read_pod(v.sec[1], &a));
    CHECK_EQ(a.rows, 2);
    CHECK_EQ(a.build, (uint64_t)41);
    CHECK(!read_draws(v.sec[1], &h, &data));
    CHECK(!read_pod(v.sec[0], &a));
    /* A count that is not the bytes behind it. */
    for (int32_t n : { 0, -1, 1, 3, INT32_MAX }) {
        std::vector<uint8_t> one(v.sec[0].data, v.sec[0].data + v.sec[0].bytes);
        std::memcpy(one.data() + offsetof(SecDraws, n), &n, sizeof n);
        CmdSection s = v.sec[0];
        s.data = one.data();
        CHECK(!read_draws(s, &h, &data));
    }
    sec.back() ^= 1;
    CHECK_EQ(decode_cmd(sec.data(), w.bytes(), 3, &v), RAD_E_STATE);
}

/* A tree drafter's accepted paths: the build they were verified in, and how many of its rows. */
TEST(a_trees_accepted_paths_are_moved_from_a_record) {
    CmdWriter w;
    SecCompact c{};
    c.rows = -1;
    c.build = 77;
    w.compact(c);
    std::vector<uint8_t> sec((size_t)w.bytes());
    REQUIRE(w.encode(sec.data(), w.bytes(), kCmdPost, 5, 9, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), w.bytes(), 5, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)1);
    CHECK_EQ(std::string(sec_tag_name(v.sec[0].tag)), std::string("COMPACT"));
    SecCompact got{};
    REQUIRE(read_pod(v.sec[0], &got));
    CHECK_EQ(got.rows, -1);
    CHECK_EQ(got.build, (uint64_t)77);
}

/* A host-tier batch in two sections, and the look that follows it. */
TEST(a_host_tier_batch_carries_its_rows) {
    const int32_t rows[6] = { 9, 100, 101, 4, 102, 103 };
    CmdWriter w;
    SecTier t{};
    t.batch = 5;
    t.n_jobs = 2;
    t.n_blocks = 2;
    t.more = 1;
    w.tier(kSecTierCopy, t, rows);
    t.n_jobs = 1;
    t.more = 0;
    t.async = 1;
    w.tier(kSecTierRestore, t, rows + 3);
    SecTierWait p{ 7, kTierDrain, 0 };
    w.raw(kSecTierWait, &p, sizeof p);
    std::vector<uint8_t> sec((size_t)w.bytes());
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdPost, 3, -1, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), (int64_t)sec.size(), 3, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)3);
    std::vector<int32_t> got;
    REQUIRE(read_tier(v.sec[0], &t, &got));
    CHECK_EQ(t.batch, (uint64_t)5);
    CHECK_EQ(t.more, 1u);
    CHECK(got == std::vector<int32_t>(rows, rows + 6));
    REQUIRE(read_tier(v.sec[1], &t, &got));
    CHECK_EQ(t.async, 1u);
    CHECK(got == std::vector<int32_t>(rows + 3, rows + 6));
    REQUIRE(read_pod(v.sec[2], &p));
    CHECK_EQ(p.number, (uint64_t)7);
    CHECK_EQ(p.what, (uint32_t)kTierDrain);
    CHECK(!read_tier(v.sec[2], &t, &got));

    /* A count that does not fit the section's length is refused, a huge one included. */
    std::vector<uint8_t> body(v.sec[0].data, v.sec[0].data + v.sec[0].bytes);
    for (uint32_t n : { 1u, 3u, 0x55555555u, 0xffffffffu })
        for (size_t at : { offsetof(SecTier, n_jobs), offsetof(SecTier, n_blocks) }) {
            std::vector<uint8_t> bad = body;
            std::memcpy(bad.data() + at, &n, 4);
            CmdSection s = v.sec[0];
            s.data = bad.data();
            CHECK(!read_tier(s, &t, &got));
        }
}

/* What a staged pass copies, in blocks; an empty list is a step that copies nothing. */
TEST(a_saved_caches_slots_arrive_over_several_sections) {
    const int32_t slots[5] = { 4, -1, 9, 0, 2 };
    SecPrefixFile f{};
    f.number = 7;
    f.set = 0x1234567890abcdefull;
    f.load = 1;
    f.ents = 4;
    f.n = 3;
    f.more = 1;
    CmdWriter w;
    w.prefix_file(f, slots);
    f.n = 2;
    f.more = 0;
    w.prefix_file(f, slots + 3);
    std::vector<uint8_t> sec((size_t)w.bytes());
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdPost, 1, -1, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), (int64_t)sec.size(), 1, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)2);
    SecPrefixFile got{};
    std::vector<int32_t> all;
    REQUIRE(read_prefix_file(v.sec[0], &got, &all));
    CHECK_EQ(got.more, 1u);
    REQUIRE(read_prefix_file(v.sec[1], &got, &all));
    CHECK_EQ(got.number, 7ull);
    CHECK_EQ(got.set, f.set);
    CHECK_EQ(got.load, 1u);
    REQUIRE_EQ(all.size(), (size_t)5);
    CHECK_EQ(std::memcmp(all.data(), slots, sizeof slots), 0);

    /* Cut short, or fewer slots in all than it says are entries. */
    CmdSection s = v.sec[1];
    s.bytes -= 4;
    CHECK(!read_prefix_file(s, &got, &all));
    all.clear();
    CHECK(!read_prefix_file(v.sec[1], &got, &all));
}

TEST(a_stage_run_list_round_trips) {
    const SecStageRun runs[2] = { { 0, 0, 3, 2 }, { 2, 0, 0, 40 } };
    CmdWriter w;
    w.raw(kSecStageRuns, runs, sizeof runs);
    w.raw(kSecStageRuns, nullptr, 0);
    std::vector<uint8_t> sec((size_t)w.bytes());
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdPost, 3, -1, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), (int64_t)sec.size(), 3, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)2);
    std::vector<SecStageRun> got;
    REQUIRE(read_stage_runs(v.sec[0], &got));
    REQUIRE_EQ(got.size(), (size_t)2);
    CHECK_EQ(std::memcmp(got.data(), runs, sizeof runs), 0);
    std::vector<uint8_t> body(v.sec[0].data, v.sec[0].data + v.sec[0].bytes);
    REQUIRE(read_stage_runs(v.sec[1], &got));
    CHECK(got.empty());

    CmdSection s = v.sec[0];
    s.bytes -= 8;
    CHECK(!read_stage_runs(s, &got));
    for (const SecStageRun bad : { SecStageRun{ -1, 0, 0, 1 }, SecStageRun{ 0, 0, -1, 1 }, SecStageRun{ 0, 0, 0, 0 } }) {
        std::memcpy(body.data(), &bad, sizeof bad);
        s = v.sec[0];
        s.data = body.data();
        CHECK(!read_stage_runs(s, &got));
    }
}

TEST(an_encoder_pass_round_trips) {
    CHECK_EQ(sizeof(SecEncoder), (size_t)32);
    SecEncoder e{};
    e.step = 12;
    e.enc = 5;
    e.n_patch = 6000000000LL;
    e.n_seg = 77;
    e.max_seg = 1428;
    CmdWriter w;
    w.encoder(e);
    std::vector<uint8_t> sec(4096, 0xcd);
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdModel, 1, 12, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), w.bytes(), 1, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)1);
    CHECK_EQ(std::string(sec_tag_name(v.sec[0].tag)), std::string("ENCODER"));
    SecEncoder got{};
    REQUIRE(read_pod(v.sec[0], &got));
    CHECK_EQ(std::memcmp(&got, &e, sizeof e), 0);
}

TEST(an_adapter_to_load_round_trips) {
    CHECK_EQ(sizeof(SecLora), (size_t)24);
    CmdWriter w;
    w.lora(9, 0xfeedfacecafebeefull, 3, "C:/adapters/a b/\xc3\xa9");
    std::vector<uint8_t> sec(4096, 0xcd);
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdPost, 1, -1, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), w.bytes(), 1, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)1);
    CHECK_EQ(std::string(sec_tag_name(v.sec[0].tag)), std::string("LORA"));
    SecLora got{};
    std::string dir;
    REQUIRE(read_lora(v.sec[0], &got, &dir));
    CHECK_EQ(got.id, (uint64_t)9);
    CHECK_EQ(got.digest, 0xfeedfacecafebeefull);
    CHECK_EQ(got.slot, 3);
    CHECK_EQ(dir, std::string("C:/adapters/a b/\xc3\xa9"));
    CmdSection cut = v.sec[0];
    cut.bytes -= 1;
    CHECK(!read_lora(cut, &got, &dir));
    cut.bytes = 8;
    CHECK(!read_lora(cut, &got, &dir));
}

TEST(rows_and_the_rows_to_keep_round_trip) {
    CHECK_EQ(sizeof(SecRows), (size_t)40);
    CmdWriter w;
    SecRows r{};
    r.to = 3;
    r.arg = 2;
    r.at = 5000000000LL;
    r.bytes = 8388608;
    r.off = 64;
    r.sum = 0x123456789abcdefull;
    w.rows(r);
    w.keep(41, { { 0, 1 }, { 7, 300 } });
    std::vector<uint8_t> sec(4096, 0xcd);
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdPost, 9, 41, 0) > 0);
    CmdView v;
    REQUIRE_OK(decode_cmd(sec.data(), w.bytes(), 9, &v));
    REQUIRE_EQ(v.sec.size(), (size_t)2);
    CHECK_EQ(std::string(sec_tag_name(v.sec[0].tag)), std::string("ROWS"));
    CHECK_EQ(std::string(sec_tag_name(v.sec[1].tag)), std::string("KEEP"));
    SecRows got{};
    REQUIRE(read_pod(v.sec[0], &got));
    CHECK_EQ(std::memcmp(&got, &r, sizeof r), 0);
    int32_t step = 0;
    std::vector<SecRange> ranges;
    REQUIRE(read_keep(v.sec[1], &step, &ranges));
    CHECK_EQ(step, 41);
    REQUIRE_EQ(ranges.size(), (size_t)2);
    CHECK_EQ(ranges[1].first, 7);
    CHECK_EQ(ranges[1].count, 300);
    CHECK(!read_keep(v.sec[0], &step, &ranges));
    /* No range, a range of nothing, a negative row, a length that disagrees. */
    auto refused = [&](const std::vector<SecRange>& bad, int32_t claim) {
        CmdWriter x;
        x.keep(1, bad);
        REQUIRE(x.encode(sec.data(), (int64_t)sec.size(), kCmdPost, 1, 1, 0) > 0);
        REQUIRE_OK(decode_cmd(sec.data(), x.bytes(), 1, &v));
        std::vector<uint8_t> body(v.sec[0].data, v.sec[0].data + v.sec[0].bytes);
        std::memcpy(body.data() + 4, &claim, 4);
        CmdSection s = v.sec[0];
        s.data = body.data();
        CHECK(!read_keep(s, &step, &ranges));
    };
    refused({}, 0);
    refused({ { 4, 0 } }, 1);
    refused({ { -1, 2 } }, 1);
    refused({ { INT32_MAX, 2 } }, 1);
    refused({ { 1, 2 } }, 2);
}

/* Never interpret an earlier writer's packet with the new meaning. */
TEST(an_old_record_or_packet_is_refused) {
    CHECK_EQ(kWireVersion, (uint16_t)12);
    CmdWriter w;
    w.reset();
    w.kv_marks({ 42, 0, 0 });
    std::vector<uint8_t> sec((size_t)w.bytes());
    REQUIRE(w.encode(sec.data(), (int64_t)sec.size(), kCmdAll, 1, 3, 1) > 0);
    CmdView v;
    CHECK_OK(decode_cmd(sec.data(), (int64_t)sec.size(), 1, &v));
    CHECK_EQ(v.hdr.draft_pass, 1);
    CmdHdr h{};
    std::memcpy(&h, sec.data(), sizeof h);
    for (h.version = 1; h.version < kWireVersion; ++h.version) {
        std::memcpy(sec.data(), &h, sizeof h);
        CHECK_EQ(decode_cmd(sec.data(), (int64_t)sec.size(), 1, &v), RAD_E_STATE);
    }

    SampHdr g{};
    g.magic = kSampMagic;
    g.seq = 1;
    g.greedy = 1;
    g.n_seq = 2;
    g.checksum = fnv1a(nullptr, 0);
    std::vector<uint8_t> pk(sizeof g);
    SampHdr out{};
    for (g.version = 1; g.version < kWireVersion; ++g.version) {
        std::memcpy(pk.data(), &g, sizeof g);
        CHECK_EQ(check_samp(pk.data(), (int64_t)pk.size(), 1, &out), RAD_E_STATE);
    }
    g.version = kWireVersion;
    std::memcpy(pk.data(), &g, sizeof g);
    CHECK_OK(check_samp(pk.data(), (int64_t)pk.size(), 1, &out));
    CHECK_EQ((int)out.greedy, 1);
    CHECK_EQ(out.n_seq, 2);
    /* A drafter pass's greedy build has no bound states; a topology comes only with them. */
    auto coupled = [&](int greedy, int flags) {
        g.greedy = (uint8_t)greedy;
        g.coupled = (uint8_t)flags;
        std::memcpy(pk.data(), &g, sizeof g);
        return check_samp(pk.data(), (int64_t)pk.size(), 1, &out);
    };
    CHECK_EQ(coupled(1, kCoupledStates), RAD_E_STATE);
    CHECK_OK(coupled(0, 0));
    CHECK_OK(coupled(0, kCoupledStates));
    CHECK_OK(coupled(0, kCoupledStates | kCoupledTree));
    CHECK_EQ(coupled(0, kCoupledTree), RAD_E_STATE);
    CHECK_EQ(coupled(0, 4), RAD_E_STATE);
}

RAD_TEST_MAIN()
