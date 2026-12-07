/* shard_auto_test.cpp -- load-time --shard-trunk / --shard-attn auto trade tests. */
#include "rad_test.h"
#include "engine_priv.h"

using rad::ShardDecision;
using rad::eval_shard_decision;

TEST(shard_auto_allows_p2p_with_speculation_when_weight_reads_win) {
    /* ERNIE-5.5 TP2-scale trunk weights (~1.42 GB saved across 2 ranks -> ~710 MB per rank,
     * 42 collectives * 8192 B = 344064 B). Over P2P (40 GB/s, 4 us/hop) with n_spec=7 (8 rows),
     * saved (~1.68 ms) easily beats P2P verify cost (~0.24 ms). */
    const int64_t bytes = 1420000000LL;
    const int64_t ar_bytes = 42LL * 4096LL * 2LL;
    const int32_t ar_hops = 42;
    const int64_t mem_bw = 423LL * 1000000000LL;

    const ShardDecision p2p_spec = eval_shard_decision(
        "--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", true, 7);
    CHECK_EQ(p2p_spec.on, 1);

    /* Without P2P (pinned host memory), a drafter still keeps auto off. */
    const ShardDecision host_spec = eval_shard_decision(
        "--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", false, 7);
    CHECK_EQ(host_spec.on, 0);

    /* Without a drafter, pinned host memory still trades saved vs cost normally. */
    const ShardDecision host_nospec = eval_shard_decision(
        "--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", false, 0);
    CHECK_EQ(host_nospec.on, 1);
}

TEST(shard_auto_p2p_scales_verify_cost_by_speculative_rows_and_honors_overrides) {
    /* Weight saving (200 us) beats P2P single-row cost (~176.6 us) at n_spec=0, but loses at
     * n_spec=7 (8 verify rows push P2P cost to ~236.8 us). */
    const int64_t bytes = 169200000LL; /* /2 / 423 GB/s = 200 us */
    const int64_t ar_bytes = 42LL * 8192LL;
    const int32_t ar_hops = 42;
    const int64_t mem_bw = 423LL * 1000000000LL;

    const ShardDecision p2p_0 = eval_shard_decision(
        "--shard-attn", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", true, 0);
    CHECK_EQ(p2p_0.on, 1);

    const ShardDecision p2p_7 = eval_shard_decision(
        "--shard-attn", 1, 2, 0, bytes, ar_bytes, ar_hops, mem_bw, "measured by a copy", true, 7);
    CHECK_EQ(p2p_7.on, 0);

    /* Explicit overrides and capability guards. */
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, 1, bytes, ar_bytes, ar_hops, mem_bw, "m", false, 7).on, 1);
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, -1, bytes, ar_bytes, ar_hops, mem_bw, "m", true, 0).on, 0);
    CHECK_EQ(eval_shard_decision("--shard-attn", 0, 2, 1, bytes, ar_bytes, ar_hops, mem_bw, "m", true, 0).on, 0);
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 1, 1, bytes, ar_bytes, ar_hops, mem_bw, "m", true, 0).on, 0);
}

/* ppcdraft-041: under process-per-card each rank measures only its own card. Two ranks whose copies
 * read different bandwidths can weigh the trade to different answers (and so declare different
 * programs); the engine folds the job's slowest figure (ppc_agree_min "plan.shard_bw") before the
 * trade, so every rank weighs the same input and reaches the same answer, and agree_equal
 * ("plan.shard") refuses the start if they still differ. With a drafter over pinned host memory the
 * veto decides, whatever the bandwidth. */
TEST(shard_auto_ranks_weigh_the_jobs_slowest_card) {
    const int64_t bytes = 169200000LL;          /* /2 / 423 GB/s = 200 us saved */
    const int64_t ar_bytes = 42LL * 8192LL;
    const int32_t ar_hops = 42;                 /* 42 * 29 us over host memory: 1.27 ms */
    const int64_t fast = 423LL * 1000000000LL, slow = 50LL * 1000000000LL;
    const ShardDecision a = eval_shard_decision("--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops,
                                                fast, "measured by a copy", false, 0);
    const ShardDecision b = eval_shard_decision("--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops,
                                                slow, "measured by a copy", false, 0);
    /* 200 us saved at 423 GB/s does not beat 1.27 ms; at 50 GB/s the same bytes save 1.69 ms,
     * which does: the ranks would disagree on their own figures. */
    CHECK_EQ(a.on, 0);
    CHECK_EQ(b.on, 1);
    const int64_t job = fast < slow ? fast : slow;
    const ShardDecision a2 = eval_shard_decision("--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops,
                                                 job, "the job's slowest card", false, 0);
    const ShardDecision b2 = eval_shard_decision("--shard-trunk", 1, 2, 0, bytes, ar_bytes, ar_hops,
                                                 job, "the job's slowest card", false, 0);
    CHECK_EQ(a2.on, b2.on);
    CHECK(a2.why == b2.why);
    /* Drafting over pinned host memory: off at any bandwidth (the veto). */
    for (const int64_t bw : { fast, slow })
        CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, 0, bytes, ar_bytes, ar_hops, bw,
                                     "measured by a copy", false, 7).on, 0);
}

TEST(shard_auto_under_deterministic_ignores_the_drafter) {
    /* Brilliance: ERNIE-5.5 at four cards over pinned host memory (2026-12-06). Without a drafter
     * the trade turns the shard on; with DSpark (7) the drafter veto turned it off, and the trunk
     * summed in another order, so greedy text differed from drafting off. Under --deterministic
     * the drafter changes nothing: the same choice as without one, with one row. */
    const int64_t bytes = 1420000000LL;
    const int64_t ar_bytes = 42LL * 4096LL * 2LL;
    const int32_t ar_hops = 42;
    const int64_t mem_bw = 423LL * 1000000000LL;
    const ShardDecision plain = eval_shard_decision(
        "--shard-trunk", 1, 4, 0, bytes, ar_bytes, ar_hops, mem_bw, "m", false, 0, true);
    const ShardDecision spec = eval_shard_decision(
        "--shard-trunk", 1, 4, 0, bytes, ar_bytes, ar_hops, mem_bw, "m", false, 7, true);
    const ShardDecision spec_free = eval_shard_decision(
        "--shard-trunk", 1, 4, 0, bytes, ar_bytes, ar_hops, mem_bw, "m", false, 7, false);
    CHECK_EQ(plain.on, 1);
    CHECK_EQ(spec.on, plain.on);
    CHECK_EQ(spec_free.on, 0);    /* without --deterministic the drafter veto stands */
    CHECK(spec.why.find("--deterministic") != std::string::npos);

    /* A trade the shard loses stays off with and without a drafter, and over peer access a
     * drafter's verify rows no longer weigh in under --deterministic. */
    const int64_t small = 10000000LL;
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 4, 0, small, ar_bytes, ar_hops, mem_bw, "m", false, 7, true).on,
             eval_shard_decision("--shard-attn", 1, 4, 0, small, ar_bytes, ar_hops, mem_bw, "m", false, 0, true).on);
    const int64_t p2p_bytes = 169200000LL;
    const int64_t p2p_ar = 42LL * 8192LL;
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, 0, p2p_bytes, p2p_ar, ar_hops, mem_bw, "m", true, 7, true).on, 1);
    CHECK_EQ(eval_shard_decision("--shard-attn", 1, 2, 0, p2p_bytes, p2p_ar, ar_hops, mem_bw, "m", true, 7, false).on, 0);
    /* Explicit settings still win. */
    CHECK_EQ(eval_shard_decision("--shard-trunk", 1, 4, -1, bytes, ar_bytes, ar_hops, mem_bw, "m", false, 7, true).on, 0);
    CHECK_EQ(eval_shard_decision("--shard-trunk", 1, 4, 1, small, ar_bytes, ar_hops, mem_bw, "m", false, 7, true).on, 1);
}

RAD_TEST_MAIN()
