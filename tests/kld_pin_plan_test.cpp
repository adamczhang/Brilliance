/* kld_pin_plan_test.cpp -- Brilliance: KL mode's pins in the load's pin plan (engine_priv.h).
 *
 * 2026-12-06: an ERNIE-5.5 --kld-record run on four R9700s (one process, a 21.92 GiB pin cap for the
 * tables and pools) placed the token embedding in pinned host memory by default, its 1.54 GiB logits
 * buffer came on top uncounted, and the load had 1.38 GiB of the cap left for its staging: "no 64.00
 * MiB pinned staging window", exit 70. A serving load of the same profile, the embedding on the card,
 * had 2.46 GiB left and loaded. */
#include "rad_test.h"
#include "engine_priv.h"

using rad::kld_keeps_embedding_on_card;
using rad::kld_logits_pin_bytes;

TEST(kld_logits_pin_counts_every_rows_whole_vocabulary_once_and_nothing_outside_kl_mode) {
    const int64_t GiB = (int64_t)1 << 30;
    /* ERNIE-5.5: 201,216 tokens, --max-num-batched-tokens 2048: 1.54 GiB in all, whether the
     * ranks split the vocabulary (four 50,304-column shards) or one rank holds it whole. */
    const int64_t b = kld_logits_pin_bytes(true, 2048, 201216);
    CHECK_EQ(b, (int64_t)2048 * 201216 * 4);
    CHECK(b > GiB + GiB / 2 && b < GiB + GiB * 6 / 10);
    CHECK_EQ(kld_logits_pin_bytes(false, 2048, 201216), (int64_t)0);
    CHECK_EQ(kld_logits_pin_bytes(true, 0, 201216), (int64_t)0);
    CHECK_EQ(kld_logits_pin_bytes(true, 2048, 0), (int64_t)0);

    /* The incident's plan, counted: pools 18.00 GiB + embedding 1.54 + arenas 0.46 + logits 1.54
     * against the 22.92 GiB the process may pin leaves 1.38 GiB, under the 2.46 GiB a serving load
     * had; with the embedding on the card, 2.92 GiB. */
    const double cap = 22.92, pools = 18.00, emb = 1.54, arenas = 0.46;
    const double logits = (double)b / (double)GiB;
    CHECK(cap - (pools + emb + arenas + logits) < 1.40);
    CHECK(cap - (pools + arenas + logits) > 2.46);
}

TEST(kl_mode_keeps_a_default_embedding_on_the_card_and_a_named_placement_as_named) {
    CHECK(kld_keeps_embedding_on_card(true, false));     /* KL mode, the default: on the card */
    CHECK(!kld_keeps_embedding_on_card(true, true));     /* KL mode, named in the profile: kept */
    CHECK(!kld_keeps_embedding_on_card(false, false));   /* serving: the default rule decides */
    CHECK(!kld_keeps_embedding_on_card(false, true));
}

RAD_TEST_MAIN()
