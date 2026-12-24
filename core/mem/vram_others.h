/* vram_others.h -- Brilliance: the VRAM other processes hold on the cards an engine serves from.
 *
 * THE CASE (2026-11-22). A desktop app with its GPU set to an R9700 (T3 Code, an Electron app, held
 * about 720 MiB on bus 32) took about 256 MiB more of that card while a four-card Flash-Next server
 * loaded. The budget had counted what the app held when it read the card (`already held`,
 * vram_budget.h), so the plan fitted; the growth came out of the --gpu-headroom-mib, the card
 * settled at 7 MiB free, and the start failed later on an allocation ("step batch staging: could
 * not reserve 12.43 MiB") that named nobody.
 *
 * WHAT IS DONE ABOUT IT (core/engine_bringup.cpp):
 *   - at the budget read (Engine::plan), every other process's use of each serving card is read
 *     and reported by name, pid and MiB, so the log says who shares the card;
 *   - at the settle check after every allocation, a card short of its first-launch allowance is
 *     read again. When other processes' growth since the budget read is what made it short (the
 *     card would not be short without it), the start stops there, naming each process that grew,
 *     instead of failing later on an out-of-memory error. A shortfall the others did not cause
 *     keeps the earlier warning.
 *
 * A holding at the budget read is not refused: the plan counted it, and two engines on one set of
 * cards (upstream's docs/GUIDE.md through 2.4.0, section 8) are a supported layout in which the second starts beside the
 * first's pools. Only what is taken after the reading can break a fitted plan, and the headroom is
 * the room the plan leaves for it.
 *
 * The reading is Windows' (os::gpu_vram_holders, win/os/gpu_win32.cpp: the graphics kernel's
 * per-process "Dedicated Usage" counters, readable without admin rights). Elsewhere it is not read,
 * and nothing here changes what the engine does. This file is the portable part: the text and the
 * decision, tested on the host (tests/vram_others_test.cpp). */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

/* One other process's use of one card's own memory. */
struct VramHolder {
    uint32_t    pid = 0;
    std::string name;        /* the executable's file name, or "" when it could not be read */
    int64_t     bytes = 0;
};

/* Every other process's use of each card, in the order the cards were asked for. `known` is false
 * where it could not be read (no reading on this platform, an adapter the kernel does not report,
 * a counter that did not answer): unknown is not "none". */
struct VramHolders {
    bool                    known = false;
    std::vector<VramHolder> procs;
    /* This process's own use of the card, from the same counters at the same moment (0 where it
     * holds nothing there, or where `known` is false). Only vram_held_call reads it. */
    int64_t                 self = 0;
    int64_t                 adapter = -1;  /* same-sample physical use, unknown if unavailable */
};

/* The cards' readings: Windows' counters (os::gpu_vram_holders), one per PCI address in `bdfs` (the
 * engine's spelling, dev_pci_address); every entry unknown elsewhere or for an empty address. */
std::vector<VramHolders> read_vram_holders(const std::vector<std::string>& bdfs);

/* With a card capacity return the placement charge. Without it report raw attribution. */
int64_t vram_holders_total(const VramHolders& h, int64_t capacity = 0);

/* "T3 Code (Nightly).exe (pid 19340) 704.00 MiB, red-linkhold.exe (pid 4242) 16.00 MiB": largest
 * first, at most `most` named, the rest as "and N more (X)". "none" for an empty known reading,
 * "unknown" for an unknown one. */
std::string vram_holders_text(const VramHolders& h, size_t most = 6);

/* THE CASE (Brilliance, issue #22, 2026-12-13). An RX 9070 XT that drives the display (iGPU off):
 * Windows' counters had dwm.exe, firefox.exe, explorer.exe and others holding 1.73 GiB of it, yet
 * capacity minus HIP's free reading, the budget's `already held`, came to 1.01 GiB: the same as on
 * the tester's other card, which nobody else used. The free reading had not seen the other
 * processes. The budget planned 14.43 GiB claimable with an 11.75 GiB cache, the 96 MiB headroom
 * could not absorb the 1.73 GiB, and the cache's backing failed at startup ("out of memory").
 * On the R9700 of 11-22 (the top of this file) the reading did include the 720 MiB app.
 *
 * What the budget counts as `already held` on one card, given the free reading and Windows' counters:
 *
 *   measured  capacity - free: what the free reading accounts for.
 *   own       this process's use, from the counters (VramHolders::self).
 *   others    process charges, bounded by adapter use less self plus counter slack where
 *             available. Shared surfaces can be charged to many processes (#30).
 *
 * measured also holds a driver reserve no counter attributes to any process: on an idle R9700 the
 * free reading accounted for 1.04 GiB while the counters had this process at 183 MiB and the whole
 * adapter at 0 (disp22's F check, 2026-12-13). So measured = reserve + own when the reading leaves
 * the others out, and reserve + own + others when it includes them.
 *
 * Included, measured is at least own + others, always. So when own + others exceeds measured by
 * more than kVramHiddenSlack (the counters' and the reading's noise), the reading cannot have
 * included them, and everything they hold is `hidden`: counted on top of measured. (Counting only
 * own + others - measured, max(measured, own + others), would leave out the reserve's worth of
 * them: about 0.86 GiB of #22's 1.73.) Nothing is counted twice: a reading that includes them never
 * gets there. The limit: others smaller than measured - own (about the reserve) cannot be told
 * apart by size; on a card where dwm.exe holds memory (it drives a display: #22's case, and on the test
 * machine dwm holds memory on the iGPU alone) they are all counted anyway. Elsewhere they are not added,
 * and the --gpu-headroom-mib, the settle check and the out-of-memory hint cover what is left.
 * With no other process on the card, or no counters (not Windows, an adapter the kernel does not
 * report), nothing changes. `why` says which figure was used and why, for the startup log. */
constexpr int64_t kVramHiddenSlack = 64ll << 20;
struct VramHeldCall {
    int64_t     measured = 0;   /* capacity - free */
    int64_t     own = 0;        /* this process, Windows' counters */
    int64_t     others = 0;     /* every other process, Windows' counters */
    int64_t     hidden = 0;     /* what the budget adds to measured: all of `others` when the reading
                                 * left them out, 0 when it saw them (or could have) */
    std::string why;            /* "" when the counters are unknown */
};
VramHeldCall vram_held_call(int64_t capacity, int64_t free, const VramHolders& h);

/* The first process of a launch that began as the one-process server and went on as one process per card
 * (ppc/auto.h, OneCheck) keeps its GPU runtime, and that holds some of each card until it exits. It is one
 * of vram_held_call's `others`, and too small for the sizes above to say whether the free reading had it.
 * So that process hands on both figures, and the rank's plan makes sure of them:
 *   held   what it still has on the card, per Windows' counters;
 *   base   what else its own free reading accounted for (the driver's reserve, other programs). */
struct StayedCard {
    std::string bdf;
    int64_t     held = 0, base = 0;
};
/* "0000:03:00.0=191889408/922746880;...", and back; an entry that does not read is left out. */
std::string stayed_text(const std::vector<StayedCard>& cards);
std::vector<StayedCard> stayed_parse(const std::string& text);
/* What the rank's budget adds for it: nothing when the counters' figure was counted or the free reading
 * grew by at least half of `held` since, else all of `held`. */
int64_t stayed_unseen(const StayedCard& c, const VramHeldCall& now);

/* Brilliance #29: RAD_E_NOMEM also covers host admission, pins and staging.
 * Ordinary status returns (including RAD_TRY) carry no evidence of a VRAM shortage.
 * Only the operation which ran out of card memory can supply that evidence. */
struct StartupStatus {
    int code;
    bool vram_shortfall;
    StartupStatus(int status, bool shortfall = false) : code(status), vram_shortfall(shortfall) {}
};

/* A start that ran out of VRAM on cards other processes hold memory on: one line naming them per
 * card and what to do (close them, move their graphics preference, or ask for a smaller cache with
 * --max-num-seqs or --max-model-len). "" when no serving card is known to hold any. */
std::string vram_others_nomem_hint(StartupStatus status, const std::vector<int>& cards,
                                   const std::vector<std::string>& bdfs,
                                   const std::vector<VramHolders>& h);

/* A host memory refusal (place/host_admit.h: host RAM, commit or the pin limit) on cards other processes
 * hold VRAM on. A tester's four-card start (2026-12-19) stopped on one rank with "host memory check
 * [commit]: ... room for pins: 0.00 GiB" while two desktop applications held 1.46 GiB of that rank's
 * card; closed, the start loaded. That check adds up host memory, not VRAM, so the holders are not a
 * figure in it: the note names them as context per card (process sum and names, as the startup report
 * reads them), says so, and gives what to do. "" when no serving card is known to hold any. */
std::string vram_others_host_note(const std::vector<int>& cards, const std::vector<std::string>& bdfs,
                                  const std::vector<VramHolders>& h);

/* One process's growth between two readings of a card: its use now, and how much more than at the
 * first reading (a process absent then grew by all of its use). */
struct VramGrowth {
    VramHolder now;
    int64_t    grew = 0;
};
/* The processes that hold more now than then, largest growth first. Empty when either reading is
 * unknown: growth cannot be told from an unknown reading. */
std::vector<VramGrowth> vram_holders_grown(const VramHolders& then, const VramHolders& now);
int64_t vram_growth_total(const std::vector<VramGrowth>& g);

/* The settle check's call for one card (engine_bringup.cpp). `room` is what the card has left for
 * first launches (free less what is kept for later); `allowance` the engine's own need for them;
 * `taken` what went missing after the budget read the card (what the budget kept, less what is
 * free now); `need_head_mib` the --gpu-headroom-mib that would have kept the card whole. Refuses
 * when the card is short (room < allowance) and other processes' growth since the budget read is at
 * least half of `taken`: they, not an allocation the budget does not count, are the main cause.
 * (Not "short without them": on 11-22 the card would have had its allowance to within a fraction of
 * a MiB, and the readings are not that exact.) The message names the card, each process that grew,
 * and what to do. No refusal leaves the message empty.
 *
 * `per_card`: the start serves on more than one card, so the advice names this card's own reserve
 * (memory.card-headroom-mib, {card: need_head_mib}) rather than raising --gpu-headroom-mib on every
 * card, which the plan would charge to every rank (Brilliance, issue #1). */
struct VramSettleVerdict {
    bool        refuse = false;
    int64_t     grew = 0;      /* the other processes' growth on this card, whatever the verdict */
    std::string message;
};
VramSettleVerdict vram_settle_verdict(int card, const std::string& bdf, int64_t room, int64_t allowance,
                                      int64_t taken, int64_t need_head_mib, const VramHolders& at_read,
                                      const VramHolders& now, bool per_card = false);

/* The budget read's report line for the serving cards (one entry a card, in rank order, with its
 * device index and address), or "" when no card's reading is known. `headroom_mib` is each card's
 * reserve in the same order (vram_budget_headroom_mib); a card whose reserve memory.card-headroom-mib
 * sets is flagged in `named`. With several cards and one of them held by others, the line names
 * memory.card-headroom-mib as the way to give that card alone more room. */
std::string vram_holders_report(const std::vector<int>& cards, const std::vector<std::string>& bdfs,
                                const std::vector<VramHolders>& h, const std::vector<int64_t>& headroom_mib,
                                const std::vector<bool>& named = {});

}  // namespace rad
