/* vram_others.cpp -- Brilliance: the VRAM other processes hold on the serving cards (vram_others.h). */
#include "mem/vram_others.h"

#include "rad_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>

#if defined(_WIN32)
#include "os/os.h"   /* os::gpu_vram_holders (win/os/gpu_win32.cpp) */
#endif

namespace rad {

std::vector<VramHolders> read_vram_holders(const std::vector<std::string>& bdfs) {
    std::vector<VramHolders> out(bdfs.size());
#if defined(_WIN32)
    std::vector<std::string> ask;
    for (const std::string& b : bdfs)
        if (!b.empty()) ask.push_back(b);
    if (ask.empty()) return out;
    const std::vector<os::GpuHolders> got = os::gpu_vram_holders(ask);
    for (size_t i = 0; i < bdfs.size(); ++i)
        for (const os::GpuHolders& g : got)
            if (!bdfs[i].empty() && g.bdf == bdfs[i] && g.known) {
                out[i].known = true;
                out[i].adapter = g.adapter_bytes;
                out[i].self = std::max<int64_t>(g.self_bytes, 0);
                for (const os::GpuProcVram& p : g.procs)
                    out[i].procs.push_back(VramHolder{ p.pid, p.name, p.bytes });
            }
#endif
    return out;
}

static bool usable_adapter(const VramHolders& h, int64_t capacity) {
    return h.known && h.self >= 0 && h.adapter > h.self && h.adapter <= capacity;
}

int64_t vram_holders_total(const VramHolders& h, int64_t capacity) {
    int64_t t = 0;
    for (const VramHolder& p : h.procs) {
        if (p.bytes > INT64_MAX - t) return INT64_MAX;
        t += std::max<int64_t>(p.bytes, 0);
    }
    /* The adapter counts a shared allocation once. Preserve the driver reserve and #22's
     * display rule. A missing, zero, ambiguous or inconsistent adapter sample cannot relax it. */
    if (usable_adapter(h, capacity)) {
        const int64_t other = h.adapter - h.self;
        if (t - other > kVramHiddenSlack) return other + kVramHiddenSlack;
    }
    return t;
}

static std::string who(const VramHolder& p) {
    return fmt("%s (pid %u)", p.name.empty() ? "a process" : p.name.c_str(), (unsigned)p.pid);
}

std::string vram_holders_text(const VramHolders& h, size_t most) {
    if (!h.known) return "unknown";
    std::vector<VramHolder> v;
    for (const VramHolder& p : h.procs)
        if (p.bytes > 0) v.push_back(p);
    if (v.empty()) return "none";
    std::stable_sort(v.begin(), v.end(),
                     [](const VramHolder& a, const VramHolder& b) { return a.bytes > b.bytes; });
    std::string s;
    int64_t rest = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i < most) {
            if (!s.empty()) s += ", ";
            s += who(v[i]) + " " + humanb(v[i].bytes);
        } else {
            rest += v[i].bytes;
        }
    }
    if (v.size() > most)
        s += fmt(", and %zu more (%s)", v.size() - most, humanb(rest).c_str());
    if (h.adapter > 0)
        s += fmt(" (per-process attribution may overlap; adapter total %s including this process)",
                 humanb(h.adapter).c_str());
    return s;
}

std::vector<VramGrowth> vram_holders_grown(const VramHolders& then, const VramHolders& now) {
    std::vector<VramGrowth> g;
    if (!then.known || !now.known) return g;
    std::map<uint32_t, int64_t> before;
    for (const VramHolder& p : then.procs) before[p.pid] += std::max<int64_t>(p.bytes, 0);
    for (const VramHolder& p : now.procs) {
        const auto it = before.find(p.pid);
        const int64_t d = p.bytes - (it == before.end() ? 0 : it->second);
        if (d > 0) g.push_back(VramGrowth{ p, d });
    }
    std::stable_sort(g.begin(), g.end(), [](const VramGrowth& a, const VramGrowth& b) { return a.grew > b.grew; });
    return g;
}

/* The Desktop Window Manager holds memory only on an adapter that drives a display (on the test machine the
 * iGPU's 293 MiB, and 0 on every R9700: measured 2026-12-13). */
static const VramHolder* display_compositor(const VramHolders& h) {
    for (const VramHolder& p : h.procs) {
        if (p.bytes <= 0 || p.name.size() != 7) continue;
        std::string n = p.name;
        for (char& ch : n) ch = (char)std::tolower((unsigned char)ch);
        if (n == "dwm.exe") return &p;
    }
    return nullptr;
}

VramHeldCall vram_held_call(int64_t capacity, int64_t free, const VramHolders& h) {
    VramHeldCall c;
    c.measured = std::max<int64_t>(capacity - free, 0);
    if (!h.known || capacity <= 0) return c;
    c.own = std::max<int64_t>(h.self, 0);
    c.others = vram_holders_total(h, capacity);
    if (c.others <= 0) {
        c.why = fmt("%s measured (this process %s per Windows' counters); no other process holds "
                    "any of it", humanb(c.measured).c_str(), humanb(c.own).c_str());
        return c;
    }
    const int64_t gap = std::min(c.own, INT64_MAX - c.others) + c.others - c.measured;
    const int64_t counted = std::min(c.measured, INT64_MAX - c.others) + c.others;
    const VramHolder* dwm = display_compositor(h);
    if (gap <= kVramHiddenSlack && dwm) {
        /* Under the reserve the sizes cannot tell, but a card that drives the display is #22's
         * case, whose free reading left every other process out. */
        c.hidden = c.others;
        c.why = fmt("%s counted: the card drives a display (dwm.exe holds %s of it), and a display "
                    "card's free reading leaves other processes out, so the %s they hold per "
                    "Windows' counters is counted on top of the %s it accounts for",
                    humanb(counted).c_str(), humanb(dwm->bytes).c_str(),
                    humanb(c.others).c_str(), humanb(c.measured).c_str());
    } else if (gap <= kVramHiddenSlack) {
        c.why = fmt("%s measured, which already covers the %s other processes hold (this process "
                    "%s + others %s per Windows' counters is not more than the free reading "
                    "accounts for)", humanb(c.measured).c_str(), humanb(c.others).c_str(),
                    humanb(c.own).c_str(), humanb(c.others).c_str());
    } else {
        c.hidden = c.others;
        c.why = fmt("%s counted: the free reading accounts for %s, but Windows' counters have this "
                    "process at %s and other processes at %s, more than that, so the reading left them "
                    "out and the %s they hold is counted on top",
                    humanb(counted).c_str(), humanb(c.measured).c_str(), humanb(c.own).c_str(),
                    humanb(c.others).c_str(), humanb(c.hidden).c_str());
    }
    if (!usable_adapter(h, capacity)) {
        c.why += ". No usable same-sample adapter total was available to bound the process sum";
        return c;
    }
    const int64_t raw = vram_holders_total(h);
    if (raw > c.others) {
        c.why += fmt(". Shared allocations can overlap. The process sum of %s is capped at %s "
                     "(adapter %s minus this process %s plus %s sampling allowance)",
                     humanb(raw).c_str(), humanb(c.others).c_str(), humanb(h.adapter).c_str(),
                     humanb(c.own).c_str(), humanb(kVramHiddenSlack).c_str());
    }
    return c;
}

std::string stayed_text(const std::vector<StayedCard>& cards) {
    std::string s;
    for (const StayedCard& c : cards)
        s += (s.empty() ? "" : ";") + c.bdf + "=" + std::to_string(c.held) + "/" + std::to_string(c.base);
    return s;
}

std::vector<StayedCard> stayed_parse(const std::string& text) {
    std::vector<StayedCard> out;
    for (size_t at = 0; at < text.size();) {
        const size_t end = std::min(text.find(';', at), text.size());
        const std::string one = text.substr(at, end - at);
        const size_t eq = one.find('=');
        StayedCard c;
        long long held = 0, base = 0;
        char tail = 0;
        if (eq != std::string::npos && eq > 0 &&
            std::sscanf(one.c_str() + eq + 1, "%lld/%lld%c", &held, &base, &tail) == 2 && held >= 0 && base >= 0) {
            c.bdf = one.substr(0, eq);
            c.held = held;
            c.base = base;
            out.push_back(std::move(c));
        }
        at = end + 1;
    }
    return out;
}

int64_t stayed_unseen(const StayedCard& c, const VramHeldCall& now) {
    if (c.held <= 0 || now.hidden > 0) return 0;
    return now.measured - now.own - c.base >= c.held / 2 ? 0 : c.held;
}

std::string vram_others_nomem_hint(StartupStatus status, const std::vector<int>& cards,
                                   const std::vector<std::string>& bdfs,
                                   const std::vector<VramHolders>& h) {
    if (status.code != RAD_E_NOMEM || !status.vram_shortfall) return {};
    std::string s;
    for (size_t i = 0; i < h.size(); ++i) {
        const int64_t t = h[i].known ? vram_holders_total(h[i]) : 0;
        if (t <= 0) continue;
        if (!s.empty()) s += "; ";
        s += fmt("card %d", i < cards.size() ? cards[i] : (int)i);
        if (i < bdfs.size() && !bdfs[i].empty()) s += " (" + bdfs[i] + ")";
        s += fmt(" %s%s: %s", h[i].adapter > 0 ? "process sum " : "",
                 humanb(t).c_str(), vram_holders_text(h[i]).c_str());
    }
    if (s.empty()) return "";
    return "out of VRAM with other processes holding some of it: " + s +
           ". Close the applications you can, or set their graphics preference to another GPU "
           "(Windows Settings > System > Display > Graphics), and start again; or ask for a smaller "
           "KV cache with a lower --max-num-seqs (fewer full-length sequences at once) or "
           "--max-model-len";
}

std::string vram_others_host_note(const std::vector<int>& cards, const std::vector<std::string>& bdfs,
                                  const std::vector<VramHolders>& h) {
    std::string s;
    for (size_t i = 0; i < h.size(); ++i) {
        const int64_t t = h[i].known ? vram_holders_total(h[i]) : 0;
        if (t <= 0) continue;
        if (!s.empty()) s += "; ";
        s += fmt("card %d", i < cards.size() ? cards[i] : (int)i);
        if (i < bdfs.size() && !bdfs[i].empty()) s += " (" + bdfs[i] + ")";
        s += fmt(" %s: %s", humanb(t).c_str(), vram_holders_text(h[i]).c_str());
    }
    if (s.empty()) return "";
    /* The card is named by address as well as number: a process-per-card rank numbers its one card
     * itself, which need not be the profile's number for it, so the advice keeps {CARD: MiB}. */
    return "Other programs hold VRAM on this start's cards, per Windows' counters: " + s +
           ". This check counts host memory, not VRAM, so they are context, not a figure in it; VRAM "
           "they hold can leave fewer experts on the card and more in host memory. Close the "
           "applications you can, or set their graphics preference to another GPU (Windows Settings > "
           "System > Display > Graphics), and start again. If they stay open, memory.card-headroom-mib, "
           "{CARD: MiB}, keeps VRAM free for them on one card, and gpu-headroom-mib on every card.";
}

int64_t vram_growth_total(const std::vector<VramGrowth>& g) {
    int64_t t = 0;
    for (const VramGrowth& x : g) t += x.grew;
    return t;
}

VramSettleVerdict vram_settle_verdict(int card, const std::string& bdf, int64_t room, int64_t allowance,
                                      int64_t taken, int64_t need_head_mib, const VramHolders& at_read,
                                      const VramHolders& now, bool per_card) {
    VramSettleVerdict v;
    const std::vector<VramGrowth> g = vram_holders_grown(at_read, now);
    v.grew = vram_growth_total(g);
    /* Short, and mostly because of them: their growth is at least half of what went missing after
     * the budget read. A shortfall they did not cause (a driver or plugin allocation the budget
     * does not count) is not theirs to be named for, and keeps the settle check's warning. */
    if (room >= allowance || v.grew <= 0 || 2 * v.grew < taken) return v;
    v.refuse = true;
    std::string names;
    for (const VramGrowth& x : g) {
        if (!names.empty()) names += ", ";
        names += fmt("%s holds %s now, %s more", who(x.now).c_str(), humanb(x.now.bytes).c_str(),
                     humanb(x.grew).c_str());
    }
    // Positive per-PID deltas are evidence for the existing shortfall guard. They
    // cannot measure unique growth across samples with changing shared surfaces.
    v.message = fmt(
        "card %d%s: increases in other processes' VRAM charges total %s since the budget read the card. "
        "These charges can overlap. The card has %s for a kernel's first launch to load its code object "
        "and size its scratch in -- under the %s this engine needs: %s. Startup stops here rather than fail on a later "
        "allocation. Close %s, or set %s graphics preference to another GPU (Windows Settings > "
        "System > Display > Graphics) and restart %s; or %s",
        card, bdf.empty() ? "" : fmt(" (%s)", bdf.c_str()).c_str(), humanb(v.grew).c_str(),
        humanb(std::max<int64_t>(room, 0)).c_str(), humanb(allowance).c_str(), names.c_str(),
        g.size() == 1 ? "it" : "them", g.size() == 1 ? "its" : "their", g.size() == 1 ? "it" : "them",
        per_card
            ? fmt("set memory.card-headroom-mib to {%d: %lld} to leave other processes that much more "
                  "room on this card alone, while the other cards keep theirs", card,
                  (long long)need_head_mib).c_str()
            : fmt("set --gpu-headroom-mib to at least %lld to leave other processes that much more "
                  "room", (long long)need_head_mib).c_str());
    return v;
}

std::string vram_holders_report(const std::vector<int>& cards, const std::vector<std::string>& bdfs,
                                const std::vector<VramHolders>& h, const std::vector<int64_t>& headroom_mib,
                                const std::vector<bool>& named) {
    bool any_known = false, any_held = false;
    for (const VramHolders& x : h) {
        any_known = any_known || x.known;
        any_held = any_held || (x.known && vram_holders_total(x) > 0);
    }
    if (!any_known) return "";
    std::string s;
    for (size_t i = 0; i < h.size(); ++i) {
        if (!s.empty()) s += "; ";
        s += fmt("card %d", i < cards.size() ? cards[i] : (int)i);
        if (i < bdfs.size() && !bdfs[i].empty()) s += " (" + bdfs[i] + ")";
        const int64_t t = vram_holders_total(h[i]);
        s += h[i].known && t > 0 ? fmt(" %s: %s", humanb(t).c_str(), vram_holders_text(h[i]).c_str())
                                 : " " + vram_holders_text(h[i]);
    }
    if (!any_held)
        return "VRAM other processes hold on the serving cards: none (" + s + ")";
    /* Each card's reserve, and where it comes from. One figure when every card keeps the same one
     * from --gpu-headroom-mib, as before. */
    auto reserve = [&](size_t i) { return i < headroom_mib.size() ? headroom_mib[i] : (int64_t)0; };
    auto is_named = [&](size_t i) { return i < named.size() && named[i]; };
    bool uniform = true;
    for (size_t i = 0; i < h.size(); ++i)
        uniform = uniform && !is_named(i) && reserve(i) == reserve(0);
    std::string out = "Windows VRAM charges for other processes on the serving cards (may overlap): " +
                      s + ". See 'already held' for the budget charge. Later growth comes out of ";
    if (uniform) {
        out += fmt("the %lld MiB --gpu-headroom-mib", (long long)reserve(0));
    } else {
        std::string per;
        for (size_t i = 0; i < h.size(); ++i) {
            if (!per.empty()) per += ", ";
            per += fmt("card %d %lld MiB%s", i < cards.size() ? cards[i] : (int)i, (long long)reserve(i),
                       is_named(i) ? " (memory.card-headroom-mib)" : "");
        }
        out += "each card's reserve (" + per + ")";
    }
    out += ", and startup stops naming them if that leaves a card short";
    /* Brilliance (issue #1): on a start of several cards, one card that others use (the one that
     * drives the desktop) can keep more in reserve alone; raising --gpu-headroom-mib would cost
     * every card the same. Said only while no card has its own reserve yet. */
    bool any_named = false;
    for (size_t i = 0; i < h.size(); ++i) any_named = any_named || is_named(i);
    if (h.size() > 1 && !any_named)
        out += ". A card that drives a display or runs other GPU applications can keep more free "
               "on its own with memory.card-headroom-mib, {CARD: MiB}, while the others keep "
               "--gpu-headroom-mib";
    return out;
}

}  // namespace rad
