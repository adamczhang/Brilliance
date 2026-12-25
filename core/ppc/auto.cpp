/* auto.cpp -- see auto.h. */
#include "ppc/auto.h"
#include "ppc/advise.h"
#include "ppc/job.h"
#include "ppc/refusals.h"
#include "ppc/supervise.h"
#include "ppc/wire.h"   /* fnv1a */
#include "fleet/config.h"
#include "rad_core.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace ppc {

int visible_cards(const char* mask, int cards) {
    if (!mask || !*mask) return cards;
    int n = 0;
    for (const char* p = mask; *p; ++p) n += *p != ',' && *p != ' ' && (p == mask || p[-1] == ',' || p[-1] == ' ');
    return cards > 0 ? std::min(n, cards) : n;
}

StartFacts start_facts() {
    StartFacts f;
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    const char* dev = std::getenv("BRILLIANCE_DEVICE");
    f.host = dev && !std::strcmp(dev, "host");
#else
    f.host = true;
#endif
    f.pin_limit = std::getenv("BRILLIANCE_PIN_LIMIT_GIB");
    f.job_limit = std::getenv(kEnvPinLimit);
    f.floor = std::getenv(kEnvRamFloor);
    f.sections = std::getenv("BRILLIANCE_MAILBOX_SECTIONS");
    MachineInfo m;
    if (machine_read(&m) < 0) return f;
    f.ram_total = m.ram_total;
    f.ram_avail = m.ram_avail;
    f.budget = advise(m, kDefaultFloor, -1).budget;
    /* HIP counts AMD's adapters, an integrated one too, and Windows divides the budget by them. */
    const auto amd = std::count_if(m.cards.begin(), m.cards.end(), [](const CardInfo& c) { return c.vendor == 0x1002; });
    f.visible = visible_cards(std::getenv("HIP_VISIBLE_DEVICES"), (int)amd);
    return f;
}

bool OneCheck::holds(int64_t pool_pins, int64_t kv_pins, int64_t spare_pins) {
    const int64_t most = room.exchange(-1);
    if (most < 0 || kv_pins < 0 || pool_pins - spare_pins + kv_pins <= most) return true;
    kv = kv_pins;
    spare = spare_pins;
    pins = pool_pins;
    return false;
}

std::string StartChoice::text() const {
    std::string s = choice_text(in, choice);
    if (kept_unix_s > 0) s += " (figures from a kept plan of " + utc_text(kept_unix_s * 1000).substr(0, 16) + "Z)";
    return s;
}

namespace {

/* For a table in host memory whose size only the model's file says. The largest shipped is 1.6 GiB. */
constexpr int64_t kTableAllowance = 4 * kGiB;

/* What the settings of the models in `set`, all loaded at once, say they pin. */
ChooseIn settings_of(const std::vector<const Config*>& set) {
    ChooseIn in;
    in.models = (int)set.size();
    for (const Config* c : set) {
        in.pool += fleet::pool_bytes(*c) + (c->handoff_pool_mib << 20);
        /* An n-gram table can be tens of GiB; an encoder or an embedding is a few at most. */
        if (c->ngram_placement == TablePlacement::Ram) in.unsized = "ngram-placement: ram";
        const auto allow = [&](const char* setting) {
            in.allowance += kTableAllowance;
            in.assumed = setting;
        };
        if (c->tower_placement == TablePlacement::Ram) allow("vision-tower-placement: ram");
        if (c->embedding_placement_given && c->embedding_placement == TablePlacement::Ram)
            allow("embedding-placement: ram");
        if (!c->prefix_cache) continue;
        in.prefix_tier += c->prefix_cache_mib << 20;
        /* Snapshots kept in a file pin a few staging slots only. */
        if (!c->checkpoint_dir.empty() || c->checkpoint_slots == 0) continue;
        in.snapshots = c->checkpoint_slots < 0 && in.snapshots <= 0 ? -1 : std::max<int64_t>(in.snapshots, 1);
    }
    return in;
}

void add_machine(ChooseIn* in, const StartFacts& f, const Config& server, int cards) {
    in->cards = cards;
    in->visible = std::max(f.visible, cards);
    in->ram_total = f.ram_total;
    if (f.host) {
        const double g = f.pin_limit ? std::strtod(f.pin_limit, nullptr) : 0;
        in->one_cap = g > 0 && g < 1e6 ? (int64_t)(g * (double)kGiB) : -1;
        return;
    }
    if (f.budget <= 0) return;
    in->one_cap = one_process_cap(f.budget, in->visible, f.ram_total, f.pin_limit);
    const int64_t card_cap = one_process_cap(f.budget, 1, f.ram_total, f.pin_limit);
    PinLimitIn p;
    p.yaml_gib = server.ppc_pin_limit_gib;
    p.env = f.job_limit;
    p.sum_caps = card_cap >= 0 ? card_cap * cards : -1;
    p.avail = f.ram_avail;
    p.floor = ram_floor(f.floor);
    p.pageable = job_misc(cards);
    in->split_room = split_room(cards, card_cap, resolve_pin_limit(p).bytes, -1);
}

/* Why one process per card would not start this file; empty when it would. */
std::string split_refusal(const std::vector<Config>& models, const StartFacts& f) {
    if (f.sections && (!std::strcmp(f.sections, "0") || !std::strcmp(f.sections, "off")))
        return refusal_text(Refuse::MailboxSections, { f.sections });
    if (const auto no = config_refusals(models); !no.empty()) return no.front();
    if (models.size() < 2) return {};
    /* Which cards are usable is HIP's to say, later. The listed ones, or as many as are visible, show
     * whether the placement leaves a choice. */
    std::vector<int> cards;
    for (const Config& c : models)
        for (int d : c.devices)
            if (std::find(cards.begin(), cards.end(), d) == cards.end()) cards.push_back(d);
    if (cards.empty() || std::any_of(models.begin(), models.end(), [](const Config& c) { return c.devices.empty(); }))
        for (int d = 0; d < f.visible; ++d)
            if (std::find(cards.begin(), cards.end(), d) == cards.end()) cards.push_back(d);
    std::sort(cards.begin(), cards.end());
    JobPlan job;
    std::string why;
    return plan_job(models, cards, {}, &job, &why) ? std::string() : why;
}

int weight(Shape s) { return s == Shape::Split ? 2 : s == Shape::Plan ? 1 : 0; }

void take_plan(StartChoice* s, bool ok, const PlanFigures& f, const std::string& why) {
    s->in.planned = true;
    s->in.plan_ok = ok && f.shape == "one" && f.kv_pins >= 0;
    s->in.plan_pins = f.pins - f.spare_pins + std::max<int64_t>(f.kv_pins, 0);
    s->in.plan_why = !why.empty() ? why : f.refusal.empty() ? "it ended before its pins were known" : f.refusal;
    s->choice = choose(s->in);
}

void keep_what_starts(StartChoice* s, const std::vector<Config>& models, const StartFacts& f) {
    if (s->choice.shape != Shape::Split) return;
    const std::string no = split_refusal(models, f);
    if (no.empty()) return;
    s->choice.shape = Shape::One;
    s->choice.why = "one process per card does not carry this file: " + no;
}

}  /* namespace */

StartChoice choose_start(const std::vector<Config>& models, const StartFacts& facts, const PlanFn& plan,
                         const PlanFn& kept) {
    StartChoice best;
    if (models.empty()) return best;
    int cards = 1;
    std::vector<std::vector<const Config*>> sets(1);
    for (const Config& c : models) {
        cards = std::max(cards, c.tp);
        if (c.ppc_preload) sets[0].push_back(&c);
        sets.push_back({ &c });
    }
    if (sets[0].size() < 2) sets.erase(sets.begin());
    for (size_t i = 0; i < sets.size(); ++i) {
        StartChoice s;
        s.in = settings_of(sets[i]);
        add_machine(&s.in, facts, models.front(), cards);
        s.choice = choose(s.in);
        const int w = weight(s.choice.shape), b = weight(best.choice.shape);
        if (!i || w > b || (w == b && s.choice.pins > best.choice.pins)) best = s;
    }
    const bool open = best.choice.shape == Shape::Plan;
    if (models.size() > 1) {
        if (open) {
            best.choice.shape = Shape::One;
            best.choice.why = "several models are not planned ahead, and " + best.choice.why;
        }
    } else if (open || best.choice.assumed) {
        PlanFigures f;
        std::string why;
        if (kept && kept(&f, &why)) {
            take_plan(&best, true, f, why);
            best.kept_unix_s = f.made_unix_s;
        } else if (plan && (open || !models.front().ppc_preload)) {
            /* A model loaded on demand is past the point where its start could still change the shape. */
            const bool ok = plan(&f, &why);
            take_plan(&best, ok, f, why);
        }
    }
    keep_what_starts(&best, models, facts);
    if (best.choice.shape == Shape::One && best.choice.room >= 0 && models.size() == 1 && models.front().ppc_preload &&
        (best.in.split_room < 0 || best.in.split_room > best.in.one_cap) && split_refusal(models, facts).empty())
        best.check_room = best.choice.room;
    return best;
}

uint64_t plan_key(const std::string& yaml, std::vector<std::string> env, const std::vector<uint64_t>& facts) {
    uint64_t h = fnv1a("plan 1", 6);
    for (size_t at = 0; at < yaml.size();) {
        const size_t end = std::min(yaml.find('\n', at), yaml.size());
        const size_t word = yaml.find_first_not_of(" \t{", at);
        if (word == std::string::npos || yaml.compare(word, 8, "api-key:") != 0)
            h = fnv1a(yaml.data() + at, end - at, fnv1a("\n", 1, h));
        at = end + 1;
    }
    for (auto& entry : env) fold_env_name(entry);
    std::sort(env.begin(), env.end());
    for (const std::string& e : env) {
        const auto is = [&](const char* w) { return e.starts_with(w); };
        if (!is("BRILLIANCE_") && !is("RADIANCE_") && !is("HIP_") && !is("GPU_") && !is("ROCR_")) continue;
        if (is("BRILLIANCE_SERVER_API_KEY=") || is("BRILLIANCE_SERVER_HOST=") || is("BRILLIANCE_SERVER_PORT=") ||
            is("BRILLIANCE_PPC") || is("BRILLIANCE_PLAN_FIGURES=")) continue;
        h = fnv1a(e.data(), e.size() + 1, h);
    }
    return fnv1a(facts.data(), facts.size() * sizeof(uint64_t), h);
}

StartChoice choose_planned(const Config& model, const StartFacts& facts, const PlanFigures& one) {
    StartChoice s;
    s.in = settings_of({ &model });
    add_machine(&s.in, facts, model, model.tp);
    s.choice = choose(s.in);
    if (s.choice.shape == Shape::Plan || (s.choice.shape == Shape::One && one.kv_pins >= 0))
        take_plan(&s, true, one, {});
    keep_what_starts(&s, { model }, facts);
    return s;
}

std::string advised_text(const Config& model, const StartChoice& c) {
    std::string s = c.text();
    if (model.ppc_auto) return s;
    if (s.rfind("auto chose ", 0) == 0) s.replace(5, 5, "would choose");
    return std::string(model.process_per_card ? "true" : "false") + " (set in the profile, so it decides); " + s;
}

}  /* namespace ppc */
}  /* namespace rad */
