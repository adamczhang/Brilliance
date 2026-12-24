/* fleet/config.h -- the YAML file that configures a radiance process (docs/MULTIMODEL.md §4).
 *
 * One file names every model the process serves and the settings they share. Each former command
 * line flag is a key with the same name and no leading dashes, at the level it belongs to:
 *
 *   server:     the listener, authentication, logging and plugin search path (§4.3)
 *   cards:      the cards models may use
 *   memory:     per-card VRAM headroom and the host budgets
 *   scheduler:  load and drain timeouts, the keepalive interval
 *   defaults:   per-model keys merged under every model
 *   models:     one entry per model, keyed by its id; an entry with `pool:` and no `model:` file
 *               is a virtual id that routes requests among the listed models
 *   groups:     together / exclusive co-residency rules
 *   plugin-options:  settings the plugins declare, by plugin and key, server-wide; a model's own
 *               `plugin-options:` overlays them option by option (plugin/options.h). Not flags: a
 *               model's Config::plugin_options holds the merged text, checked against the plugins
 *               later (check_plugin_options)
 *
 * Top-level keys that start with `x-` are ignored, so a file can keep anchors there and merge them
 * into models with `<<: *name`.
 *
 * A model's keys are turned back into the flag list config_parse reads, so a key and its flag are
 * validated by the same code and cannot drift. The loader adds only what the flag table cannot
 * express: levels, the defaults merge, the fleet's own keys, and provenance (which YAML path set
 * each option, for the startup report).
 */
#pragma once
#include "rad_core.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace rad::fleet {

/* A model's share of the card's flex pool above its fixed part (§6.3). -1 is "not set": the
 * floor defaults to one sequence at the model's context bound and the ceiling to everything the
 * card can lend. */
struct FlexSpec {
    int64_t kv_min_tokens   = -1;
    int64_t kv_max_tokens   = -1;
    double  kv_weight       = 1.0;
    int64_t experts_min_mib = -1;
    int64_t experts_max_mib = -1;

    bool operator==(const FlexSpec&) const = default;
};

/* What a parked model keeps (§7.2). */
struct ParkSpec {
    enum class Vram { None, Statics, Mib };
    enum class Ram  { Required, Allowed, Never };
    /* How it comes back from host memory: every byte onto the card before it serves, or serving
     * at once with the rest read in place over the link while it moves (dev_page_in_live). Live
     * suits a model whose steps read a small part of what is parked (a tiered MoE's experts) or
     * that computes long per byte read; a dense model decoding reads all of it every step, so its
     * reads share the link with the move and both run slower (docs/MULTIMODEL.md §7.4). Auto is
     * Full, except that a one-step model (an embedding program) whose cards lack the room for all
     * of it serves at once with its weights read in place until free memory takes them (§7.5). */
    enum class Restore { Auto, Full, Live };
    /* Its container-backed weights: left on the drive (Container, the default: the park unmaps
     * them and the restore reads them again and lays them out), or copied to host memory while
     * the host budget has room past the park's other copies (Ram: the park copies them over the
     * link, the restore copies them back, and the copy is kept for the next park; copies that do
     * not fit, or that host room is later wanted for, fall back to the container). */
    enum class Weights { Container, Ram };
    Vram    vram     = Vram::None;
    int64_t vram_mib = 0;          /* with Vram::Mib: the head of the first-use order kept */
    Ram     ram      = Ram::Allowed;
    Restore restore  = Restore::Auto;
    Weights weights  = Weights::Container;

    bool operator==(const ParkSpec&) const = default;
};

struct ModelEntry {
    /* Whether the model loads before the listener opens and is required for /health.
     * Auto (the default) preloads pinned models and the lone model of a one-model file. */
    enum class Preload { Auto, Yes, No };

    std::string              name;       /* the model id requests name; never contains ':' */
    std::vector<std::string> aliases;
    int                      priority = 0;
    bool                     pin      = false;
    Preload                  preload  = Preload::Auto;
    /* The cards this model may be placed on, in the file's order; empty means any of the
     * fleet's. Not part of `args`: it decides where the engine runs, not how it is configured. */
    std::vector<int>         cards;
    /* Brilliance: the model's own memory.card-headroom-mib, card ordinal -> MiB, over the memory
     * level's for this model's engine (a fleet of profiles, the Sandbox, keeps each one's reserve).
     * Not part of `args`; placement still uses the memory level's. */
    std::map<int, int64_t>   card_headroom_mib;
    int64_t                  ttl_ms   = 0;     /* idle time before parking; 0 = never */
    std::string              capabilities;  /* cold model card, encoded as JSON */
    FlexSpec                 flex;
    ParkSpec                 park;
    /* `metadata:`, a JSON object as text, or empty: the operator's own notes on the model, which
     * its /v1/models card carries unchanged. Nothing in the process reads them. */
    std::string              metadata;
    /* `request-defaults:`, a JSON object as text, or empty: image and video request fields a
     * request naming this model gets when it leaves them out (server/front.h fill_defaults). */
    std::string              request_defaults;

    bool preloads(size_t n_models) const {
        return pin || preload == Preload::Yes ||
               (preload == Preload::Auto && n_models == 1);
    }

    /* The flag list `cfg` was parsed from, without the program name, in a fixed order: server
     * keys, then the model's own and inherited keys sorted by name. Two entries with equal args
     * configure identical engines, which is what hot reload compares (§10). */
    std::vector<std::string> args;
    Config                   cfg;
    /* Brilliance: in a process of a process-per-card job, `cards` and `card_headroom_mib` as the
     * file has them, before keep_rank_card turned them into this process's numbers: what a reload
     * compares. Empty elsewhere. */
    std::vector<int>         file_cards;
    std::map<int, int64_t>   file_headroom;
};

struct Group {
    enum class Kind { Together, Exclusive };
    std::string              name;
    Kind                     kind = Kind::Together;
    std::vector<std::string> members;
};

/* A virtual model id (docs/MULTIMODEL.md 8.5): a `models:` entry with `pool:` and no `model:`
 * file. It configures no engine -- the Front routes requests that name it among the pooled
 * models (server/front.h add with members); the scheduler never loads, parks or evicts it. */
struct VirtualEntry {
    std::string              name;
    std::vector<std::string> aliases;
    std::vector<std::string> members;  /* the pool, in preference order: the front is preferred */
    /* balance: true -- resident members share requests, the least busy answering (the front on a
     * tie); false keeps the preference order for resident members too. */
    bool                     balance = false;
    int64_t                  spill = 0; /* pool-spill: 0 never spills */
    std::string              metadata; /* as ModelEntry::metadata */
    /* As ModelEntry::request_defaults, over the member's own. */
    std::string              request_defaults;
};

struct FleetConfig {
    std::string path;               /* the file read, for messages */

    /* server.log: Info, Debug or Trace. Unset (`log_set` false), the level RADIANCE_LOG chose
     * stands. */
    Log  log = Log::Info;
    bool log_set = false;
    /* server.capabilities-cache: a file keeping each model's capabilities from its last open
     * (fleet/caps_cache.h); empty keeps none. */
    std::string capabilities_cache;

    /* cards: empty means every card. */
    std::vector<int> cards;

    /* memory: the per-card keys travel inside every model's flag list; these are the fleet's own. */
    int64_t     host_mib = 0;       /* 0 = not set */
    std::string disk_tier;
    /* memory.pinned-numa-node: the NUMA node GPU-accessible pinned host memory prefers (or binds
     * to when pinned-numa-policy is bind) in place of the node nearest each card
     * (dev_pinned_numa_node); -1, the default, names none. */
    int         pinned_numa_node = -1;
    /* memory.pinned-numa-policy: false = prefer (MPOL_PREFERRED, default), true = bind
     * (MPOL_BIND, forces local page-cache reclaim instead of remote-socket spill). */
    bool        pinned_numa_bind = false;
    /* memory.queue-reserve: the hardware queues each card keeps ready for its next stream. 0 is
     * the default (fleet.cpp kReserveQueues). Each one costs about 41 MiB of its card. */
    int64_t     queue_reserve = 0;
    /* memory.card-headroom-mib: a card's own reserve, in MiB by card ordinal, in place of the
     * gpu-headroom-mib every other card keeps (the card that drives a desktop). */
    std::map<int, int64_t> card_headroom_mib;

    /* scheduler: */
    int64_t load_timeout_ms  = 120000;
    int64_t drain_timeout_ms = 30000;
    /* While another model waits for room, a busy resident model keeps its cards and host memory
     * until it has no open or queued requests, bounded by this duration into the waiting model's
     * wait (after which eviction drains it via drain-timeout). 0: the quantum alone (default). */
    int64_t swap_hold_ms     = 0;
    int64_t keepalive_ms     = 10000;
    /* A device that has advanced nothing for this long ends the process, so a restart policy can
     * bring the server back (dev_stuck_exit_ms); 0 never. */
    int64_t stuck_exit_ms    = 60000;
    /* Once the listener is open and nothing waits, unpinned models load one at a time into free
     * VRAM and park to host memory and the disk tier as later ones displace them, so a first
     * request finds its model parked rather than cold (docs/MULTIMODEL.md §8.6). */
    bool    warm_up          = true;
    /* Live admission ceiling across models (<= each model's max-num-seqs); 0 = unset (use each
     * model's max-num-seqs). Hot-reloaded and overridden per model via POST /admin/models/<name>/max-in-flight. */
    int64_t max_in_flight    = 0;

    std::vector<ModelEntry> models;
    std::vector<Group>      groups;
    /* Virtual names (VirtualEntry); the post-pass validates each pool member against the models. */
    std::vector<VirtualEntry> virtuals;

    /* Brilliance: a process of a process-per-card job (rank_view fills them, a reload carries them
     * over): which one it is (-1: none), every process's card and every card the job could use, and
     * the file's own card settings before they became this process's. */
    int                    ppc_process = -1;
    std::vector<int>       ppc_cards, ppc_usable, file_cards;
    std::map<int, int64_t> file_headroom;

    /* The model a name or alias resolves to, or null. */
    const ModelEntry* find(const std::string& name_or_alias) const;
};

/* Read and validate `path`. RAD_OK, or RAD_E_INVAL after RAD_ERR lines that name the file, the
 * line and the key. Nothing is half-applied: on failure *out is left as it was. */
int load(const std::string& path, FleetConfig* out);
/* Brilliance: load() runs it after parse(): a relative `expert-profile:` is taken from the
 * configuration file's folder (`path`'s), in each model's Config and flag list. */
void resolve_beside(const std::string& path, FleetConfig* fc);

/* The same from text already in memory; `origin` names it in messages. With `dry_run`, host
 * side effects (@FILE reads, lora-dir stat, api-key-env getenv) are skipped. */
int parse(const std::string& text, const std::string& origin, FleetConfig* out,
          bool dry_run = false);

/* The YAML equivalent of a command line, for the message that refuses the removed flags: the
 * flags as one model named after the container, server and memory keys at their levels. A word
 * that is not an option is kept as a model key, so loading the result refuses it by name. */
std::string yaml_from_args(int argc, char** argv);

/* A name a request may give as `model` (a model id or alias): not empty, and no ':' (reserved for
 * base:adapter), whitespace or control character. */
bool valid_name(const std::string& n);

/* The option keys a level holds ("server" or "memory"), without the fleet's own keys. */
std::vector<std::string> level_keys(const std::string& level);

/* The key reference `radiance --help` prints: the levels, then every key with its argument and
 * help, grouped by level. */
void print_reference(FILE* to);

/* Durations: "250ms", "30s", "30m", "2h"; a bare number is seconds. False on anything else. */
bool parse_duration_ms(const std::string& s, int64_t* out_ms);

/* Brilliance (fast-loop): what a reload changed in one model's flag list (ModelEntry::args), split
 * by whether a loaded engine can take it without reloading its weights (Engine::retune).
 *
 * `warm` are the keys of warm_key(): the drafting rule's host-side settings (--draft-depth and its
 * -max/-min/-stop/-load* keys), --draft-suffix and its tuning, and --max-num-seqs. Each entry is
 * "--flag old -> new" with "(unset)" for a side that does not name it. `cold` is every other
 * changed flag, the same way: anything sized, declared or read at load (the program, the pools,
 * the wire, the window), which a reload still serves by unloading and loading the model. A flag a
 * side gives twice compares as its whole list of values. */
struct ArgDiff {
    std::vector<std::string> warm, cold;
    bool empty() const { return warm.empty() && cold.empty(); }
};
ArgDiff diff_args(const std::vector<std::string>& before, const std::vector<std::string>& after);

/* Whether a loaded engine may take a new value of `flag` ("--draft-depth-stop") in place. */
bool warm_key(const std::string& flag);

/* Brilliance: the per-card reserves one model's engine runs with: memory.card-headroom-mib, then the
 * model's own card-headroom-mib card by card over it. The fleet's load and the offline modes (KL,
 * calibration, diagnose, which run one engine without the fleet) both take it from here, so a -b32
 * profile keeps its fourth card lighter in either (2026-12-06: an ERNIE-5.5 --kld-record run had
 * no reserve on bus 32 and peaked there at 30.60 GiB, against 29.69 serving). */
std::map<int, int64_t> card_headroom_for(const FleetConfig& fc, const ModelEntry& m);
/* The same over a level map the caller already holds: the fleet's startup-immutable copy, which
 * a reload's `fc_ = std::move(nf)` cannot race (upstream #946). */
std::map<int, int64_t> card_headroom_for(const std::map<int, int64_t>& level, const ModelEntry& m);

/* The cards a model may use, in the file's order: its own `cards`, else the file's. Empty: any. */
const std::vector<int>& cards_for(const FleetConfig& fc, const ModelEntry& m);

/* What a process-per-card supervisor is given of the file: each model's settings, with the cards it
 * may use and their reserves in the file's own numbers (Config::devices and card_headroom_mib),
 * which the fleet otherwise fills in at the load. */
std::vector<Config> job_configs(const FleetConfig& fc);

/* Brilliance: what a model's host pools pin over all its ranks (Config::host_pool_mib is one rank's share).
 * The same in a process-per-card job, whose processes pin a share each up to the job's one limit. */
int64_t pool_bytes(const Config& cfg);

/* Brilliance, PPC-1: the file as process `process` of a job serves it: every model's rank here and the
 * process of each of its ranks (Config::ppc_rank, ppc_procs), then keep_rank_card. A model of one card
 * is an ordinary engine in process 0. False with `why` when the job cannot place a model. Defined in
 * fleet.cpp. */
bool rank_view(FleetConfig* fc, int process, const std::vector<int>& cards,
               const std::vector<int>& usable, std::string* why);

/* Brilliance, PPC-1: a rank process sees one card, as card 0, while the file numbers the cards as one
 * process counts them. Turns every setting keyed by card number (memory.card-headroom-mib, `cards`,
 * and each model's own) into this process's numbering: `card`'s entry becomes card 0's, and the other
 * ranks' cards are theirs to apply. Config::ppc_card keeps the file's number for messages. */
void keep_rank_card(FleetConfig* fc, int card);

}  // namespace rad::fleet
