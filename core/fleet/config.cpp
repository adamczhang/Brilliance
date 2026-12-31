/* fleet/config.cpp -- reading the YAML file (fleet/config.h, docs/MULTIMODEL.md §4).
 *
 * The file is parsed into a tree with locations, anchors and merge keys resolved, then walked level
 * by level. Every scalar keeps its source text, so `temp: 1.0` reaches config_parse as "1.0" and is
 * judged by the same rules as the flag was. Errors name the file and line; the first one stops the
 * load, since a later error after a misread key would only mislead.
 */
#include "fleet/config.h"
#include "hf_model.h"
#if defined(_WIN32)
#include "os/provider_home.h"
#endif
#include "util/json.h"

#include <ryml.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad::fleet {

bool valid_name(const std::string& n) {
    if (n.empty()) return false;
    for (unsigned char ch : n)
        if (ch == ':' || ch == '<' || ch == '>' || ch == '"' || ch == '\'' || ch == '&' ||
            std::isspace(ch) || std::iscntrl(ch))
            return false;
    return true;
}

namespace {

/* The largest size in MiB that is still a whole number of bytes in an int64. */
constexpr int64_t kMaxMib = INT64_MAX / (1 << 20);

/* Brilliance: component rules for the part after "brl://hf/" in a portable local reference.
 * Kept identical to win/engine/model_files.py's _relative + win/engine/model_store.py's
 * safe_remote_file (the table in win/SERVER.md, "Portable model references"); only the roots
 * each reader searches differ. Relative paths use '/' separators and must name at least
 * owner/repository; every component must be a legal Windows filename. */
bool valid_portable_relative(const std::string& relative) {
    if (relative.empty()) return false;
    for (unsigned char ch : relative) {
        if (ch < 0x20 || ch == '\\' || ch == ':' || ch == '<' || ch == '>' || ch == '"' ||
            ch == '|' || ch == '?' || ch == '*' || ch == '#')
            return false;
    }
    if (relative.find('/') == std::string::npos) return false;
    size_t start = 0;
    while (true) {
        const size_t slash = relative.find('/', start);
        const std::string part =
            relative.substr(start, slash == std::string::npos ? slash : slash - start);
        if (part.empty() || part.back() == ' ' || part.back() == '.') return false;
        std::string stem = part.substr(0, part.find('.'));
        for (char& ch : stem) ch = (char)std::toupper((unsigned char)ch);
        if (stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL" ||
            stem == "COM1" || stem == "COM2" || stem == "COM3" || stem == "COM4" ||
            stem == "COM5" || stem == "COM6" || stem == "COM7" || stem == "COM8" ||
            stem == "COM9" || stem == "LPT1" || stem == "LPT2" || stem == "LPT3" ||
            stem == "LPT4" || stem == "LPT5" || stem == "LPT6" || stem == "LPT7" ||
            stem == "LPT8" || stem == "LPT9")
            return false;
        if (slash == std::string::npos) return true;
        start = slash + 1;
    }
}

/* ------------------------------------------------------------------ levels */

/* Options that configure the process rather than a model. They travel in every engine's flag list
 * while one process holds one listener (§5.1), so each engine reads the same values. */
const char* const kServerKeys[] = {
    "host", "port", "api-key", "api-key-env", "allow-host", "trusted-proxy", "http-threads",
    "read-timeout", "write-timeout", "keep-alive-timeout", "max-body-mib", "retry-after", "no-cors",
    "DO_NOT_USE_UNLESS_YOU_KNOW_WHAT_YOU_ARE_DOING_enable_remote_dashboard_access_without_apikey",
    "live", "radiance-home", "kernels", "download-dir", "proceed-with-incompatible-configuration",
    "debug-accept-reference-kernels", "terms-file",
    /* Brilliance, PPC-1 (core/ppc/job.h): process-wide by nature, so server-level. */
    "process-per-card", "ppc-pin-limit-gib",
    /* Brilliance: upstream #865's request-field strictness belongs to the one listener. */
    "strict-api",
    /* Brilliance: who may use the one listener from a browser, and who may change the server. */
    "cors-origin", "operator-key-env",
};

/* The memory level's options: the per-card pair (gpu-memory-mib, gpu-headroom-mib) and the host
 * headroom. Under memory: they apply to every model; a model that states either half of the card
 * pair itself replaces the memory level's pair, which is how models sharing a card divide it. */
const char* const kMemoryFlagKeys[] = { "gpu-headroom-mib", "gpu-memory-mib", "host-headroom-mib" };

/* Options with no YAML key: the switches the YAML spells differently, and help. */
struct Replaced { const char* flag; const char* instead; };
const Replaced kReplaced[] = {
    { "served-model-name", "the entry's name under models: is the model id; add more with aliases:" },
    { "help",              "run radiance --help for the key reference" },
    { "v",                 "set server.log: debug" },
    { "vv",                "set server.log: trace" },
};

/* Flags given more than once on a command line; a YAML sequence repeats them. */
const char* const kRepeatable[] = { "lora", "allow-host", "trusted-proxy", "cors-origin" };

/* The fleet's own keys on a model. `defaults:` may carry every one but aliases, capabilities,
 * pool, balance, cards, metadata, request-defaults and plugin-options (read_model_keys). */
const char* const kModelFleetKeys[] = { "aliases", "capabilities", "pool", "balance", "priority",
                                        "pin", "preload", "ttl", "flex", "park", "cards",
                                        "metadata", "request-defaults", "plugin-options",
                                        "card-headroom-mib" };

/* The request fields `request-defaults:` may hold, under the image and video APIs' names, and the
 * recommended ranges its card states in place of the model's own. */
const char* const kRequestDefaults[] = { "num_inference_steps", "guidance_scale", "negative_prompt",
                                         "size", "loras", "rebalance", "sampler", "scheduler",
                                         "shift_terminal", "latent_upscale", "upscale_refine_steps",
                                         "recommended_steps", "recommended_guidance" };

const char* const kTopKeys[] = { "server", "cards", "memory", "scheduler", "defaults", "models",
                                 "groups", "plugin-options" };

template <size_t N>
bool in(const char* const (&set)[N], const std::string& k) {
    for (const char* s : set)
        if (k == s) return true;
    return false;
}

template <size_t N>
std::vector<std::string> as_vector(const char* const (&set)[N]) {
    return std::vector<std::string>(std::begin(set), std::end(set));
}

/* ------------------------------------------------------------------ errors */

/* ryml reports through callbacks that must not return. A throw carries the message out to the
 * single catch in parse(); nothing else in this file throws. */
struct YamlError : std::runtime_error {
    size_t line;
    YamlError(const std::string& m, size_t l) : std::runtime_error(m), line(l) {}
};

[[noreturn]] void on_basic(ryml::csubstr msg, ryml::ErrorDataBasic const&, void*) {
    throw YamlError(std::string(msg.str, msg.len), ryml::npos);
}
[[noreturn]] void on_parse(ryml::csubstr msg, ryml::ErrorDataParse const& e, void*) {
    throw YamlError(std::string(msg.str, msg.len), e.ymlloc.line);
}
[[noreturn]] void on_visit(ryml::csubstr msg, ryml::ErrorDataVisit const&, void*) {
    throw YamlError(std::string(msg.str, msg.len), ryml::npos);
}

std::string str(ryml::csubstr s) { return std::string(s.str, s.len); }

bool parse_yaml_bool(const std::string& v, bool* out) {
    if (v == "true" || v == "True" || v == "TRUE")    { *out = true;  return true; }
    if (v == "false" || v == "False" || v == "FALSE") { *out = false; return true; }
    return false;
}

size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<size_t> row(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        size_t diag = row[0];
        row[0] = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const size_t up = row[j];
            row[j] = std::min({ row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] != b[j - 1]) });
            diag = up;
        }
    }
    return row[b.size()];
}

/* " (did you mean X?)" when a candidate is within a third of the key's length, else "". */
std::string suggest(const std::string& key, const std::vector<std::string>& candidates) {
    if (key.size() > 128) return "";
    std::string best;
    size_t      best_d = SIZE_MAX;
    for (const std::string& c : candidates) {
        const size_t d = edit_distance(key, c);
        if (d < best_d) { best_d = d; best = c; }
    }
    if (best.empty() || best_d > std::max<size_t>(2, key.size() / 3)) return "";
    return " (did you mean " + best + "?)";
}

/* ------------------------------------------------------------------ the walk */

class Reader {
public:
    Reader(const std::string& origin, ryml::Parser& parser, const ryml::Tree& tree,
           bool dry_run = false)
        : origin_(origin), parser_(parser), tree_(tree), dry_run_(dry_run) {
        size_t n = 0;
        const ConfigFlag* f = config_flags(&n);
        for (size_t i = 0; i < n; ++i) {
            const char* name = f[i].name;
            while (*name == '-') ++name;
            flags_[name] = &f[i];
        }
    }

    int run(FleetConfig* out);

private:
    using Node = ryml::ConstNodeRef;

    /* A key's node, the key itself, and the YAML path it was read from, e.g. "models.qwen.tp".
     * The key is kept on its own because a model id may hold dots. */
    struct Item { Node node; std::string path; std::string key; };

    const std::string& origin_;
    ryml::Parser&      parser_;
    const ryml::Tree&  tree_;
    bool               dry_run_ = false;
    std::map<std::string, const ConfigFlag*> flags_;

    std::vector<std::string> shared_args_;              /* server flags, in file order */
    std::vector<std::string> memory_args_;              /* memory flags, in file order */
    std::map<std::string, std::string> shared_given_;   /* flag (with dashes) -> YAML path */
    PluginOptionSettings               server_plugin_options_;   /* the top-level plugin-options: */
    std::string model_path_for_;                         /* the model BRILLIANCE_MODEL_PATH replaces */
    std::map<std::string, std::string> local_paths_;     /* discovered exceptions in a multi-model file */
    std::map<std::string, std::string> draft_for_;       /* model -> BRILLIANCE_MODEL_DRAFT's off or file */
    std::map<std::string, std::string> sidecar_for_;     /* model -> BRILLIANCE_MODEL_SIDECAR's off or file */
    std::map<std::string, std::string> template_for_;    /* model -> BRILLIANCE_MODEL_TEMPLATE's off or file */
    std::map<std::string, std::string> adapter_for_;     /* model -> BRILLIANCE_MODEL_ADAPTER's file */

    std::string where(Node n) const {
        const ryml::Location loc = n.location(parser_);
        if (loc.line == ryml::npos) return origin_;
        return origin_ + ":" + std::to_string(loc.line + 1);
    }

    int fail(Node n, const std::string& msg) const {
        RAD_ERR("%s: %s", where(n).c_str(), msg.c_str());
        return RAD_E_INVAL;
    }

    /* The map's children in order, refusing a key given twice; YAML parsers keep both silently. */
    int children(Node map, const std::string& path, std::vector<Item>* out) const {
        if (!map.is_map()) return fail(map, (path.empty() ? std::string("the file") : path) + " must be a mapping of keys");
        std::set<std::string> seen;
        for (Node c : map.children()) {
            const std::string k = str(c.key());
            if (!seen.insert(k).second)
                return fail(c, (path.empty() ? k : path + "." + k) + " is given twice");
            out->push_back({ c, path.empty() ? k : path + "." + k, k });
        }
        return RAD_OK;
    }

    bool scalar(Node n) const { return n.has_val() && !n.is_map() && !n.is_seq(); }
    bool null_val(Node n) const { return scalar(n) && !n.is_val_quoted() && (n.val_is_null() || n.val().empty()); }

    int scalar_text(const Item& it, std::string* out) const {
        if (!scalar(it.node)) return fail(it.node, it.path + " takes a single value");
        if (null_val(it.node)) return fail(it.node, it.path + " needs a value");
        *out = str(it.node.val());
        return RAD_OK;
    }

    int boolean(const Item& it, bool* out) const {
        std::string v;
        if (int s = scalar_text(it, &v); s < 0) return s;
        if (parse_yaml_bool(v, out)) return RAD_OK;
        return fail(it.node, it.path + " takes true or false, not '" + v + "'");
    }

    int integer(const Item& it, int64_t lo, int64_t hi, int64_t* out) const {
        std::string v;
        if (int s = scalar_text(it, &v); s < 0) return s;
        char* end = nullptr;
        errno = 0;
        const long long n = std::strtoll(v.c_str(), &end, 10);
        if (v.empty() || *end || errno == ERANGE)
            return fail(it.node, it.path + " takes a whole number, not '" + v + "'");
        if (n < lo || n > hi)
            return fail(it.node, it.path + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                 "], not " + v);
        *out = n;
        return RAD_OK;
    }

    int number(const Item& it, double* out) const {
        std::string v;
        if (int s = scalar_text(it, &v); s < 0) return s;
        char* end = nullptr;
        errno = 0;
        const double d = std::strtod(v.c_str(), &end);
        if (v.empty() || *end || errno == ERANGE || !std::isfinite(d))
            return fail(it.node, it.path + " takes a finite number, not '" + v + "'");
        *out = d;
        return RAD_OK;
    }

    int duration(const Item& it, int64_t* out_ms) const {
        std::string v;
        if (int s = scalar_text(it, &v); s < 0) return s;
        if (!parse_duration_ms(v, out_ms))
            return fail(it.node, it.path + " takes a duration such as 250ms, 30s, 30m or 2h, not '" + v + "'");
        return RAD_OK;
    }

    /* A YAML value as JSON: mappings and sequences recursively, plain scalars typed the way YAML's
     * core schema types them (true/false/null/numbers), everything quoted as a string. */
    rad::Json to_json(Node n, int depth = 0) const {
        if (depth > 64)
            throw YamlError{ "YAML value nesting exceeds maximum depth (64)", ryml::npos };
        if (n.is_map()) {
            const size_t nch = n.num_children();
            if (nch <= 48) {
                rad::Json j = rad::Json::object();
                for (Node c : n.children()) j[str(c.key())] = to_json(c, depth + 1);
                return j;
            }
            rad::Json::object_t o;
            o.reserve(nch);
            std::unordered_map<std::string_view, size_t> seen;
            seen.reserve(nch * 2);
            for (Node c : n.children()) {
                const ryml::csubstr k = c.key();
                const std::string_view kv(k.str, k.len);
                rad::Json val = to_json(c, depth + 1);
                const auto [it, fresh] = seen.try_emplace(kv, o.size());
                if (fresh) o.emplace_back(std::string(kv), std::move(val));
                else       o[it->second].second = std::move(val);
            }
            return rad::Json(std::move(o));
        }
        if (n.is_seq()) {
            rad::Json j = rad::Json::array();
            for (Node c : n.children()) j.push_back(to_json(c, depth + 1));
            return j;
        }
        const std::string v = str(n.val());
        if (n.is_val_quoted()) return v;
        if (n.val_is_null() || v.empty() || v == "~" || v == "null" || v == "Null" || v == "NULL")
            return nullptr;
        bool b = false;
        if (parse_yaml_bool(v, &b)) return b;
        char* end = nullptr;
        errno = 0;
        const long long i = std::strtoll(v.c_str(), &end, 10);
        if (!*end && errno != ERANGE) return i;
        /* YAML 1.2 does not define hexadecimal floating-point literals; keep 0x... strings
         * as strings instead of letting strtod parse them as floats. */
        const size_t sign = (!v.empty() && (v[0] == '+' || v[0] == '-')) ? 1 : 0;
        const bool is_hex = v.size() >= sign + 2 && v[sign] == '0' &&
                            (v[sign + 1] == 'x' || v[sign + 1] == 'X');
        if (!is_hex) {
            errno = 0;
            const double d = std::strtod(v.c_str(), &end);
            if (!*end && errno != ERANGE && std::isfinite(d)) return d;
        }
        return v;
    }

    /* `c`, an entry of a sequence value or a member of a mapping one, as flag text: the entry
     * itself, or KEY=VALUE. `what` names the children in the refusal. */
    int child_text(const Item& it, Node c, const char* what, std::string* out) const {
        if (!scalar(c) || null_val(c)) return fail(c, it.path + " " + what + " must be single values");
        *out = it.node.is_map() ? str(c.key()) + "=" + str(c.val()) : str(c.val());
        return RAD_OK;
    }

    /* One option key as flag arguments, appended to *out. The placeholder in the flag table says
     * how a structured value is spelled: LIST joins a sequence with commas, MAP joins a mapping as
     * KEY=VALUE pairs, JSON takes a mapping or sequence as JSON text, and repeatable flags repeat. */
    int flag_args(const Item& it, std::vector<std::string>* out) const {
        const ConfigFlag* f = flags_.at(it.key);
        const std::string flag = f->name;
        const std::string arg = f->arg ? f->arg : "";
        const bool structured = it.node.is_seq() || it.node.is_map();
        if (!f->arg) {
            bool on = false;
            if (int s = boolean(it, &on); s < 0) return s;
            if (on) out->push_back(flag);
            return RAD_OK;
        }
        if ((in(kRepeatable, it.key) && structured) || (it.key == "keep-token" && it.node.is_seq())) {
            for (Node c : it.node.children()) {
                std::string v;
                if (int s = child_text(it, c, "entries", &v); s < 0) return s;
                out->push_back(flag);
                out->push_back(v);
            }
            return RAD_OK;
        }
        std::string v;
        if (arg == "JSON" && structured) {
            v = to_json(it.node).dump();
        } else if ((arg == "LIST" && it.node.is_seq()) || (arg == "MAP" && it.node.is_map())) {
            for (Node c : it.node.children()) {
                std::string one;
                if (int s = child_text(it, c, arg == "MAP" ? "values" : "entries", &one); s < 0) return s;
                v += (v.empty() ? "" : ",") + one;
            }
        } else if (int s = scalar_text(it, &v); s < 0) {
            return s;
        }
        out->push_back(flag);
        out->push_back(v);
        return RAD_OK;
    }

    /* Where a key that is not valid here belongs, or why it does not exist. */
    std::string misplaced(const std::string& key, const std::string& level) const {
        for (const Replaced& r : kReplaced)
            if (key == r.flag) return key + " is not a key: " + r.instead;
        if (level != "server" && (in(kServerKeys, key) || key == "log" || key == "capabilities-cache"))
            return key + " belongs under server:";
        if (level != "memory" && level != "model" && in(kMemoryFlagKeys, key))
            return key + " belongs under memory: or a model";
        if (level != "memory" && level != "model" && key == "card-headroom-mib")
            return key + " belongs under memory: or a model";
        if (level != "memory" && (key == "host-mib" || key == "disk-tier" || key == "pinned-numa-node" ||
                                  key == "pinned-numa-policy" || key == "queue-reserve"))
            return key + " belongs under memory:";
        if (level != "model" && flags_.count(key))
            return key + " is a per-model key; put it under the model or defaults:";
        if (level != "top" && level != "model" && key == "plugin-options")
            return "plugin-options belongs at the top level or under a model";
        return "";
    }

    /* A key `level` does not take: where it belongs, else "PATH is not a NOUN key" with the
     * closest of the keys the level does take. */
    int refuse_key(const Item& it, const std::string& level, const std::string& noun,
                   const std::vector<std::string>& valid) const {
        std::string m = misplaced(it.key, level);
        if (m.empty()) m = it.path + " is not a " + noun + " key" + suggest(it.key, valid);
        return fail(it.node, m);
    }

    std::vector<std::string> model_key_names() const {
        std::vector<std::string> v;
        for (const auto& [k, f] : flags_)
            if (misplaced(k, "model").empty()) v.push_back(k);
        for (const char* k : kModelFleetKeys) v.push_back(k);
        return v;
    }

    int read_server(const Item& sec, FleetConfig* out);
    int server_overrides();
    int model_target(const Item& models, const std::vector<Item>& entries);
    int draft_target(const Item& models, const std::vector<Item>& entries);
    int per_model_files(const char* var, const char* what, const Item& models,
                        const std::vector<Item>& entries, std::map<std::string, std::string>* out);
    void model_overrides(const std::string& name, std::vector<std::string>* args,
                         std::map<std::string, std::string>* given) const;
    int read_memory(const Item& sec, FleetConfig* out);
    int read_scheduler(const Item& sec, FleetConfig* out);
    int read_card_list(const Item& it, std::vector<int>* out) const;
    int read_groups(const Item& sec, FleetConfig* out);
    int read_plugin_options(const Item& sec, bool per_model, PluginOptionSettings* out);
    int read_model_keys(const Item& sec, bool is_defaults, std::vector<Item>* out);
    int read_fleet_key(const Item& it, ModelEntry* e);
    int card_map(const Item& it, std::map<int, int64_t>* out);
    int read_request_defaults(const Item& it, std::string* out);
    /* A `models:` entry that names a `pool:` (docs/MULTIMODEL.md §8.5). */
    int read_virtual(const Item& ent, const std::vector<Item>& own, FleetConfig* out,
                     std::map<std::string, std::string>* taken);
    int build_model(const std::string& name, Node at, const std::vector<Item>& keys, ModelEntry* e);
};

int Reader::read_server(const Item& sec, FleetConfig* out) {
    std::vector<Item> items;
    if (int s = children(sec.node, sec.path, &items); s < 0) return s;
    for (const Item& it : items) {
        const std::string& k = it.key;
        if (k == "log") {
            std::string v;
            if (int s = scalar_text(it, &v); s < 0) return s;
            if      (v == "info")  out->log = Log::Info;
            else if (v == "debug") out->log = Log::Debug;
            else if (v == "trace") out->log = Log::Trace;
            else return fail(it.node, "server.log takes info, debug or trace, not '" + v + "'");
            out->log_set = true;
            continue;
        }
        if (k == "capabilities-cache") {
            if (int s = scalar_text(it, &out->capabilities_cache); s < 0) return s;
            continue;
        }
        if (!in(kServerKeys, k)) {
            std::vector<std::string> valid = as_vector(kServerKeys);
            valid.push_back("log");
            valid.push_back("capabilities-cache");
            return refuse_key(it, "server", "server", valid);
        }
        if (int s = flag_args(it, &shared_args_); s < 0) return s;
        shared_given_[flags_.at(k)->name] = it.path;
    }
    return RAD_OK;
}

/* Brilliance: the listener and key the launcher was asked for (win\serve.ps1 -Listen, -Port,
 * -ApiKey), applied here over the file's server: block rather than written into a copy of the file.
 * So the file radiance names, and rereads on a reload, is the profile itself, read by this parser
 * whatever its layout (flow mappings, comments, anchors), and a reload applies the same values
 * again. Each variable that is set and not empty replaces its keys; the startup report names the
 * variable as the source.
 *   BRILLIANCE_SERVER_HOST      server.host
 *   BRILLIANCE_SERVER_PORT      server.port
 *   BRILLIANCE_SERVER_API_KEY   off (neither api-key nor api-key-env) or env:NAME (api-key-env: NAME).
 *                               Never a key itself.
 *   BRILLIANCE_SERVER_KERNELS   server.kernels (serve.ps1 -Cpu: libavx,libref, the host kernels, so
 *                               the GPU package's card kernels are not loaded). Unlike upstream's
 *                               RADIANCE_KERNELS it replaces the file's own list.
 * Model keys, for the same reason (model_overrides):
 *   BRILLIANCE_MODEL_SPECULATION  off: every model with num-speculative-tokens: 0 and no draft or
 *                               prompt-lookup settings (serve.ps1 -Cpu).
 *   BRILLIANCE_MODEL_PATH       the model: of the file's one model, or of BRILLIANCE_MODEL_NAME's
 *                               when it names several (serve.ps1 -Model, -Fetch); its
 *                               model-revision goes with it.
 *   BRILLIANCE_MODEL_PLAN_ONLY  1: every model with plan-only: true (serve.ps1 -Advise plans the
 *                               profile as it is, with no copy of it).
 *   BRILLIANCE_MODEL_DRAFT      a model's separate drafter (its draft-model:), per model:
 *                               NAME=off | NAME=FILE, several joined by '|' (no Windows path holds
 *                               one); with one model the NAME= may be left out. off clears the draft
 *                               and prompt-lookup settings and sets num-speculative-tokens to 0;
 *                               FILE replaces its draft-model (serve.ps1: a companion fetched or
 *                               supplied by the operator).
 *   BRILLIANCE_MODEL_SIDECAR    a model's weight sidecar (its weight-sidecar:), the same form: NAME=off
 *                               serves it without the sidecar, NAME=FILE replaces it (serve.ps1 -Sidecar,
 *                               or a sidecar fetched outside the profile's path).
 *   BRILLIANCE_MODEL_TEMPLATE   a model's chat template file (its override-chat-template:), the same
 *                               form: NAME=off serves it with the container's own template, NAME=FILE
 *                               replaces it (serve.ps1's template check: a template fetched, or found
 *                               beside the model, when the profile's path is not there).
 *   BRILLIANCE_MODEL_ADAPTER    a Looper model's adapter file (its plugin-options looper-adapter:), the
 *                               same form, NAME=FILE only: it replaces the looper-adapter: the model
 *                               already sets (serve.ps1's adapter check: an adapter fetched, or found in
 *                               the model folder by its Hub repository, when the profile's path is not
 *                               there). A model that sets no looper-adapter: is refused, not given one. */
int Reader::server_overrides() {
    auto drop = [this](const char* flag) {
        for (size_t i = 0; i < shared_args_.size();) {
            const ConfigFlag* f = flags_.at(shared_args_[i].substr(2));
            const size_t n = f->arg ? 2 : 1;
            if (shared_args_[i] == flag) shared_args_.erase(shared_args_.begin() + (long)i, shared_args_.begin() + (long)(i + n));
            else i += n;
        }
        shared_given_.erase(flag);
    };
    auto set = [&](const char* flag, const std::string& v, const char* var) {
        drop(flag);
        shared_args_.push_back(flag);
        shared_args_.push_back(v);
        shared_given_[flag] = std::string("environment (") + var + ")";
    };
    auto env = [](const char* var) -> std::string {
        const char* v = std::getenv(var);
        return v ? std::string(v) : std::string();
    };
    if (const std::string h = env("BRILLIANCE_SERVER_HOST"); !h.empty())
        set("--host", h, "BRILLIANCE_SERVER_HOST");
    if (const std::string p = env("BRILLIANCE_SERVER_PORT"); !p.empty())
        set("--port", p, "BRILLIANCE_SERVER_PORT");
    if (const std::string k = env("BRILLIANCE_SERVER_KERNELS"); !k.empty())
        set("--kernels", k, "BRILLIANCE_SERVER_KERNELS");
    if (const std::string k = env("BRILLIANCE_SERVER_API_KEY"); !k.empty()) {
        if (k == "off") {
            drop("--api-key");
            drop("--api-key-env");
        } else if (k.rfind("env:", 0) == 0 && k.size() > 4) {
            drop("--api-key");
            set("--api-key-env", k.substr(4), "BRILLIANCE_SERVER_API_KEY");
        } else {
            RAD_ERR("%s: BRILLIANCE_SERVER_API_KEY takes off or env:NAME (the variable holding the "
                    "key), not a key itself", origin_.c_str());
            return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

static std::string env_text(const char* var) {
    const char* v = std::getenv(var);
    return v ? std::string(v) : std::string();
}

/* Brilliance: which model BRILLIANCE_MODEL_PATH replaces -- the file's only one, or the one
 * BRILLIANCE_MODEL_NAME names -- decided once the models are listed, so a profile with several is
 * refused rather than guessed at. Speculation off is checked here too: it takes one word. */
int Reader::model_target(const Item& models, const std::vector<Item>& entries) {
    const std::string spec = env_text("BRILLIANCE_MODEL_SPECULATION");
    if (!spec.empty() && spec != "off") {
        RAD_ERR("%s: BRILLIANCE_MODEL_SPECULATION takes off, not '%s'", origin_.c_str(), spec.c_str());
        return RAD_E_INVAL;
    }
    if (int s = draft_target(models, entries); s < 0) return s;
    const std::string path = env_text("BRILLIANCE_MODEL_PATH");
    const std::string want = env_text("BRILLIANCE_MODEL_NAME");
    if (path.empty()) {
        if (!want.empty()) {
            RAD_ERR("%s: BRILLIANCE_MODEL_NAME (%s) names the model BRILLIANCE_MODEL_PATH replaces, "
                    "and that is not set", origin_.c_str(), want.c_str());
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }
    std::string names;
    for (const Item& e : entries) names += (names.empty() ? "" : ", ") + e.key;
    if (want.empty()) {
        if (entries.size() != 1)
            return fail(models.node, "BRILLIANCE_MODEL_PATH (" + path + ") replaces one model's model:, "
                                     "and models: names " + std::to_string(entries.size()) + " (" +
                                     names + "); name it with BRILLIANCE_MODEL_NAME (launcher option -ModelName)");
        model_path_for_ = entries.front().key;
        return RAD_OK;
    }
    for (const Item& e : entries)
        if (e.key == want) { model_path_for_ = want; return RAD_OK; }
    return fail(models.node, "BRILLIANCE_MODEL_NAME (" + want + ") is not a model under models: (" +
                             names + ")");
}

/* Brilliance: BRILLIANCE_MODEL_DRAFT, BRILLIANCE_MODEL_SIDECAR, BRILLIANCE_MODEL_TEMPLATE and
 * BRILLIANCE_MODEL_ADAPTER, read once
 * the models are listed:
 * each item NAME=off or NAME=FILE (the first '=' splits it when what precedes it names a model), or,
 * with one model, a bare off or FILE. A name that is not a model, an empty value, or a bare item beside
 * several models is refused rather than guessed at. */
int Reader::draft_target(const Item& models, const std::vector<Item>& entries) {
    if (int s = per_model_files("BRILLIANCE_MODEL_PATHS", "a local model", models, entries, &local_paths_); s < 0)
        return s;
    if (int s = per_model_files("BRILLIANCE_MODEL_DRAFT", "a drafter file", models, entries, &draft_for_); s < 0)
        return s;
    if (int s = per_model_files("BRILLIANCE_MODEL_SIDECAR", "a weight sidecar", models, entries, &sidecar_for_); s < 0)
        return s;
    if (int s = per_model_files("BRILLIANCE_MODEL_TEMPLATE", "a chat template file", models, entries, &template_for_); s < 0)
        return s;
    if (int s = per_model_files("BRILLIANCE_MODEL_ADAPTER", "a Looper adapter file", models, entries, &adapter_for_); s < 0)
        return s;
    for (const auto& [name, file] : adapter_for_)
        if (file == "off")
            return fail(models.node, "BRILLIANCE_MODEL_ADAPTER gives " + name + " 'off'; it takes an adapter "
                                     "file (set looper-mode: off in the profile to serve the stock program)");
    return RAD_OK;
}

int Reader::per_model_files(const char* var, const char* what, const Item& models,
                            const std::vector<Item>& entries, std::map<std::string, std::string>* out) {
    out->clear();
    const std::string v = env_text(var);
    if (v.empty()) return RAD_OK;
    std::string names;
    for (const Item& e : entries) names += (names.empty() ? "" : ", ") + e.key;
    size_t at = 0;
    while (at <= v.size()) {
        const size_t bar = v.find('|', at);
        const std::string item = v.substr(at, bar == std::string::npos ? std::string::npos : bar - at);
        at = bar == std::string::npos ? v.size() + 1 : bar + 1;
        if (item.empty()) continue;
        std::string name, value = item;
        const size_t eq = item.find('=');
        if (eq != std::string::npos)
            for (const Item& e : entries)
                if (e.key == item.substr(0, eq)) { name = e.key; value = item.substr(eq + 1); break; }
        if (name.empty()) {
            if (entries.size() != 1)
                return fail(models.node, std::string(var) + " item '" + item + "' names no model of " +
                                         names + " (NAME=off or NAME=FILE)");
            name = entries.front().key;
        }
        if (value.empty())
            return fail(models.node, std::string(var) + " gives " + name + " no value (off or " + what + ")");
        (*out)[name] = value;
    }
    return RAD_OK;
}

/* Brilliance: a model's flags with the launcher's model overrides applied over the file's
 * (server_overrides has the server's). Each replaced flag is dropped with its value, the new one
 * appended, and its source recorded as the variable. */
void Reader::model_overrides(const std::string& name, std::vector<std::string>* args,
                             std::map<std::string, std::string>* given) const {
    auto drop_matching = [&](auto match) {
        for (size_t i = 0; i < args->size();) {
            const std::string& a = (*args)[i];
            size_t n = 1;
            if (a.rfind("--", 0) == 0) {
                const auto f = flags_.find(a.substr(2));
                if (f != flags_.end() && f->second->arg) n = 2;
            }
            if (match(a)) {
                given->erase(a);
                args->erase(args->begin() + (long)i, args->begin() + (long)std::min(i + n, args->size()));
            } else i += n;
        }
    };
    auto drop = [&](const char* flag) {
        drop_matching([&](const std::string& a) { return a == flag; });
    };
    auto set = [&](const char* flag, const std::string& v, const char* var) {
        drop(flag);
        args->push_back(flag);
        args->push_back(v);
        (*given)[flag] = std::string("environment (") + var + ")";
    };
    auto disable_speculation = [&](const char* var) {
        drop_matching([](const std::string& a) {
            return a.rfind("--draft-", 0) == 0 || a.rfind("--spec-ngram", 0) == 0 ||
                   a == "--checkpoint-draft-window" || a == "--debug-draft-oracle";
        });
        set("--num-speculative-tokens", "0", var);
    };
    /* BRILLIANCE_MODEL_SIDECAR: off serves the model without its weight sidecar, FILE replaces it. */
    if (const auto w = sidecar_for_.find(name); w != sidecar_for_.end()) {
        if (w->second == "off") drop("--weight-sidecar");
        else set("--weight-sidecar", w->second, "BRILLIANCE_MODEL_SIDECAR");
    }
    /* BRILLIANCE_MODEL_TEMPLATE: off serves the model with its container's template, FILE replaces it. */
    if (const auto t = template_for_.find(name); t != template_for_.end()) {
        if (t->second == "off") drop("--override-chat-template");
        else set("--override-chat-template", t->second, "BRILLIANCE_MODEL_TEMPLATE");
    }
    /* Before speculation off, which then drops a drafter this set. */
    if (const auto d = draft_for_.find(name); d != draft_for_.end()) {
        if (d->second == "off") {
            disable_speculation("BRILLIANCE_MODEL_DRAFT");
        } else {
            set("--draft-model", d->second, "BRILLIANCE_MODEL_DRAFT");
        }
    }
    if (env_text("BRILLIANCE_MODEL_SPECULATION") == "off")
        disable_speculation("BRILLIANCE_MODEL_SPECULATION");
    if (const std::string lp = env_text("BRILLIANCE_MODEL_LINK_PROBE"); !lp.empty())
        set("--link-probe", lp, "BRILLIANCE_MODEL_LINK_PROBE");
    if (env_text("BRILLIANCE_MODEL_PLAN_ONLY") == "1") {
        drop("--plan-only");
        args->push_back("--plan-only");
        (*given)["--plan-only"] = "environment (BRILLIANCE_MODEL_PLAN_ONLY)";
    }
    if (!model_path_for_.empty() && name == model_path_for_) {
        drop("--model-revision");
        set("--model", env_text("BRILLIANCE_MODEL_PATH"), "BRILLIANCE_MODEL_PATH");
    } else if (const auto p = local_paths_.find(name); p != local_paths_.end()) {
        drop("--model-revision");
        set("--model", p->second, "BRILLIANCE_MODEL_PATHS");
    }
}

int Reader::read_memory(const Item& sec, FleetConfig* out) {
    std::vector<Item> items;
    if (int s = children(sec.node, sec.path, &items); s < 0) return s;
    for (const Item& it : items) {
        const std::string& k = it.key;
        if (k == "host-mib") {
            if (int s = integer(it, 1, kMaxMib, &out->host_mib); s < 0) return s;
            continue;
        }
        if (k == "disk-tier") {
            if (int s = scalar_text(it, &out->disk_tier); s < 0) return s;
            continue;
        }
        if (k == "pinned-numa-node") {
            /* A node number of the mbind mask's width, the device layer's bound; whether the host
             * has that many nodes is a placement question the kernel answers, not a load error. */
            int64_t node = 0;
            if (int s = integer(it, 0, 1023, &node); s < 0) return s;
            out->pinned_numa_node = (int)node;
            continue;
        }
        if (k == "pinned-numa-policy") {
            std::string pol;
            if (int s = scalar_text(it, &pol); s < 0) return s;
            if (pol == "prefer") out->pinned_numa_bind = false;
            else if (pol == "bind") out->pinned_numa_bind = true;
            else return fail(it.node, it.path + ": expected prefer or bind");
            continue;
        }
        /* The upper bound is the device's own ceiling on queues a card holds ahead of its streams
         * (fleet.cpp kMaxQueuesAhead); a card holds no more whatever this says. */
        if (k == "queue-reserve") {
            if (int s = integer(it, 1, 24, &out->queue_reserve); s < 0) return s;
            continue;
        }
        if (k == "card-headroom-mib") {
            if (int s = card_map(it, &out->card_headroom_mib); s < 0) return s;
            continue;
        }
        if (!in(kMemoryFlagKeys, k)) {
            std::vector<std::string> valid = as_vector(kMemoryFlagKeys);
            valid.push_back("host-mib");
            valid.push_back("disk-tier");
            valid.push_back("card-headroom-mib");
            valid.push_back("pinned-numa-node");
            valid.push_back("pinned-numa-policy");
            valid.push_back("queue-reserve");
            return refuse_key(it, "memory", "memory", valid);
        }
        if (int s = flag_args(it, &memory_args_); s < 0) return s;
        shared_given_[flags_.at(k)->name] = it.path;
    }
    return RAD_OK;
}

int Reader::read_scheduler(const Item& sec, FleetConfig* out) {
    std::vector<Item> items;
    if (int s = children(sec.node, sec.path, &items); s < 0) return s;
    for (const Item& it : items) {
        const std::string& k = it.key;
        int s = RAD_OK;
        if      (k == "load-timeout")  s = duration(it, &out->load_timeout_ms);
        else if (k == "drain-timeout") s = duration(it, &out->drain_timeout_ms);
        else if (k == "swap-hold")     s = duration(it, &out->swap_hold_ms);
        else if (k == "keepalive")     s = duration(it, &out->keepalive_ms);
        else if (k == "stuck-exit")    s = duration(it, &out->stuck_exit_ms);
        else if (k == "warm-up")       s = boolean(it, &out->warm_up);
        else if (k == "max-in-flight") s = integer(it, 1, 4096, &out->max_in_flight);
        else {
            return fail(it.node, "scheduler." + k + " is not a scheduler key" +
                                 suggest(k, { "load-timeout", "drain-timeout", "swap-hold", "keepalive",
                                              "stuck-exit", "warm-up", "max-in-flight" }));
        }
        if (s < 0) return s;
    }
    if (out->keepalive_ms <= 0) return fail(sec.node, "scheduler.keepalive must be above zero");
    if (out->swap_hold_ms > 0 && out->swap_hold_ms >= out->load_timeout_ms)
        return fail(sec.node, "scheduler.swap-hold must be below scheduler.load-timeout");
    return RAD_OK;
}

int Reader::read_card_list(const Item& it, std::vector<int>* out) const {
    out->clear();
    if (scalar(it.node) && str(it.node.val()) == "all") return RAD_OK;
    if (!it.node.is_seq() || it.node.num_children() == 0)
        return fail(it.node, it.path + " takes all or a list of card indices");
    for (Node c : it.node.children()) {
        int64_t idx = 0;
        if (int s = integer({ c, it.path, "cards" }, 0, 63, &idx); s < 0) return s;
        if (std::find(out->begin(), out->end(), (int)idx) != out->end())
            return fail(c, "card " + std::to_string(idx) + " is listed twice");
        out->push_back((int)idx);
    }
    return RAD_OK;
}

/* `plugin-options:`, at the top level or in a model: plugin name -> option key -> a single value.
 * Which plugins and keys exist is not known here; they are checked against the plugins' own
 * declarations once those are loaded (plugin/options.h), so each value keeps its text and line. */
int Reader::read_plugin_options(const Item& sec, bool per_model, PluginOptionSettings* out) {
    std::vector<Item> plugins;
    if (int s = children(sec.node, sec.path, &plugins); s < 0) return s;
    for (const Item& p : plugins) {
        std::vector<Item> keys;
        if (!p.node.is_map())
            return fail(p.node, p.path + " takes a mapping of option keys, as {int8-verify: auto}");
        if (int s = children(p.node, p.path, &keys); s < 0) return s;
        for (const Item& k : keys) {
            PluginOptionSetting set;
            if (int s = scalar_text(k, &set.value); s < 0) return s;
            set.where = where(k.node);
            set.path = k.path;
            set.per_model = per_model;
            (*out)[p.key][k.key] = std::move(set);
        }
    }
    return RAD_OK;
}

int Reader::read_groups(const Item& sec, FleetConfig* out) {
    std::vector<Item> items;
    if (int s = children(sec.node, sec.path, &items); s < 0) return s;
    for (const Item& it : items) {
        std::vector<Item> kinds;
        if (int s = children(it.node, it.path, &kinds); s < 0) return s;
        if (kinds.size() != 1)
            return fail(it.node, it.path + " takes exactly one of together: or exclusive:");
        const Item& k = kinds[0];
        Group g;
        g.name = it.key;
        const std::string& kind = k.key;
        if      (kind == "together")  g.kind = Group::Kind::Together;
        else if (kind == "exclusive") g.kind = Group::Kind::Exclusive;
        else return fail(k.node, k.path + ": a group is together: or exclusive:" + suggest(kind, { "together", "exclusive" }));
        if (!k.node.is_seq() || k.node.num_children() < 2)
            return fail(k.node, k.path + " takes a list of at least two models");
        for (Node m : k.node.children()) {
            if (!scalar(m) || null_val(m)) return fail(m, k.path + " entries are model names");
            const std::string name = str(m.val());
            if (std::find(g.members.begin(), g.members.end(), name) != g.members.end())
                return fail(m, k.path + " lists " + name + " twice");
            g.members.push_back(name);
        }
        out->groups.push_back(std::move(g));
    }
    return RAD_OK;
}

/* A model's (or the defaults') keys, checked against the levels; option values are read later. */
int Reader::read_model_keys(const Item& sec, bool is_defaults, std::vector<Item>* out) {
    if (int s = children(sec.node, sec.path, out); s < 0) return s;
    for (const Item& it : *out) {
        const std::string& k = it.key;
        /* A virtual id's own key (read_virtual); an entry naming a model refuses it in run(). */
        if (k == "pool-spill") {
            if (is_defaults)
                return fail(it.node, "pool-spill: belongs to one virtual id; it cannot be a default");
            continue;
        }
        if (in(kModelFleetKeys, k)) {
            if (is_defaults && k == "aliases") return fail(it.node, "aliases name one model; they cannot be a default");
            if (is_defaults && k == "capabilities")
                return fail(it.node, "capabilities describe one model; they cannot be a default");
            if (is_defaults && k == "pool")
                return fail(it.node, "pool: names the models one virtual id routes among; it "
                                     "cannot be a default");
            if (is_defaults && k == "balance")
                return fail(it.node, "balance: belongs to a virtual id beside its pool:; it "
                                     "cannot be a default");
            if (is_defaults && k == "cards")
                return fail(it.node, "cards under defaults would pin every model; the top-level "
                                     "cards: names the cards the fleet uses");
            if (is_defaults && k == "metadata")
                return fail(it.node, "metadata describes one model; it cannot be a default");
            if (is_defaults && k == "request-defaults")
                return fail(it.node, "request-defaults belong to one model or virtual id; they "
                                     "cannot be a default");
            if (is_defaults && k == "plugin-options")
                return fail(it.node, "plugin-options under defaults has no meaning; the top-level "
                                     "plugin-options: is the server-wide level every model starts "
                                     "from");
            continue;
        }
        std::string m = misplaced(k, "model");
        if (!m.empty()) return fail(it.node, m);
        if (!flags_.count(k)) return fail(it.node, it.path + " is not a key" + suggest(k, model_key_names()));
    }
    return RAD_OK;
}

int Reader::read_virtual(const Item& ent, const std::vector<Item>& own, FleetConfig* out,
                         std::map<std::string, std::string>* taken) {
    VirtualEntry v;
    v.name = ent.key;
    for (const Item& o : own) {
        if (o.key == "aliases") {
            ModelEntry tmp;
            if (int s = read_fleet_key(o, &tmp); s < 0) return s;
            for (const std::string& a : tmp.aliases)
                if (!valid_name(a))
                    return fail(o.node, o.path + ": alias '" + a + "' holds ':' or whitespace");
            v.aliases = std::move(tmp.aliases);
            continue;
        }
        if (o.key == "metadata" || o.key == "request-defaults") {
            ModelEntry tmp;
            if (int s = read_fleet_key(o, &tmp); s < 0) return s;
            if (o.key == "metadata") v.metadata = std::move(tmp.metadata);
            else v.request_defaults = std::move(tmp.request_defaults);
            continue;
        }
        if (o.key == "pool") {
            if (!o.node.is_seq()) return fail(o.node, o.path + " takes a list of model ids");
            for (Node m : o.node.children()) {
                if (!scalar(m) || null_val(m)) return fail(m, o.path + " entries are model ids");
                const std::string name = str(m.val());
                if (name.empty()) return fail(m, o.path + " lists an empty id");
                if (!valid_name(name))
                    return fail(m, o.path + " '" + name + "' holds ':' or whitespace");
                if (std::find(v.members.begin(), v.members.end(), name) != v.members.end())
                    return fail(m, o.path + " lists " + name + " twice");
                v.members.push_back(name);
            }
            continue;
        }
        if (o.key == "balance") {
            if (int s = boolean(o, &v.balance); s < 0) return s;
            continue;
        }
        if (o.key == "pool-spill") {
            if (int s = integer(o, 0, 1000000, &v.spill); s < 0) return s;
            continue;
        }
        return fail(o.node, o.path + " belongs to a model; '" + ent.key + "' names a pool, so it "
                                     "is a virtual id and takes only aliases:, metadata:, "
                                     "request-defaults:, pool:, balance: and pool-spill:");
    }
    if (v.members.empty())
        return fail(ent.node, ent.path + ": a pooled entry names no pool to route among");
    std::vector<std::string> ids{ v.name };
    ids.insert(ids.end(), v.aliases.begin(), v.aliases.end());
    for (const std::string& n : ids) {
        auto [it, fresh] = taken->emplace(n, "'" + v.name + "' (its virtual id)");
        if (!fresh) return fail(ent.node, ent.path + ": '" + n + "' already names " + it->second);
    }
    out->virtuals.push_back(std::move(v));
    return RAD_OK;
}

/* card-headroom-mib's value: a map of card ordinal to MiB, as {0: 4096}. */
int Reader::card_map(const Item& it, std::map<int, int64_t>* out) {
    if (!it.node.is_map())
        return fail(it.node, it.path + " takes a map of card ordinal to MiB, as {0: 4096}");
    std::vector<Item> cards;
    if (int s = children(it.node, it.path, &cards); s < 0) return s;
    for (const Item& c : cards) {
        char* end = nullptr;
        const long card = std::strtol(c.key.c_str(), &end, 10);
        if (c.key.empty() || *end || card < 0 || card > 255)
            return fail(c.node, c.path + ": a card is named by its ordinal, 0 or above");
        int64_t mib = 0;
        if (int s = integer(c, 0, kMaxMib, &mib); s < 0) return s;
        (*out)[(int)card] = mib;
    }
    return RAD_OK;
}

/* `request-defaults:` as the JSON a request carries: each field's value checked for its type and
 * its widest range here, and against the model when a request uses it. */
int Reader::read_request_defaults(const Item& it, std::string* out) {
    std::vector<Item> fields;
    if (int s = children(it.node, it.path, &fields); s < 0) return s;
    Json j = Json::object();
    for (const Item& f : fields) {
        const std::string& k = f.key;
        if (k == "num_inference_steps" || k == "upscale_refine_steps") {
            int64_t n = 0;
            if (int s = integer(f, 1, 1000, &n); s < 0) return s;
            j[k] = n;
        } else if (k == "guidance_scale" || k == "latent_upscale") {
            double d = 0;
            if (int s = number(f, &d); s < 0) return s;
            if (k == "guidance_scale" ? !(d >= 0 && d <= 100) : !(d >= 1 && d <= 16))
                return fail(f.node, f.path + (k == "guidance_scale" ? " must be in [0, 100]"
                                                                    : " must be in [1, 16]"));
            j[k] = d;
        } else if (k == "shift_terminal") {
            double d = 0;
            if (int s = number(f, &d); s < 0) return s;
            if (!(d >= 0 && d < 1)) return fail(f.node, f.path + " must be in [0, 1)");
            j[k] = d;
        } else if (k == "negative_prompt") {
            std::string v;
            if (int s = scalar_text(f, &v); s < 0) return s;
            j[k] = v;
        } else if (k == "size") {
            std::string v;
            if (int s = scalar_text(f, &v); s < 0) return s;
            unsigned w = 0, h = 0;
            char tail = 0;
            if (std::sscanf(v.c_str(), "%ux%u%c", &w, &h, &tail) != 2 || w == 0 || h == 0 ||
                w > 65536 || h > 65536)
                return fail(f.node, f.path + " takes WIDTHxHEIGHT, such as 1024x1024, not '" + v + "'");
            j[k] = std::to_string(w) + "x" + std::to_string(h);
        } else if (k == "sampler" || k == "scheduler") {
            std::string v;
            if (int s = scalar_text(f, &v); s < 0) return s;
            j[k] = v;
        } else if (k == "rebalance") {
            std::string v;
            if (int s = scalar_text(f, &v); s < 0) return s;
            bool b = false;
            if (v == "legacy" || v == "balanced" || v == "detail" || v == "subtle") j[k] = v;
            else if (parse_yaml_bool(v, &b)) j[k] = b;
            else return fail(f.node, f.path + " takes true, false, legacy, balanced, detail or "
                                              "subtle, not '" + v + "'");
        } else if (k == "recommended_steps" || k == "recommended_guidance") {
            const bool steps = k == "recommended_steps";
            if (!f.node.is_seq() || f.node.num_children() != 2)
                return fail(f.node, f.path + " takes [lowest, highest]");
            Json range = Json::array();
            double prev = 0;
            for (Node c : f.node.children()) {
                const Item one{ c, f.path, k };
                double d = 0;
                if (steps) {
                    int64_t n = 0;
                    if (int s = integer(one, 1, 1000, &n); s < 0) return s;
                    range.push_back(n);
                    d = (double)n;
                } else {
                    if (int s = number(one, &d); s < 0) return s;
                    if (!(d >= 0 && d <= 100)) return fail(c, f.path + " must be in [0, 100]");
                    range.push_back(d);
                }
                if (range.size() == 2 && d < prev)
                    return fail(f.node, f.path + ": the lowest is above the highest");
                prev = d;
            }
            j[k] = std::move(range);
        } else if (k == "loras") {
            if (!f.node.is_seq()) return fail(f.node, f.path + " takes a list of {name, weight}");
            Json list = Json::array();
            for (Node a : f.node.children()) {
                if (!a.is_map()) return fail(a, f.path + " entries are {name, weight}");
                std::vector<Item> parts;
                if (int s = children(a, f.path, &parts); s < 0) return s;
                Json one = Json::object();
                for (const Item& p : parts) {
                    if (p.key == "name") {
                        std::string name;
                        if (int s = scalar_text(p, &name); s < 0) return s;
                        one["name"] = name;
                    } else if (p.key == "weight") {
                        double w = 0;
                        if (int s = number(p, &w); s < 0) return s;
                        one["weight"] = w;
                    } else {
                        return fail(p.node, p.path + " is not an adapter key" +
                                                suggest(p.key, { "name", "weight" }));
                    }
                }
                if (!one.contains("name")) return fail(a, f.path + " entries need a name");
                list.push_back(std::move(one));
            }
            j[k] = std::move(list);
        } else {
            return fail(f.node, f.path + " is not a request default" +
                                    suggest(k, as_vector(kRequestDefaults)));
        }
    }
    *out = j.empty() ? "" : j.dump();
    return RAD_OK;
}

int Reader::read_fleet_key(const Item& it, ModelEntry* e) {
    const std::string& k = it.key;
    if (k == "card-headroom-mib") {   /* Brilliance: the model's own, over memory:'s */
        e->card_headroom_mib.clear();
        return card_map(it, &e->card_headroom_mib);
    }
    if (k == "aliases") {
        std::vector<Node> names;
        if (scalar(it.node)) names.push_back(it.node);
        else if (it.node.is_seq()) for (Node c : it.node.children()) names.push_back(c);
        else return fail(it.node, it.path + " takes a name or a list of names");
        for (Node n : names) {
            if (!scalar(n) || null_val(n)) return fail(n, it.path + " entries are names");
            e->aliases.push_back(str(n.val()));
        }
        return RAD_OK;
    }
    if (k == "capabilities") {
        if (!it.node.is_map()) return fail(it.node, it.path + " takes a mapping of capability names");
        const Json caps = to_json(it.node);
        e->capabilities = caps.empty() ? std::string() : caps.dump();
        return RAD_OK;
    }
    if (k == "priority") {
        int64_t p = 0;
        if (int s = integer(it, -1000000, 1000000, &p); s < 0) return s;
        e->priority = (int)p;
        return RAD_OK;
    }
    if (k == "pin") return boolean(it, &e->pin);
    if (k == "preload") {
        std::string v;
        if (int s = scalar_text(it, &v); s < 0) return s;
        if (v == "auto") { e->preload = ModelEntry::Preload::Auto; return RAD_OK; }
        bool b = false;
        if (parse_yaml_bool(v, &b)) {
            e->preload = b ? ModelEntry::Preload::Yes : ModelEntry::Preload::No;
            return RAD_OK;
        }
        return fail(it.node, it.path + " takes auto, true or false, not '" + v + "'");
    }
    if (k == "balance")
        return fail(it.node, it.path + " shares a virtual id's requests among its pool:, and " +
                                 e->name + " names no pool:");
    if (k == "plugin-options") {
        /* Laid over the server-wide level, option by option (build_model starts from it). */
        PluginOptionSettings own;
        if (int s = read_plugin_options(it, true, &own); s < 0) return s;
        for (auto& [plugin, keys] : own)
            for (auto& [key, set] : keys) e->cfg.plugin_options[plugin][key] = std::move(set);
        return RAD_OK;
    }
    if (k == "cards") return read_card_list(it, &e->cards);
    if (k == "ttl") return duration(it, &e->ttl_ms);
    if (k == "metadata") {
        /* Passed through to the card as JSON, never read: only its shape is checked. */
        std::vector<Item> keys;
        if (int s = children(it.node, it.path, &keys); s < 0) return s;
        e->metadata = keys.empty() ? "" : to_json(it.node).dump();
        return RAD_OK;
    }
    if (k == "request-defaults") return read_request_defaults(it, &e->request_defaults);
    if (k == "flex") {
        if (scalar(it.node)) {
            bool on = false;
            if (int s = boolean(it, &on); s < 0) return s;
            e->flex = FlexSpec{};
            if (!on) {
                e->flex.kv_max_tokens = 0;
                e->flex.experts_max_mib = 0;
            }
            return RAD_OK;
        }
        std::vector<Item> parts;
        if (int s = children(it.node, it.path, &parts); s < 0) return s;
        for (const Item& p : parts) {
            const std::string& pk = p.key;
            std::vector<Item> fields;
            if (pk != "kv" && pk != "experts")
                return fail(p.node, p.path + ": flex has kv: and experts:" + suggest(pk, { "kv", "experts" }));
            if (int s = children(p.node, p.path, &fields); s < 0) return s;
            for (const Item& f : fields) {
                const std::string& fk = f.key;
                int s = RAD_OK;
                if (pk == "kv" && fk == "min-tokens")          s = integer(f, 1, INT64_MAX, &e->flex.kv_min_tokens);
                else if (pk == "kv" && fk == "max-tokens")     s = integer(f, 1, INT64_MAX, &e->flex.kv_max_tokens);
                else if (pk == "kv" && fk == "weight") {
                    if ((s = number(f, &e->flex.kv_weight)) == RAD_OK && !(e->flex.kv_weight > 0))
                        return fail(f.node, f.path + " must be above zero");
                }
                else if (pk == "experts" && fk == "min-mib")   s = integer(f, 0, kMaxMib, &e->flex.experts_min_mib);
                else if (pk == "experts" && fk == "max-mib")   s = integer(f, 0, kMaxMib, &e->flex.experts_max_mib);
                else {
                    const std::vector<std::string> c = pk == "kv"
                        ? std::vector<std::string>{ "min-tokens", "max-tokens", "weight" }
                        : std::vector<std::string>{ "min-mib", "max-mib" };
                    return fail(f.node, f.path + " is not a key" + suggest(fk, c));
                }
                if (s < 0) return s;
            }
        }
        if (e->flex.kv_min_tokens > 0 && e->flex.kv_max_tokens > 0 && e->flex.kv_min_tokens > e->flex.kv_max_tokens)
            return fail(it.node, it.path + ".kv: min-tokens is above max-tokens");
        if (e->flex.experts_min_mib >= 0 && e->flex.experts_max_mib >= 0 && e->flex.experts_min_mib > e->flex.experts_max_mib)
            return fail(it.node, it.path + ".experts: min-mib is above max-mib");
        return RAD_OK;
    }
    if (k == "park") {
        if (scalar(it.node)) {
            std::string v;
            if (int s = scalar_text(it, &v); s < 0) return s;
            e->park = ParkSpec{};
            if      (v == "ram")    e->park.ram = ParkSpec::Ram::Required;
            else if (v == "disk")   e->park.ram = ParkSpec::Ram::Allowed;
            else if (v == "unload") e->park.ram = ParkSpec::Ram::Never;
            else return fail(it.node, it.path + " takes ram, disk, unload or a mapping of "
                                      "{vram, ram, restore, weights}, not '" + v + "'");
            return RAD_OK;
        }
        std::vector<Item> fields;
        if (int s = children(it.node, it.path, &fields); s < 0) return s;
        for (const Item& f : fields) {
            const std::string& fk = f.key;
            std::string v;
            if (fk != "vram" && fk != "ram" && fk != "restore" && fk != "weights")
                return fail(f.node, f.path + ": park has vram:, ram:, restore: and weights:" +
                                        suggest(fk, { "vram", "ram", "restore", "weights" }));
            if (int s = scalar_text(f, &v); s < 0) return s;
            if (fk == "vram") {
                if      (v == "none")    e->park.vram = ParkSpec::Vram::None;
                else if (v == "statics") e->park.vram = ParkSpec::Vram::Statics;
                else {
                    int64_t mib = 0;
                    if (integer(f, 1, kMaxMib, &mib) < 0)
                        return fail(f.node, f.path + " takes none, statics or a size in MiB");
                    e->park.vram = ParkSpec::Vram::Mib;
                    e->park.vram_mib = mib;
                }
            } else if (fk == "restore") {
                if      (v == "auto") e->park.restore = ParkSpec::Restore::Auto;
                else if (v == "full") e->park.restore = ParkSpec::Restore::Full;
                else if (v == "live") e->park.restore = ParkSpec::Restore::Live;
                else return fail(f.node, f.path + " takes auto, full or live, not '" + v + "'");
            } else if (fk == "weights") {
                if      (v == "container") e->park.weights = ParkSpec::Weights::Container;
                else if (v == "ram")       e->park.weights = ParkSpec::Weights::Ram;
                else return fail(f.node, f.path + " takes container or ram, not '" + v + "'");
            } else {
                if      (v == "required") e->park.ram = ParkSpec::Ram::Required;
                else if (v == "allowed")  e->park.ram = ParkSpec::Ram::Allowed;
                else if (v == "never")    e->park.ram = ParkSpec::Ram::Never;
                else return fail(f.node, f.path + " takes required, allowed or never, not '" + v + "'");
            }
        }
        return RAD_OK;
    }
    return RAD_E_INVAL;
}

/* `keys` is the defaults with the model's own keys over them. */
int Reader::build_model(const std::string& name, Node at, const std::vector<Item>& keys, ModelEntry* e) {
    e->name = name;
    e->cfg.plugin_options = server_plugin_options_;
    std::vector<const Item*> options;
    for (const Item& it : keys) {
        if (!in(kModelFleetKeys, it.key)) options.push_back(&it);
        else if (int s = read_fleet_key(it, e); s < 0) return s;
    }
    std::sort(options.begin(), options.end(),
              [](const Item* a, const Item* b) { return a->key < b->key; });

    /* A model stating either half of the card pair replaces the memory level's pair. */
    bool own_card = false;
    for (const Item* it : options) own_card |= it->key == "gpu-memory-mib" || it->key == "gpu-headroom-mib";
    std::vector<std::string> args = shared_args_;
    std::map<std::string, std::string> given = shared_given_;
    for (size_t i = 0; i < memory_args_.size();) {
        const std::string& f = memory_args_[i];
        const bool takes = flags_.at(f.substr(2))->arg != nullptr;
        const size_t n = takes ? 2 : 1;
        if (own_card && (f == "--gpu-memory-mib" || f == "--gpu-headroom-mib")) given.erase(f);
        else args.insert(args.end(), memory_args_.begin() + (long)i, memory_args_.begin() + (long)(i + n));
        i += n;
    }
    args.push_back("--served-model-name");
    args.push_back(name);
    given["--served-model-name"] = "models." + name;
    for (const Item* it : options) {
        if (int s = flag_args(*it, &args); s < 0) return s;
        given[flags_.at(it->key)->name] = it->path;
    }
    model_overrides(name, &args, &given);
    /* BRILLIANCE_MODEL_ADAPTER: the file replaces the looper-adapter: this model already sets, in
     * whichever plugin's options set it (the Looper's qwen4exp_fp8). */
    if (const auto a = adapter_for_.find(name); a != adapter_for_.end()) {
        bool replaced = false;
        for (auto& [plugin, keys] : e->cfg.plugin_options) {
            const auto k = keys.find("looper-adapter");
            if (k == keys.end()) continue;
            k->second.value = a->second;
            k->second.where = "environment";
            k->second.path = "BRILLIANCE_MODEL_ADAPTER";
            k->second.per_model = true;
            replaced = true;
        }
        if (!replaced)
            return fail(at, "BRILLIANCE_MODEL_ADAPTER gives models." + name + " an adapter file, and it "
                            "sets no looper-adapter: under plugin-options to replace");
    }

    // A built-in reference is local only. Resolve after overrides, including
    // for direct --config launches and models loaded later from Sandbox.
    auto portable = [&](std::string& value) -> int {
        constexpr char prefix[] = "brl://hf/";
        if (value.rfind(prefix, 0) != 0) return RAD_OK;
        const auto relative = value.substr(sizeof(prefix) - 1);
        const auto root = hf_default_download_dir();
        /* A direct launch has one cache root (hf_default_download_dir) and no manager settings,
         * aliases or fallback roots. The manager resolves the same syntax over its stores before
         * handing concrete paths to the engine. */
        if (root.empty() || !valid_portable_relative(relative))
            return fail(at, "Invalid local model reference or missing BRILLIANCE_HF_CACHE for " + value);
        value = root + "/" + relative;
        return RAD_OK;
    };
    for (size_t i = 1; i < args.size(); ++i) {
        const auto& flag = args[i - 1];
        if (flag == "--model" || flag == "--draft-model" || flag == "--weight-sidecar" ||
            flag == "--override-chat-template") {
            if (int s = portable(args[i]); s < 0) return s;
        }
    }
    for (auto& [plugin, opts] : e->cfg.plugin_options) {
        if (auto it = opts.find("looper-adapter"); it != opts.end())
            if (int s = portable(it->second.value); s < 0) return s;
    }
    std::vector<std::string> argv_store{ "radiance" };
    argv_store.insert(argv_store.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& a : argv_store) argv.push_back(a.data());
    argv.push_back(nullptr);
    Config cfg;
    if (config_parse((int)argv_store.size(), argv.data(), &cfg, dry_run_) != RAD_OK) {
        return fail(at, "models." + name + " refused by the line above (YAML keys are the options it names, "
                        "without the leading --)");
    }
    /* config_parse records every option it read as given on the command line; they came from the
     * file, so each takes its YAML path. Options it filled from the environment keep that source. */
    for (auto& [flag, src] : cfg.given) {
        auto g = given.find(flag);
        if (g != given.end() && src == "command line") src = g->second;
    }
    e->args = std::move(args);
    cfg.plugin_options = std::move(e->cfg.plugin_options);
    e->cfg = std::move(cfg);
    return RAD_OK;
}

int Reader::run(FleetConfig* out) {
    std::vector<Item> top;
    const Node root = tree_.crootref();
    if (root.is_stream() && root.num_children() != 1)
        return fail(root, "the file must hold exactly one YAML document");
    const Node doc = root.is_stream() ? root.first_child() : root;
    if (int s = children(doc, "", &top); s < 0) return s;

    const Item* defaults = nullptr;
    const Item* models = nullptr;
    for (const Item& it : top) {
        const std::string& k = it.key;
        int s = RAD_OK;
        if      (k == "server")    s = read_server(it, out);
        else if (k == "memory")    s = read_memory(it, out);
        else if (k == "scheduler") s = read_scheduler(it, out);
        else if (k == "cards")     s = read_card_list(it, &out->cards);
        else if (k == "groups")    s = read_groups(it, out);
        else if (k == "plugin-options") s = read_plugin_options(it, false, &server_plugin_options_);
        else if (k == "defaults")  defaults = &it;
        else if (k == "models")    models = &it;
        else if (k.starts_with("x-")) continue;
        else return refuse_key(it, "top", "top-level", as_vector(kTopKeys));
        if (s < 0) return s;
    }
    if (int s = server_overrides(); s < 0) return s;
    if (!models) return fail(doc, "no models: section; the file must name at least one model");

    std::vector<Item> base;
    if (defaults)
        if (int s = read_model_keys(*defaults, true, &base); s < 0) return s;

    std::vector<Item> entries;
    if (int s = children(models->node, models->path, &entries); s < 0) return s;
    if (entries.empty()) return fail(models->node, "models: names no model");
    if (int s = model_target(*models, entries); s < 0) return s;

    std::map<std::string, std::string> taken;   /* name or alias -> the model it names */
    for (const Item& ent : entries) {
        const std::string& name = ent.key;
        if (!valid_name(name))
            return fail(ent.node, "'" + name + "' cannot be a model id: ids are non-empty and hold no ':' "
                                  "(reserved for base:adapter) and no whitespace");
        std::vector<Item> own;
        if (int s = read_model_keys(ent, false, &own); s < 0) return s;
        /* An entry naming a `pool:` is a virtual id: it configures no engine and routes among
         * the pooled models (docs/MULTIMODEL.md §8.5). */
        bool pooled = false, spill = false;
        for (const Item& o : own) {
            pooled |= o.key == "pool";
            spill |= o.key == "pool-spill";
        }
        if (spill && !pooled)
            return fail(ent.node, ent.path + ": pool-spill: spills a pool's requests; '" + name +
                                  "' names no pool:");
        if (pooled) {
            if (int s = read_virtual(ent, own, out, &taken); s < 0) return s;
            continue;
        }
        std::vector<Item> merged;
        for (const Item& d : base)
            if (std::none_of(own.begin(), own.end(), [&](const Item& o) { return o.key == d.key; }))
                merged.push_back(d);
        merged.insert(merged.end(), own.begin(), own.end());

        ModelEntry e;
        if (int s = build_model(name, ent.node, merged, &e); s < 0) return s;
        std::vector<std::string> ids{ name };
        ids.insert(ids.end(), e.aliases.begin(), e.aliases.end());
        for (const std::string& n : ids) {
            if (!valid_name(n))
                return fail(ent.node, "models." + name + ": alias '" + n + "' holds ':' or whitespace");
            auto [it, fresh] = taken.emplace(n, name);
            if (!fresh)
                return fail(ent.node, "models." + name + ": '" + n + "' already names model " + it->second);
        }
        out->models.push_back(std::move(e));
    }
    /* A file of only virtual ids has nothing to load: every other part of the fleet reads
     * models.front() at least (operator_ok does), so refuse the degenerate file at load. */
    if (out->models.empty())
        return fail(models->node, "models: configures no model; a virtual id needs a model to route to");

#if defined(_WIN32)
    os::select_fleet_home(out->models);
#endif

    /* A model's own cards are among the fleet's and are enough for its ranks. */
    for (const ModelEntry& e : out->models) {
        if (e.cards.empty()) continue;
        for (int c : e.cards)
            if (!out->cards.empty() &&
                std::find(out->cards.begin(), out->cards.end(), c) == out->cards.end())
                return fail(doc, "models." + e.name + ".cards lists " + std::to_string(c) +
                                 ", which the top-level cards: leaves out");
        if (std::max(e.cfg.tp, 1) > (int)e.cards.size())
            return fail(doc, "models." + e.name + ": tp " + std::to_string(std::max(e.cfg.tp, 1)) +
                             " needs that many cards and its cards: lists " +
                             std::to_string(e.cards.size()));
    }

    std::map<std::pair<std::string, std::string>, Group::Kind> pairs;
    for (const Group& g : out->groups) {
        for (const std::string& m : g.members)
            if (const ModelEntry* me = out->find(m); !me || me->name != m)
                return fail(doc, "groups." + g.name + " names '" + m + "', which is not a model id");
        for (size_t i = 0; i < g.members.size(); ++i)
            for (size_t j = i + 1; j < g.members.size(); ++j) {
                auto key = std::minmax(g.members[i], g.members[j]);
                auto [it, fresh] = pairs.emplace(key, g.kind);
                if (!fresh && it->second != g.kind)
                    return fail(doc, "groups: " + key.first + " and " + key.second +
                                     " are in both a together and an exclusive group");
            }
    }
    /* Pool members are real models: find() resolves aliases too, so the name compare below
     * refuses a member named by alias, and a member naming a virtual id or an unknown name
     * resolves to no model at all. */
    for (const VirtualEntry& v : out->virtuals)
        for (const std::string& m : v.members)
            if (const ModelEntry* me = out->find(m); !me || me->name != m)
                return fail(doc, "models." + v.name + ".pool names '" + m +
                                 "', which is not a model id");

    auto find_virtual = [&](const std::string& id) -> const VirtualEntry* {
        for (const VirtualEntry& v : out->virtuals) {
            if (v.name == id) return &v;
            if (std::find(v.aliases.begin(), v.aliases.end(), id) != v.aliases.end()) return &v;
        }
        return nullptr;
    };

    /* A speech model's aligner names another model or virtual pool of this fleet. */
    for (const ModelEntry& e : out->models) {
        if (e.cfg.aligner.empty()) continue;
        const ModelEntry* ae = out->find(e.cfg.aligner);
        if (!ae && !find_virtual(e.cfg.aligner))
            return fail(doc, "models." + e.name + ".aligner names '" + e.cfg.aligner +
                             "', which is neither a model id nor a virtual pool");
        if (ae == &e)
            return fail(doc, "models." + e.name + ".aligner cannot name itself");
    }

    /* Disaggregated prefill: prefill-model may name another real model or a virtual pool of
     * data-parallel prefill replicas in the same fleet. */
    for (const ModelEntry& e : out->models) {
        if (e.cfg.prefill_model.empty()) continue;
        std::vector<const ModelEntry*> targets;
        if (const ModelEntry* pe = out->find(e.cfg.prefill_model)) {
            targets.push_back(pe);
        } else {
            const VirtualEntry* ve = find_virtual(e.cfg.prefill_model);
            if (!ve)
                return fail(doc, "models." + e.name + ".prefill-model names '" +
                                 e.cfg.prefill_model +
                                 "', which is neither a model id nor a virtual pool");
            for (const std::string& m : ve->members)
                if (const ModelEntry* me = out->find(m)) targets.push_back(me);
        }
        for (const ModelEntry* pe : targets) {
            if (pe == &e)
                return fail(doc, "models." + e.name + ".prefill-model cannot name itself");
            if (pe->cfg.handoff_pool_mib <= 0)
                RAD_WARN("models.%s.prefill-model names '%s', which has no handoff-pool-mib "
                         "configured; prompts will be computed on '%s' instead",
                         e.name.c_str(), pe->name.c_str(), e.name.c_str());
            if (pe->cfg.max_ctx > 0 && e.cfg.max_ctx > 0 && pe->cfg.max_ctx < e.cfg.max_ctx)
                RAD_WARN("models.%s.prefill-model '%s' has max-model-len %lld, smaller than "
                         "'%s''s %lld; prompts past %lld tokens will fall back to '%s'",
                         e.name.c_str(), pe->name.c_str(), (long long)pe->cfg.max_ctx,
                         e.name.c_str(), (long long)e.cfg.max_ctx, (long long)pe->cfg.max_ctx,
                         e.name.c_str());
        }
    }
    return RAD_OK;
}

}  // namespace

const ModelEntry* FleetConfig::find(const std::string& n) const {
    for (const ModelEntry& m : models) {
        if (m.name == n) return &m;
        for (const std::string& a : m.aliases)
            if (a == n) return &m;
    }
    return nullptr;
}

std::vector<std::string> level_keys(const std::string& level) {
    if (level == "server") return as_vector(kServerKeys);
    if (level == "memory") return as_vector(kMemoryFlagKeys);
    return {};
}

bool parse_duration_ms(const std::string& s, int64_t* out_ms) {
    size_t i = 0;
    while (i < s.size() && std::isdigit((unsigned char)s[i])) ++i;
    if (i == 0 || i > 12) return false;
    const int64_t n = std::stoll(s.substr(0, i));
    const std::string unit = s.substr(i);
    int64_t mul = 0;
    if      (unit == "ms")                 mul = 1;
    else if (unit == "s" || unit.empty())  mul = 1000;
    else if (unit == "m")                  mul = 60 * 1000;
    else if (unit == "h")                  mul = 3600 * 1000;
    else return false;
    /* Keep duration * 1e6 well inside signed int64_t nanoseconds (steady_clock::duration). */
    constexpr int64_t kMaxDurationMs = 100LL * 365 * 24 * 3600 * 1000;
    if (n > kMaxDurationMs / mul) return false;
    *out_ms = n * mul;
    return true;
}

int parse(const std::string& text, const std::string& origin, FleetConfig* out, bool dry_run) {
    ryml::Callbacks cb;
    cb.set_error_basic(&on_basic).set_error_parse(&on_parse).set_error_visit(&on_visit);
    FleetConfig fc;
    fc.path = origin;
    try {
        ryml::EventHandlerTree handler(cb);
        ryml::Parser parser(&handler, ryml::ParserOptions().locations(true));
        ryml::Tree tree(cb);
        /* Editors on Windows can write a UTF-8 byte-order mark. Keep YAML line numbers. */
        ryml::csubstr body = ryml::to_csubstr(text);
        if (body.len >= 3 && (unsigned char)body.str[0] == 0xEF && (unsigned char)body.str[1] == 0xBB &&
            (unsigned char)body.str[2] == 0xBF)
            body = body.sub(3);
        ryml::parse_in_arena(&parser, ryml::to_csubstr(origin), body, &tree);
        /* Guard against YAML billion-laughs alias expansion bombs and excessive nesting before
         * tree.resolve(): walk live nodes from root_id(), capping node count, nesting depth, and
         * alias/merge refs, and rejecting nested aliases inside anchored subtrees. */
        if (!tree.empty()) {
            constexpr size_t kMaxNodes = 65536;
            constexpr size_t kMaxRefs = 256;
            constexpr size_t kMaxDepth = 128;
            if (tree.size() > kMaxNodes)
                throw YamlError{ "YAML document exceeds 65536 nodes", ryml::npos };
            size_t n_refs = 0;
            size_t visited = 0;
            std::vector<size_t> order;
            order.reserve(tree.size());
            std::vector<std::pair<size_t, size_t>> stack;
            stack.push_back({ tree.root_id(), 0 });
            while (!stack.empty()) {
                const auto [id, depth] = stack.back();
                stack.pop_back();
                if (++visited > kMaxNodes)
                    throw YamlError{ "YAML document exceeds 65536 nodes", ryml::npos };
                if (depth > kMaxDepth)
                    throw YamlError{ "YAML document exceeds maximum nesting depth (128)",
                                     ryml::npos };
                order.push_back(id);
                const bool is_ref = tree.is_val_ref(id) || tree.is_key_ref(id) ||
                                    (tree.has_key(id) && tree.key(id) == "<<");
                if (is_ref) {
                    ++n_refs;
                    if (n_refs > kMaxRefs)
                        throw YamlError{ "YAML document exceeds 256 alias/merge references",
                                         ryml::npos };
                    /* Disallow an alias/merge on an anchored node itself (e.g., `&a *b`) or
                     * inside an anchored ancestor (exponential fanout). */
                    for (size_t p = id; p != ryml::NONE; p = tree.parent(p)) {
                        if (tree.has_key_anchor(p) || tree.has_val_anchor(p))
                            throw YamlError{ "nested YAML alias inside an anchored block is not "
                                             "allowed", ryml::npos };
                    }
                }
                for (size_t ch = tree.first_child(id); ch != ryml::NONE; ch = tree.next_sibling(ch))
                    stack.push_back({ ch, depth + 1 });
            }
            /* Bound single-level fanout (large anchor referenced many times) before tree.resolve()
             * allocates expanded nodes. */
            if (n_refs > 0) {
                std::vector<size_t> sub_size(tree.capacity(), 1);
                for (size_t i = order.size(); i-- > 0;) {
                    const size_t id = order[i];
                    size_t total = 1;
                    for (size_t ch = tree.first_child(id); ch != ryml::NONE;
                         ch = tree.next_sibling(ch))
                        if (ch < sub_size.size()) total += sub_size[ch];
                    if (id < sub_size.size()) sub_size[id] = total;
                }
                std::map<std::string, size_t> anchors;
                for (size_t id : order) {
                    if (id >= sub_size.size()) continue;
                    if (tree.has_val_anchor(id)) {
                        const std::string name = str(tree.val_anchor(id));
                        anchors[name] = std::max(anchors[name], sub_size[id]);
                    }
                    if (tree.has_key_anchor(id)) {
                        const std::string name = str(tree.key_anchor(id));
                        anchors[name] = std::max(anchors[name], sub_size[id]);
                    }
                }
                size_t projected = tree.size();
                auto add_ref = [&](ryml::csubstr ref) {
                    const auto it = anchors.find(str(ref));
                    if (it == anchors.end()) return;
                    if (it->second > kMaxNodes || projected > kMaxNodes - it->second)
                        throw YamlError{ "expanded YAML document exceeds 65536 nodes", ryml::npos };
                    projected += it->second;
                };
                for (size_t id : order) {
                    if (tree.is_val_ref(id)) add_ref(tree.val_ref(id));
                    if (tree.is_key_ref(id)) add_ref(tree.key_ref(id));
                }
            }
        }
        /* Anchors, aliases and `<<` merge keys, so a file can share a block between models. */
        tree.resolve();
        if (tree.size() > 65536)
            throw YamlError{ "expanded YAML document exceeds 65536 nodes", ryml::npos };
        if (tree.empty() || !tree.crootref().has_children()) {
            RAD_ERR("%s: the file is empty; it must name at least one model under models:", origin.c_str());
            return RAD_E_INVAL;
        }
        Reader r(origin, parser, tree, dry_run);
        if (int s = r.run(&fc); s < 0) return s;
    } catch (const YamlError& e) {
        if (e.line != ryml::npos) RAD_ERR("%s:%zu: %s", origin.c_str(), e.line + 1, e.what());
        else                      RAD_ERR("%s: %s", origin.c_str(), e.what());
        return RAD_E_INVAL;
    } catch (const Json::exception& e) {
        RAD_ERR("%s: %s", origin.c_str(), e.what());
        return RAD_E_INVAL;
    }
    *out = std::move(fc);
    return RAD_OK;
}

/* Brilliance: a relative `expert-profile:` names a file beside the configuration, so a profile
 * shipped with its expert profile (win\profiles) finds it from any working directory. An absolute
 * path, or a configuration with no folder part, is left as it is. The flag list (`args`) carries
 * the resolved path too, so the engine and a reload see the same file. */
void resolve_beside(const std::string& path, FleetConfig* fc) {
    const size_t cut = path.find_last_of("/\\");
    if (cut == std::string::npos) return;
    const std::string dir = path.substr(0, cut + 1);
    auto relative = [](const std::string& p) {
        if (p.empty() || p[0] == '/' || p[0] == '\\') return false;
        return !(p.size() >= 2 && p[1] == ':');
    };
    for (ModelEntry& m : fc->models) {
        if (!relative(m.cfg.expert_profile)) continue;
        const std::string was = m.cfg.expert_profile;
        m.cfg.expert_profile = dir + was;
        for (size_t i = 0; i + 1 < m.args.size(); ++i)
            if (m.args[i] == "--expert-profile" && m.args[i + 1] == was) m.args[i + 1] = m.cfg.expert_profile;
    }
}

int load(const std::string& path, FleetConfig* out) {
    std::string text;
    if (!read_file_bytes(path, &text)) {
        RAD_ERR("%s: cannot read the configuration: %s", path.c_str(), std::strerror(errno));
        return RAD_E_INVAL;
    }
    RAD_TRY(parse(text, path, out));
    resolve_beside(path, out);
    return RAD_OK;
}

/* ------------------------------------------------------------------ the key reference */

namespace {

void print_keys(FILE* to, const std::vector<const ConfigFlag*>& flags, const char* indent) {
    for (const ConfigFlag* f : flags) {
        const char* name = f->name;
        while (*name == '-') ++name;
        char left[64];
        snprintf(left, sizeof left, "%s%s: %s", indent, name, f->arg ? f->arg : "true|false");
        std::string help;
        for (const char* p = f->help; *p; ++p) {
            help += *p;
            if (*p != '\n') continue;
            help.append(39, ' ');
            while (p[1] == ' ') ++p;
        }
        fprintf(to, "%-38s %s\n", left, help.c_str());
    }
}

}  // namespace

void print_reference(FILE* to) {
    size_t n = 0;
    const ConfigFlag* f = config_flags(&n);
    std::vector<const ConfigFlag*> server, memory, model;
    for (size_t i = 0; i < n; ++i) {
        const char* name = f[i].name;
        while (*name == '-') ++name;
        bool replaced = false;
        for (const Replaced& r : kReplaced) replaced |= !std::strcmp(name, r.flag);
        if (replaced) continue;
        if (in(kServerKeys, name))          server.push_back(&f[i]);
        else if (in(kMemoryFlagKeys, name)) memory.push_back(&f[i]);
        else                                model.push_back(&f[i]);
    }
    fprintf(to,
        "usage: radiance --config FILE [--check]\n"
        "\n"
        "  --config FILE   the YAML file naming every model this process serves (docs/MULTIMODEL.md)\n"
        "  --check         read and validate the file, print what it configures, serve nothing\n"
        "\n"
        "The file's levels, and the keys each takes:\n\n"
        "server:\n"
        "  log: info|debug|trace                the log level\n"
        "  capabilities-cache: FILE             what each model did when it last opened, so a\n"
        "                                       restart can describe it before it loads again\n");
    print_keys(to, server, "  ");
    fprintf(to,
        "\ncards: all | [N, ...]                  the cards models may use\n"
        "\nmemory:\n"
        "  host-mib: N                          pinned host RAM the process may hold\n"
        "  queue-reserve: N                     hardware queues reserved on each selected card at\n"
        "                                       load time, 1 to 24 (auto: up to 8, capped to each\n"
        "                                       card's usable compute HQDs). Each costs about 41 MiB\n"
        "                                       of the card; lower it to give a model claiming a whole\n"
        "                                       card the room, and do not exceed the card's HQDs\n"
        "  disk-tier: DIR                       the prefix-cache disk tier and park files\n"
        "  pinned-numa-node: N                  prefer this NUMA node for pinned host memory\n"
        "                                       (default: the node nearest each card)\n"
        "  pinned-numa-policy: prefer|bind      mbind policy for pinned host memory (prefer): bind\n"
        "                                       uses MPOL_BIND so clean page cache is reclaimed on\n"
        "                                       the target node instead of spilling to a remote node\n");
    print_keys(to, memory, "  ");
    fprintf(to,
        "\nscheduler:\n"
        "  load-timeout: DURATION               how long a request waits for its model (default 120s)\n"
        "  drain-timeout: DURATION              how long a model being evicted may finish requests (30s)\n"
        "  swap-hold: DURATION                  a busy model is kept until idle before a swap, up to this long\n"
        "                                       into the waiting model's wait (below load-timeout; 0: quantum alone)\n"
        "  keepalive: DURATION                  SSE comment interval while a request waits (10s)\n"
        "  stuck-exit: DURATION                 an engine with work in flight that advances nothing this long\n"
        "                                       ends the process (60s; 0 never)\n"
        "  warm-up: true|false                  fill free VRAM, then host RAM, with models at start (true)\n"
        "  max-in-flight: N                     live concurrency cap (<= max-num-seqs; tunable via admin API)\n"
        "\nplugin-options:                        settings the plugins declare (rad-info --plugins lists them),\n"
        "  PLUGIN: {KEY: VALUE, ...}            server-wide; a model's own plugin-options override them\n"
        "\ndefaults:                              any model key, merged under every model\n"
        "\nmodels:\n"
        "  NAME:                                the model id requests name\n"
        "    aliases: [NAME, ...]               more ids for this model\n"
        "    capabilities: {KEY: VALUE, ...}    what its card reports before it first opens\n"
        "    metadata: {KEY: VALUE}             your own notes on the model, any YAML values;\n"
        "                                       its /v1/models card carries them as JSON, and\n"
        "                                       radiance never reads them\n"
        "    request-defaults: {FIELD: VALUE}   image and video request fields a request that\n"
        "                                       leaves them out gets: num_inference_steps,\n"
        "                                       guidance_scale, size, loras: [{name, weight}],\n"
        "                                       rebalance, sampler, scheduler, shift_terminal,\n"
        "                                       negative_prompt, latent_upscale,\n"
        "                                       upscale_refine_steps;\n"
        "                                       recommended_steps and recommended_guidance\n"
        "                                       ([lowest, highest]) replace the card's own\n"
        "    pool: [ID, ...]                    no model file: a virtual id. A request naming it\n"
        "                                       goes to whichever listed model is resident;\n"
        "                                       when none is, the list is a preference order\n"
        "                                       for what to load: the first that fits beside\n"
        "                                       busy models, else the first. Takes only aliases:,\n"
        "                                       metadata:, request-defaults:, balance: and\n"
        "                                       pool-spill: beside it\n"
        "    balance: true|false                with pool: the resident member with the fewest\n"
        "                                       requests in flight answers, the earlier listed on\n"
        "                                       a tie (false: the earliest resident one answers)\n"
        "    pool-spill: N                      a resident member holding N requests sends new\n"
        "                                       ones to another that is free (0: never, default)\n"
        "    priority: N                        higher keeps VRAM and takes flex from lower\n"
        "    pin: true|false                    never leaves VRAM\n"
        "    preload: auto|true|false           load before the listener opens (auto: pinned or lone model)\n"
        "    cards: all | [N, ...]              the cards this model may be placed on (all)\n"
        "    plugin-options: {PLUGIN: {KEY: VALUE, ...}}  plugin settings for this model, over the server-wide ones\n"
        "    ttl: DURATION                      park after this long without requests\n"
        "    flex: true|false | {kv: {min-tokens, max-tokens, weight}, experts: {min-mib, max-mib}}\n"
        "    park: ram|disk|unload | {vram: none|statics|MIB, ram: required|allowed|never, restore: auto|full|live}\n");
    print_keys(to, model, "    ");
    fprintf(to,
        "\ngroups:\n"
        "  NAME: {together: [A, B, ...]}        loaded and parked together\n"
        "  NAME: {exclusive: [A, B, ...]}       never resident at the same time\n"
        "\nDurations are 250ms, 30s, 30m or 2h. Top-level keys starting with x- are ignored.\n");
}

/* ------------------------------------------------------------------ the migration hint */

namespace {

/* Plain when YAML would read it back as the same string, double-quoted otherwise. */
std::string yaml_scalar(const std::string& v) {
    bool plain = !v.empty();
    for (unsigned char ch : v)
        if (!(std::isalnum(ch) || ch == '_' || ch == '.' || ch == '/' || ch == '-' || ch == '+' || ch == '='))
            plain = false;
    if (plain && (v[0] == '-' || v == "true" || v == "false" || v == "null")) plain = false;
    if (plain) return v;
    std::string q = "\"";
    /* A double-quoted scalar folds a raw line break into a space: control characters go escaped. */
    for (char ch : v) {
        if      (ch == '\n') q += "\\n";
        else if (ch == '\t') q += "\\t";
        else if (ch == '\r') q += "\\r";
        else {
            if (ch == '"' || ch == '\\') q += '\\';
            q += ch;
        }
    }
    return q + "\"";
}

}  // namespace

std::string yaml_from_args(int argc, char** argv) {
    size_t n = 0;
    const ConfigFlag* f = config_flags(&n);
    std::map<std::string, const ConfigFlag*> table;
    for (size_t i = 0; i < n; ++i) table[f[i].name] = &f[i];

    struct Kv { std::string key; std::vector<std::string> vals; bool sw = false; bool json = false; };
    std::vector<Kv> server, memory, model;
    std::string name, log;
    auto put = [](std::vector<Kv>& to, const std::string& k, const std::string* v) {
        for (Kv& e : to)
            if (e.key == k) { if (v) e.vals.push_back(*v); return; }
        to.push_back({ k, v ? std::vector<std::string>{ *v } : std::vector<std::string>{}, v == nullptr });
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-v")  { log = "debug"; continue; }
        if (a == "-vv") { log = "trace"; continue; }
        auto t = table.find(a);
        if (t == table.end()) {
            /* Not an option: written as a model key anyway, so loading the file refuses it by name
             * (with the closest key) instead of the setting vanishing. */
            if (a.size() > 2 && a.compare(0, 2, "--") == 0) {
                const bool has_val = i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0;
                const std::string v = has_val ? argv[++i] : std::string("true");
                put(model, a.substr(2), &v);
            }
            continue;
        }
        const std::string key = a.substr(2);
        std::string v;
        const char* bare = t->second->bare;
        const bool alone = bare && (i + 1 >= argc || argv[i + 1][0] == '-');
        if (alone) {
            v = bare;
        } else if (t->second->arg) {
            if (i + 1 >= argc) break;
            v = argv[++i];
        }
        if (key == "served-model-name") { name = v; continue; }
        std::vector<Kv>& to = in(kServerKeys, key) ? server : in(kMemoryFlagKeys, key) ? memory : model;
        /* `true` is written as the switch it was, unquoted. */
        put(to, key, t->second->arg && !(bare && v == "true") ? &v : nullptr);
        /* JSON is YAML's flow style, so a JSON argument is written as it stands, unquoted. */
        if (t->second->arg && !std::strcmp(t->second->arg, "JSON")) {
            const rad::Json j = rad::Json::parse(v, nullptr, false);
            if (!j.is_discarded() && j.is_structured())
                for (Kv& e : to)
                    if (e.key == key) e.json = true;
        }
    }
    if (name.empty()) {
        for (const Kv& e : model)
            if (e.key == "model" && !e.vals.empty()) {
                std::string m = e.vals[0];
                while (!m.empty() && m.back() == '/') m.pop_back();
                const size_t slash = m.rfind('/');
                if (slash != std::string::npos) m = m.substr(slash + 1);
                /* Only a container's extension goes: a checkpoint directory or repo name such as
                 * Qwen3.8-27B-FP8 keeps its dots. */
                if (m.size() > 4 && m.compare(m.size() - 4, 4, ".rad") == 0) m.resize(m.size() - 4);
                name = m;
            }
    }
    if (!valid_name(name)) name = "default";

    std::string y;
    auto emit = [&](const std::vector<Kv>& kvs, const char* indent) {
        for (const Kv& e : kvs) {
            if (e.sw) { y += std::string(indent) + e.key + ": true\n"; continue; }
            if (e.json && e.vals.size() == 1) {
                y += std::string(indent) + e.key + ": " + rad::Json::parse(e.vals[0]).dump() + "\n";
                continue;
            }
            if (e.vals.size() == 1) {
                y += std::string(indent) + e.key + ": " + yaml_scalar(e.vals[0]);
                /* A value an earlier release took and this one refuses is written as given, so
                 * the file says what the command line said, with what replaces it beside it. */
                if (e.key == "kv-cache-dtype") {
                    if (e.vals[0] == "fp8_v4" || e.vals[0] == "k6_v4")
                        y += "   # not served: i8 is the 8-bit cache, bf16 the other";
                    else if (e.vals[0] == "fp8")
                        y += "   # served for few models: i8 is the 8-bit cache of the others";
                }
                y += "\n";
                continue;
            }
            y += std::string(indent) + e.key + ":\n";
            for (const std::string& v : e.vals) y += std::string(indent) + "  - " + yaml_scalar(v) + "\n";
        }
    };
    if (!server.empty() || !log.empty()) {
        y += "server:\n";
        if (!log.empty()) y += "  log: " + log + "\n";
        emit(server, "  ");
    }
    if (!memory.empty()) {
        y += "memory:\n";
        emit(memory, "  ");
    }
    y += "models:\n  " + yaml_scalar(name) + ":\n";
    emit(model, "    ");
    return y;
}

/* ------------------------------------------------------------------ warm reload (fast-loop) */

bool warm_key(const std::string& flag) {
    /* Each is read per step by the scheduler or by the drafting rule on the host, and sizes nothing:
     * Engine::retune checks a new value against what the load sized (the sequence slots, the
     * verify window, the adaptive rule's readback) and refuses one past it. */
    static const char* const kWarm[] = {
        "--max-num-seqs",
        "--draft-depth", "--draft-depth-max", "--draft-depth-min", "--draft-depth-stop",
        "--draft-depth-load", "--draft-depth-load-from", "--draft-depth-load-min",
        "--draft-depth-load-late", "--draft-depth-load-calib", "--draft-depth-load-tok-ms",
        "--draft-depth-load-row-ms", "--draft-depth-load-round-ms", "--draft-depth-load-jump-ms",
        "--draft-suffix", "--draft-suffix-min-match", "--draft-suffix-max", "--draft-suffix-min-score",
    };
    for (const char* k : kWarm)
        if (flag == k) return true;
    return false;
}

ArgDiff diff_args(const std::vector<std::string>& before, const std::vector<std::string>& after) {
    /* A flag list is "--flag [value]" pairs; a word after a flag that is not itself a flag is its
     * value. A flag given twice keeps every value, in order. */
    auto split = [](const std::vector<std::string>& args) {
        std::map<std::string, std::string> m;
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i].rfind("--", 0) != 0) continue;
            const std::string& flag = args[i];
            std::string v;
            if (i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) v = args[++i];
            auto [it, fresh] = m.emplace(flag, v);
            if (!fresh) it->second += "\x1f" + v;
        }
        return m;
    };
    const std::map<std::string, std::string> a = split(before), b = split(after);
    std::set<std::string> keys;
    for (const auto& [k, v] : a) keys.insert(k);
    for (const auto& [k, v] : b) keys.insert(k);
    ArgDiff d;
    for (const std::string& k : keys) {
        const auto ia = a.find(k), ib = b.find(k);
        const bool ha = ia != a.end(), hb = ib != b.end();
        if (ha && hb && ia->second == ib->second) continue;
        auto shown = [](bool has, const std::string& v) {
            if (!has) return std::string("(unset)");
            std::string s = v.empty() ? std::string("(set)") : v;
            for (char& c : s) if (c == '\x1f') c = ',';
            return s;
        };
        (warm_key(k) ? d.warm : d.cold).push_back(k + " " + shown(ha, ha ? ia->second : "") + " -> " +
                                                  shown(hb, hb ? ib->second : ""));
    }
    return d;
}

/* Brilliance: memory.card-headroom-mib, then the model's own card by card (config.h). */
std::map<int, int64_t> card_headroom_for(const std::map<int, int64_t>& level, const ModelEntry& m) {
    std::map<int, int64_t> out = level;
    for (const auto& [c, mib] : m.card_headroom_mib) out[c] = mib;
    return out;
}

std::map<int, int64_t> card_headroom_for(const FleetConfig& fc, const ModelEntry& m) {
    return card_headroom_for(fc.card_headroom_mib, m);
}

const std::vector<int>& cards_for(const FleetConfig& fc, const ModelEntry& m) {
    return m.cards.empty() ? fc.cards : m.cards;
}

std::vector<Config> job_configs(const FleetConfig& fc) {
    std::vector<Config> out;
    for (const ModelEntry& m : fc.models) {
        out.push_back(m.cfg);
        out.back().served_model_name = m.name;
        out.back().ppc_preload = m.preloads(fc.models.size());
        out.back().devices = cards_for(fc, m);
        out.back().card_headroom_mib = card_headroom_for(fc, m);
    }
    return out;
}

int64_t pool_bytes(const Config& cfg) {
    return cfg.host_pool_mib * ((int64_t)1 << 20) * std::max(cfg.tp, 1);
}

void keep_rank_card(FleetConfig* fc, int card) {
    auto keep = [card](std::map<int, int64_t>* by_card) {
        const auto it = by_card->find(card);
        const bool named = it != by_card->end();
        const int64_t mib = named ? it->second : 0;
        by_card->clear();
        if (named) (*by_card)[0] = mib;
    };
    auto own = [](std::vector<int>* list) { if (!list->empty()) list->assign(1, 0); };
    keep(&fc->card_headroom_mib);
    own(&fc->cards);
    for (ModelEntry& m : fc->models) {
        keep(&m.card_headroom_mib);
        own(&m.cards);
        m.cfg.ppc_card = card;
    }
}

}  // namespace rad::fleet
