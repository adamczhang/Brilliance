/* loader.cpp -- dlopen, the ABI gate, the configured hierarchy, and the registration of one
 * plugin's schemas and kernel rows. spec.md §2, §18.
 */
#include "registry.h"
#include "../device/device.h"
#include "../format/encoding.h"
#include "plugin_abi_check.h"

#include <dlfcn.h>
#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <climits>
#include <cerrno>
#include <cstdarg>
#include <cstring>
#if defined(_WIN32)
#include "util/json.h"
#include <filesystem>
#include <fstream>
#include "brt/ppc_rank_win32.h"
#if defined(BRL_BRT_THREADED)
#include "brt/rank_images.h"
#endif
#if defined(BRL_BRT_PPC_TRACE)
#include "brt/ppc_trace_win32.h"
namespace w6_trace = brl::brt::ppc_trace::detail;
#endif
#include "device/transport.h"
#include <windows.h>   /* Brilliance: the PE delay-import table (missing_host_imports) */
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#endif

namespace rad {

namespace {

/* dlsym returns void*; converting it to a function pointer is conditionally supported in
 * standard C++ and works on every target here. The cast is isolated in one place. */
template <class Fn>
Fn dl_fn(void* h, const char* name) {
    dlerror();
    return reinterpret_cast<Fn>(dlsym(h, name));
}

/* Brilliance: a Windows plugin is a DLL. Its stem -- the name --kernels and the shadowing rule
 * use -- is the same as the Linux .so's, and a Windows path may separate with either slash. */
#if defined(_WIN32)
bool is_plugin_file(const std::string& n) {
    return n.size() > 4 && _stricmp(n.c_str() + n.size() - 4, ".dll") == 0;
}
#endif

std::string stem_of(const std::string& path) {
#if defined(_WIN32)
    size_t slash = path.find_last_of("/\\");
#else
    size_t slash = path.find_last_of('/');
#endif
    std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    if (base.size() > 3 && base.compare(base.size() - 3, 3, ".so") == 0)
        base.resize(base.size() - 3);
#if defined(_WIN32)
    else if (base.size() > 4 && _stricmp(base.c_str() + base.size() - 4, ".dll") == 0)
        base.resize(base.size() - 4);
#endif
    if (base.compare(0, 3, "lib") == 0 && base.size() > 3) base.erase(0, 3);
    return base;
}

const char* or_empty(const char* s) { return s ? s : ""; }

#if defined(_WIN32)
/* Brilliance: THE HOST FUNCTIONS A PLUGIN CALLS THAT THIS EXECUTABLE DOES NOT EXPORT, comma-separated.
 * A plugin imports the host ABI from brilliance_host.dll, delay-loaded and answered with whichever
 * executable loaded it (win/cmake/rad_delayload_hook.cpp), so nothing binds those imports at load:
 * an executable missing one fails at the plugin's first call to it, with the delay-load helper's
 * exception, in the middle of a declare or a step. ELF's RTLD_NOW refuses such a plugin at dlopen
 * with the symbol named; this is that check, read from the plugin's delay-import table. */
std::string missing_host_imports(void* handle) {
    const auto* base = static_cast<const uint8_t*>(handle);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(
        base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir =
        nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT];
    std::string missing;
    if (!dir.VirtualAddress) return missing;
    HMODULE exe = GetModuleHandleW(nullptr);
    for (const auto* d = reinterpret_cast<const IMAGE_DELAYLOAD_DESCRIPTOR*>(base + dir.VirtualAddress);
         d->DllNameRVA; ++d) {
        if (_stricmp(reinterpret_cast<const char*>(base + d->DllNameRVA), "brilliance_host.dll") != 0)
            continue;
        for (const auto* t = reinterpret_cast<const IMAGE_THUNK_DATA*>(base + d->ImportNameTableRVA);
             t->u1.AddressOfData; ++t) {
            const bool by_ordinal = IMAGE_SNAP_BY_ORDINAL(t->u1.Ordinal);
            const char* proc = by_ordinal
                ? MAKEINTRESOURCEA(IMAGE_ORDINAL(t->u1.Ordinal))
                : reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + t->u1.AddressOfData)->Name;
            if (GetProcAddress(exe, proc)) continue;
            missing += missing.empty() ? "" : ", ";
            missing += by_ordinal ? "#" + std::to_string(IMAGE_ORDINAL(t->u1.Ordinal)) : proc;
        }
    }
    return missing;
}
#endif

/* Whether a plugin's declared build target list (separated by spaces, commas or semicolons)
 * names this device's architecture. */
bool target_covers(const std::string& declared, const char* arch) {
    for (size_t i = 0; i < declared.size(); ) {
        size_t e = declared.find_first_of(" ,;", i);
        if (e == std::string::npos) e = declared.size();
        if (e > i && declared.compare(i, e - i, arch) == 0) return true;
        i = e + 1;
    }
    return false;
}

const char* param_req_name(int r) {
    switch (r) {
        case RAD_OPTIONAL: return "optional";
        case RAD_REQUIRED: return "required";
        case RAD_DERIVED:  return "derived";
        default:           return "unknown";
    }
}

/* Two schemas for one op are the same when every positional slot means the same thing: parameter
 * keys, types, requiredness (what the selector matches on) and roles (the core reads the first
 * registrant's: a chunk or a capacity named by one plugin applies to every plugin's rows), and
 * operand count, roles and optionality (arguments are positional). Operand names are for
 * diagnostics only (ABI), so "b" and "w_gate" in slot 1 agree. */
bool schema_same(const RadOpSchema& a, const RadOpSchema& b, std::string* diff) {
    if (a.n_params != b.n_params) {
        *diff = fmt("%d parameters vs %d", a.n_params, b.n_params);
        return false;
    }
    for (int i = 0; i < a.n_params; ++i) {
        const RadParamSpec& x = a.params[i];
        const RadParamSpec& y = b.params[i];
        if (std::strcmp(or_empty(x.key), or_empty(y.key)) != 0) {
            *diff = fmt("parameter %d is '%s' vs '%s'", i, or_empty(x.key), or_empty(y.key));
            return false;
        }
        if (x.type != y.type) {
            *diff = fmt("parameter '%s' is %s vs %s", or_empty(x.key), param_kind_name(x.type),
                        param_kind_name(y.type));
            return false;
        }
        if (x.required != y.required) {
            *diff = fmt("parameter '%s' is %s vs %s", or_empty(x.key),
                        param_req_name(x.required), param_req_name(y.required));
            return false;
        }
        if (x.role != y.role) {
            *diff = fmt("parameter '%s' has role %d vs %d", or_empty(x.key), x.role, y.role);
            return false;
        }
    }
    if (a.n_operands != b.n_operands) {
        *diff = fmt("%d operands vs %d", a.n_operands, b.n_operands);
        return false;
    }
    for (int i = 0; i < a.n_operands; ++i) {
        if (a.operands[i].role != b.operands[i].role ||
            a.operands[i].optional != b.operands[i].optional) {
            *diff = fmt("operand %d ('%s' / '%s') has a different role", i,
                        or_empty(a.operands[i].name), or_empty(b.operands[i].name));
            return false;
        }
    }
    return true;
}

}  /* namespace */

/* ------------------------------------------------------------------ diagnostics */
void Registry::err_(const char* f, ...) {
    char msg[2048];
    va_list ap;
    va_start(ap, f);
    vsnprintf(msg, sizeof msg, f, ap);
    va_end(ap);
    set_->load_errors.emplace_back(msg);
    RAD_ERR("%s", msg);
}

/* ------------------------------------------------------------------ staging */
/* dlopen and read the plugin's identity without registering anything. Loading has two phases
 * because the hierarchy is ordered by plugin name, which lives inside the .so: the whole directory
 * is opened before anything registers, and registration order fixes an op's schema. */
int Registry::stage_(const std::string& path, Staged* out) {
    out->path = path;
    out->file = stem_of(path);

    /* RTLD_LOCAL is required: every kernel plugin exports the same symbol names (rad_kernel_count
     * and friends), so with RTLD_GLOBAL the first plugin loaded would answer for all later ones.
     * Symbols are looked up per handle. */
    /* A scan (scan_options) reads declarations only and leaves the device layer alone, which the
     * code mark would bring up. */
    out->code_from = scan_ ? 0 : rad::dev_code_mark();
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    auto* refs = w6_trace::references(set_->plugins);
    if (auto* trace = w6_trace::current(set_->plugins); trace &&
        (!refs || !refs->room() || !trace->before_open(path))) return RAD_E_STATE;
#endif
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    auto* guarded = brl::brt::rank_images::active.load();
    if (guarded && !guarded->before(path)) return RAD_E_STATE;
#endif
    out->handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (refs && out->handle && !refs->acquire(out->handle)) {
        dlclose(std::exchange(out->handle, nullptr)); // invalid accounting is already terminal
        return RAD_E_STATE;
    }
#endif
    out->code_to = scan_ ? 0 : rad::dev_code_mark();
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
    if (guarded && !guarded->opened(out->handle)) {
        unstage_(*out);
        return RAD_E_ABI;
    }
#endif
    if (!out->handle) {
        err_("plugin '%s' failed to load: %s", path.c_str(), or_empty(dlerror()));
        return RAD_E_IO;
    }
#if defined(_WIN32)
    if (!brl::brt::ppc_rank::stage(static_cast<HMODULE>(out->handle))) {
        err_("bound PPC refused staged plugin '%s'", path.c_str());
        unstage_(*out);
        return RAD_E_ABI;
    }
#if defined(BRL_BRT_PPC_TRACE)
    if (auto* trace = w6_trace::current(set_->plugins); trace &&
        (out->handle == GetModuleHandleW(nullptr) || !trace->verify([&] { return refs->observe(); }) ||
         !trace->opened(path, out->handle))) {
        trace->reject();
        unstage_(*out);
        return RAD_E_ABI;
    }
#endif
    if (const std::string missing = missing_host_imports(out->handle); !missing.empty()) {
        err_("plugin '%s' calls host functions this executable does not export (%s) -- refused; "
             "an executable that loads plugins exports the host ABI (brl_win_host_exports)",
             path.c_str(), missing.c_str());
        unstage_(*out);
        return RAD_E_ABI;
    }
#endif

    if (const auto check = check_open_plugin(out->handle); !check) {
        err_("%s", check.message(out->handle, path.c_str()).c_str());
        unstage_(*out);
        return RAD_E_ABI;
    }

    auto info_fn = dl_fn<const RadPluginInfo* (*)(void)>(out->handle, "rad_plugin_info");
    if (!info_fn || !(out->info = info_fn())) {
        err_("plugin '%s' exports no usable rad_plugin_info", path.c_str());
        unstage_(*out);
        return RAD_E_INVAL;
    }
    out->name = out->info->name && out->info->name[0] ? out->info->name : out->file;

    /* Optional: the options radiance.yaml may set on this plugin (rad_abi.h). Copied, so a scan
     * can close the library, and checked here so a plugin whose declarations are unusable is
     * refused at load, not when an operator first names one. */
    const auto opt_n  = dl_fn<RadPluginOptionCountFn>(out->handle, "rad_plugin_option_count");
    const auto opt_at = dl_fn<RadPluginOptionAtFn>(out->handle, "rad_plugin_option_at");
    if ((opt_n != nullptr) != (opt_at != nullptr)) {
        err_("plugin '%s' exports only one of rad_plugin_option_count and rad_plugin_option_at -- "
             "refused", out->name.c_str());
        unstage_(*out);
        return RAD_E_INVAL;
    }
    if (opt_n) {
        const int n = opt_n();
        if (n < 0) {
            err_("plugin '%s' reports a negative option count (%d) -- refused",
                 out->name.c_str(), n);
            unstage_(*out);
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n; ++i) {
            const RadOptionSpec* o = opt_at(i);
            if (!o || !o->key || !o->deflt || o->n_values < 0 || (o->n_values && !o->values)) {
                err_("plugin '%s' declares option %d with no key or default, or a missing value table "
                     "-- refused", out->name.c_str(), i);
                unstage_(*out);
                return RAD_E_INVAL;
            }
            OptionSpec spec;
            spec.key   = o->key;
            spec.type  = o->type;
            spec.deflt = o->deflt;
            spec.help  = or_empty(o->help);
            for (int v = 0; v < o->n_values; ++v) spec.values.push_back(or_empty(o->values[v]));
            out->options.push_back(std::move(spec));
        }
    }
    if (const std::string why = check_option_specs(out->options); !why.empty()) {
        err_("plugin '%s' declares unusable options: %s -- refused", out->name.c_str(),
             why.c_str());
        unstage_(*out);
        return RAD_E_INVAL;
    }
    if (auto ref = dl_fn<RadPluginReferenceFn>(out->handle, "rad_plugin_reference"))
        out->reference = out->info->kind == RAD_PLUGIN_KERNEL && ref() != 0;
    if (auto gen = dl_fn<RadPluginGenericFn>(out->handle, "rad_plugin_generic"))
        out->generic = out->info->kind == RAD_PLUGIN_KERNEL && gen() != 0;
    if (auto ug = dl_fn<RadPluginUsesGenericFn>(out->handle, "rad_plugin_uses_generic"))
        out->uses_generic = out->info->kind == RAD_PLUGIN_KERNEL && ug() != 0;
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (auto* trace = w6_trace::current(set_->plugins)) {
        if (!out->info->name || out->name != out->info->name) trace->reject();
        trace->staged(out->handle, out->path, out->name, out->info->kind,
                      out->reference, out->generic, out->uses_generic);
        if (trace->failed) {
            unstage_(*out);
            return RAD_E_ABI;
        }
    }
#endif
    return RAD_OK;
}

void Registry::unstage_(Staged& s) {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (auto* refs = w6_trace::references(set_->plugins); refs && s.handle) {
        refs->release(s.handle, w6_trace::Phase::Rejected, dlclose);
        s.handle = nullptr;
    }
#endif
    if (s.handle) {
        [[maybe_unused]] const int rc = dlclose(s.handle);
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
        if (auto* g = brl::brt::rank_images::active.load()) g->closed(s.handle, rc);
#endif
    }
    s.handle = nullptr;
    s.info = nullptr;
}

/* ------------------------------------------------------------------ registration */
#if defined(_WIN32)
// Only the package's own index is consulted. A path from a model or profile
// never supplies a DLL to open. Discovery and shadowing still happen first.
struct DeferredArch {
    std::once_flag once;
    std::unique_ptr<Registry> loaded;
};

namespace {
std::string sha256(std::string& bytes) {
    unsigned char digest[32];
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, reinterpret_cast<PUCHAR>(bytes.data()),
                   static_cast<ULONG>(bytes.size()), digest, sizeof digest) < 0) return {};
    std::string hex;
    for (unsigned char b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

std::string arch_digest(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto n = in.tellg();
    if (n <= 0 || n > 64 * 1024 * 1024) return {};
    std::string bytes(static_cast<size_t>(n), '\0');
    if (!in.seekg(0).read(bytes.data(), n)) return {};
    return sha256(bytes);
}

Json arch_record(const Plugin& p) {
    Json claims = Json::array(), options = Json::array();
    for (const auto& c : p.arch_claims)
        claims.push_back(Json::array({c.arch_id, c.quant, c.serves_imports}));
    for (const auto& o : p.options)
        options.push_back(Json::array({o.key, o.type, o.deflt, o.values, o.help}));
    return {{"file", p.file}, {"name", p.name}, {"version", p.version},
            {"description", p.description}, {"target", p.build_target},
            {"multi", p.arch_multi_instance}, {"claims", claims}, {"options", options}};
}

Json parse_arch_index(std::string_view bytes) {
    if (bytes.empty()) return {};
    Json index = Json::parse_container(bytes);
    if (!index.is_object() || !index.contains("v1") || !index.at("v1").is_object() ||
        !index.contains("checksum")) return {};
    auto canonical = index.at("v1").dump();
    if (index.at("checksum") != sha256(canonical)) return {};
    return std::move(index.at("v1"));
}
} // namespace

std::string Registry::packaged_arch_index() {
#if defined(BRL_BRT_PPC_TRACE)
    if (w6_trace::active) return {};
#endif
#if defined(BRL_BRT_THREADED)
    if (brl::brt::rank_images::active.load()) return {};
#endif
    wchar_t exe[32768];
    const DWORD n = GetModuleFileNameW(nullptr, exe, 32768);
    if (!n || n >= 32768) return {};
    auto root = std::filesystem::path(exe).parent_path().parent_path();
    std::ifstream in(root / L"share" / L"architecture-index.json", std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size <= 0 || size > 4 * 1024 * 1024) return {};
    std::string bytes(static_cast<size_t>(size), '\0');
    if (!in.seekg(0).read(bytes.data(), size)) return {};
    return bytes;
}

namespace {
std::shared_ptr<Plugin> indexed_arch(const Json& index, const std::string& path) {
    if (index.empty()) return {};
    const auto hash = arch_digest(path);
    if (hash.empty() || !index.contains(hash)) return {};
    const Json& rec = index.at(hash);
    auto p = std::make_shared<Plugin>();
    try {
        p->path = path;
        p->kind = RAD_PLUGIN_ARCH;
        p->file = stem_of(path);
        p->name = rec.at("name").get<std::string>();
        p->version = rec.at("version").get<std::string>();
        p->description = rec.at("description").get<std::string>();
        p->build_target = rec.at("target").get<std::string>();
        p->arch_multi_instance = rec.at("multi").get<bool>();
        for (const auto& c : rec.at("claims")) {
            auto id = c.at(0).get<std::string>(), quant = c.at(1).get<std::string>();
            if (id.empty()) return {};
            for (const auto& prev : p->arch_claims)
                if (prev.arch_id == id && prev.quant == quant) return {};
            p->arch_claims.push_back({id, quant, c.at(2).get<bool>()});
        }
        for (const auto& o : rec.at("options"))
            p->options.push_back({o.at(0).get<std::string>(), o.at(1).get<int>(),
                                  o.at(2).get<std::string>(), o.at(3).get<std::vector<std::string>>(),
                                  o.at(4).get<std::string>()});
        if (p->name.empty() || p->arch_claims.empty() || !check_option_specs(p->options).empty() ||
            arch_record(*p) != rec) return {};
    } catch (const Json::exception&) { return {}; }
    p->deferred = std::make_shared<DeferredArch>();
    return p;
}
} // namespace

std::string Registry::make_arch_index(const std::vector<std::string>& dirs) {
    Json records = Json::object();
    for (const auto& dir : dirs) {
        Registry r;
        r.set_skip_open(true);
        if (r.load_dir(dir, {}) != RAD_OK) return {};
        for (const Plugin& p : r.plugins()) {
            // Only pure declaration DLLs can skip eager registration.
            if (p.kind != RAD_PLUGIN_ARCH || p.close || p.freed || p.code_from != p.code_to ||
                dl_fn<RadPluginOpenFn>(p.handle, "rad_plugin_open") ||
                GetProcAddress(static_cast<HMODULE>(p.handle), "r4d_ar_traffic_rank")) continue;
            auto hash = arch_digest(p.path);
            if (hash.empty()) return {};
            records[hash] = arch_record(p);
        }
    }
    if (records.empty()) return {};
    auto canonical = records.dump();
    Json index = {{"v1", records}, {"checksum", sha256(canonical)}};
    return index.dump(-1, ' ', true);
}
#endif

int Registry::check_arch_(const Plugin& p) {
    /* The (architecture id, quantisation) pair selects the plugin, so no two plugins may claim
     * the same pair (§2.4). Sharing an id at different quantisations is normal (qwen35_bf16
     * and qwen35_fp8). */
    for (const Plugin& q : set_->plugins) {
        for (const Plugin::ArchClaim& qc : q.arch_claims) {
            for (const Plugin::ArchClaim& pc : p.arch_claims) {
                if (qc.arch_id == pc.arch_id && qc.quant == pc.quant) {
                    err_("architecture id '%s' at quantisation '%s' is claimed by both '%s' "
                         "and '%s' -- refusing the second", pc.arch_id.c_str(),
                         pc.quant.empty() ? "(unquantised)" : pc.quant.c_str(),
                         q.name.c_str(), p.name.c_str());
                    return RAD_E_DUPLICATE;
                }
            }
        }
    }
    return RAD_OK;
}

int Registry::commit_(Staged& s, int order) {
    for (const Plugin& p : set_->plugins) {
        if (p.name == s.name) {
            err_("two plugins claim the name '%s': %s and %s -- refusing the second",
                 s.name.c_str(), p.path.c_str(), s.path.c_str());
            unstage_(s);
            return RAD_E_DUPLICATE;
        }
    }

#if defined(_WIN32)
    if (s.indexed) {
        if (int rc = check_arch_(*s.indexed); rc < 0) return rc;
        s.indexed->order = order;
        set_->plugin_idx[s.name] = set_->plugins.size();
        set_->plugins.push_back(std::move(*s.indexed));
        return RAD_OK;
    }
#endif
    Plugin p;
    p.name         = s.name;
    p.file         = s.file;
    p.path         = s.path;
    p.version      = or_empty(s.info->version);
    p.description  = or_empty(s.info->description);
    p.build_target = or_empty(s.info->build_target);
    p.kind         = s.info->kind;
    p.reference    = s.reference;
    p.code_from    = s.code_from;
    p.code_to      = s.code_to;
    p.order        = order;
    p.handle       = s.handle;
    p.options      = s.options;
    p.close        = dl_fn<RadPluginCloseFn>(s.handle, "rad_plugin_close");
    p.freed        = dl_fn<RadPluginFreedFn>(s.handle, "rad_plugin_freed");

    std::vector<const RadOpSchema*> staged_schemas;
    std::vector<std::pair<const RadKernelInfo*, int>> staged_rows;   /* the row and its index */
    std::vector<const RadQuantizerInfo*> staged_quants;
    int n_declared_schemas = 0;

    if (p.kind == RAD_PLUGIN_ARCH) {
        auto claims_fn = dl_fn<const RadArchClaim* (*)(int*)>(s.handle, "rad_arch_claims");
        auto id_fn     = dl_fn<const char* (*)(void)>(s.handle, "rad_arch_id");
        p.arch_declare = dl_fn<int (*)(RadBuilder*, const RadModelMeta*, const RadBuildCtx*)>(
                             s.handle, "rad_arch_declare");
        p.arch_step = dl_fn<void (*)(RadCtx*, const RadBatch*)>(s.handle, "rad_arch_step");
        p.arch_pass_key = dl_fn<uint64_t (*)(RadCtx*, const RadBatch*, const int32_t*)>(
                              s.handle, "rad_arch_pass_key");
        if ((!claims_fn && !id_fn) || !p.arch_declare || !p.arch_step) {
            err_("architecture plugin '%s' is missing rad_arch_claims/rad_arch_id, "
                 "rad_arch_declare or rad_arch_step", p.name.c_str());
            unstage_(s);
            return RAD_E_INVAL;
        }
        if (claims_fn) {
            int n_claims = 0;
            const RadArchClaim* claims = claims_fn(&n_claims);
            if (!claims || n_claims <= 0) {
                err_("architecture plugin '%s' returned no claims from rad_arch_claims",
                     p.name.c_str());
                unstage_(s);
                return RAD_E_INVAL;
            }
            for (int i = 0; i < n_claims; ++i) {
                Plugin::ArchClaim c;
                c.arch_id        = or_empty(claims[i].arch_id);
                c.quant          = or_empty(claims[i].quant);
                c.serves_imports = (claims[i].flags & RAD_ARCH_CLAIM_NO_IMPORTS) == 0;
                if (c.arch_id.empty()) {
                    err_("architecture plugin '%s' has an empty architecture id at claim %d",
                         p.name.c_str(), i);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
                for (const Plugin::ArchClaim& prev : p.arch_claims) {
                    if (prev.arch_id == c.arch_id && prev.quant == c.quant) {
                        err_("architecture plugin '%s' claims ('%s', '%s') more than once",
                             p.name.c_str(), c.arch_id.c_str(),
                             c.quant.empty() ? "(unquantised)" : c.quant.c_str());
                        unstage_(s);
                        return RAD_E_DUPLICATE;
                    }
                }
                p.arch_claims.push_back(std::move(c));
            }
        } else {
            Plugin::ArchClaim c;
            c.arch_id = or_empty(id_fn());
            if (c.arch_id.empty()) {
                err_("architecture plugin '%s' returns an empty architecture id", p.name.c_str());
                unstage_(s);
                return RAD_E_INVAL;
            }
            /* The second half of the key. Optional: a plugin without it serves an unquantised
             * container, which "" means. */
            if (auto q_fn = dl_fn<const char* (*)(void)>(s.handle, "rad_arch_quant"))
                c.quant = or_empty(q_fn());
            /* Optional: absent means the plugin may serve an imported quantisation (startup.h). */
            if (auto i_fn = dl_fn<int (*)(void)>(s.handle, "rad_arch_serves_imports"))
                c.serves_imports = i_fn() != 0;
            p.arch_claims.push_back(std::move(c));
        }
        /* Optional: absent means one engine at a time (rad_engine_claim). */
        if (auto m_fn = dl_fn<int (*)(void)>(s.handle, "rad_arch_multi_instance"))
            p.arch_multi_instance = m_fn() != 0;

        /* Optional: answers what the core needs before it builds the RadBuildCtx for declare.
         * Absent means every answer is zero (rad_builder.h). */
        p.arch_probe = dl_fn<int (*)(const RadModelMeta*, RadArchProbe*)>(s.handle,
                                                                         "rad_arch_probe");
        /* Optional: absent means the reply format is read off the chat template. */
        p.arch_chat_format = dl_fn<const RadChatFormat* (*)(const RadModelMeta*)>(
            s.handle, "rad_arch_chat_format");
        /* Optional: absent means the model serves no speech route. */
        p.arch_audio_format = dl_fn<const RadAudioFormat* (*)(const RadModelMeta*)>(
            s.handle, "rad_arch_audio_format");
        /* Optional: absent means an audio generator's prompt takes a request's texts as given. */
        p.arch_text_prepare = dl_fn<int64_t (*)(int, const char*, char*, int64_t)>(
            s.handle, "rad_arch_text_prepare");
        /* Optional: absent means a transcript's words are its whitespace-separated pieces. */
        p.arch_align_words = dl_fn<int (*)(const char*, const char*)>(s.handle,
                                                                      "rad_arch_align_words");
        /* A video generator's rotary positions; the driver refuses to start without it. */
        p.arch_video_positions = dl_fn<int64_t (*)(int, const RadVideoGeom*, float*, int64_t)>(
            s.handle, "rad_arch_video_positions");
        /* Its reference conditioning, which the video driver refuses to serve without. */
        p.arch_video_pack = dl_fn<int64_t (*)(const RadVideoGeom*, const int32_t*, int32_t*,
                                              int32_t*, int32_t*, int32_t*, float*, int64_t)>(
            s.handle, "rad_arch_video_pack");
        p.arch_encode_geom = dl_fn<int64_t (*)(int32_t, const int64_t*, int32_t*, int64_t)>(
            s.handle, "rad_arch_encode_geom");

        if (int rc = check_arch_(p); rc < 0) {
            unstage_(s);
            return rc;
        }
    } else if (p.kind == RAD_PLUGIN_KERNEL) {
        auto sc_n  = dl_fn<int (*)(void)>(s.handle, "rad_kernel_schema_count");
        auto sc_at = dl_fn<const RadOpSchema* (*)(int)>(s.handle, "rad_kernel_schema_at");
        auto k_n   = dl_fn<int (*)(void)>(s.handle, "rad_kernel_count");
        auto k_at  = dl_fn<const RadKernelInfo* (*)(int)>(s.handle, "rad_kernel_at");
        if (!sc_n || !sc_at || !k_n || !k_at) {
            err_("kernel plugin '%s' is missing rad_kernel_schema_count/at or "
                 "rad_kernel_count/at", p.name.c_str());
            unstage_(s);
            return RAD_E_INVAL;
        }

        /* All schemas are checked before any is committed, so a plugin refused on one op leaves
         * nothing registered. */
        n_declared_schemas = sc_n();
        if (n_declared_schemas < 0) {
            err_("kernel plugin '%s' reports a negative schema count (%d)",
                 p.name.c_str(), n_declared_schemas);
            unstage_(s);
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n_declared_schemas; ++i) {
            const RadOpSchema* sch = sc_at(i);
            if (!sch || !sch->op || !sch->op[0]) {
                err_("kernel plugin '%s' declares a schema with no op name at index %d",
                     p.name.c_str(), i);
                unstage_(s);
                return RAD_E_INVAL;
            }
            /* The counts are the plugin's word; the tables they index are walked at every
             * selection and every issue, so a null table or an operand count past what an issue
             * can carry (MAX_OPERANDS) is refused here, by name, rather than read there. */
            if (sch->n_params < 0 || (sch->n_params && !sch->params) || sch->n_operands < 0 ||
                sch->n_operands > MAX_OPERANDS || (sch->n_operands && !sch->operands)) {
                err_("kernel plugin '%s': op '%s' declares %d parameters and %d operands, a table "
                     "missing, or more operands than an issue carries (%d)", p.name.c_str(),
                     sch->op, sch->n_params, sch->n_operands, MAX_OPERANDS);
                unstage_(s);
                return RAD_E_INVAL;
            }
            for (int q = 0; q < sch->n_params; ++q) {
                const RadParamSpec& ps = sch->params[q];
                if (!ps.key || !ps.key[0] || ps.role < RAD_PROLE_NONE ||
                    ps.role > RAD_PROLE_CAPACITY) {
                    err_("kernel plugin '%s': op '%s' parameter %d has no key or an unknown role "
                         "(%d)", p.name.c_str(), sch->op, q, ps.role);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
                if (ps.type != RAD_P_INT && ps.type != RAD_P_STR && ps.type != RAD_P_F64) {
                    err_("kernel plugin '%s': op '%s' parameter '%s' has unknown type (%d)",
                         p.name.c_str(), sch->op, ps.key, ps.type);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
                if (ps.required < RAD_OPTIONAL || ps.required > RAD_DERIVED) {
                    err_("kernel plugin '%s': op '%s' parameter '%s' has unknown requiredness (%d)",
                         p.name.c_str(), sch->op, ps.key, ps.required);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
                for (int w = 0; w < q; ++w) {
                    if (std::strcmp(sch->params[w].key, ps.key) == 0) {
                        err_("kernel plugin '%s': op '%s' declares parameter '%s' twice",
                             p.name.c_str(), sch->op, ps.key);
                        unstage_(s);
                        return RAD_E_INVAL;
                    }
                }
            }
            for (int q = 0; q < sch->n_operands; ++q) {
                if (sch->operands[q].role < RAD_OPD_IN || sch->operands[q].role > RAD_OPD_WTAB) {
                    err_("kernel plugin '%s': op '%s' operand %d has unknown role (%d)",
                         p.name.c_str(), sch->op, q, sch->operands[q].role);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
            }
            std::string diff;
            auto it = set_->schemas.find(sch->op);
            if (it != set_->schemas.end()) {
                if (!schema_same(*it->second.schema, *sch, &diff)) {
                    /* Disagreeing positional schemas would silently change a call's meaning
                     * (§2.3). The whole plugin is refused, not just the op: it was built against
                     * a different vocabulary. */
                    err_("op '%s' has two different schemas: '%s' fixed it first, '%s' disagrees "
                         "(%s) -- refusing '%s'",
                         sch->op, it->second.plugin.c_str(), p.name.c_str(), diff.c_str(),
                         p.name.c_str());
                    unstage_(s);
                    return RAD_E_DUPLICATE;
                }
                continue;   /* same-shape re-declaration: expected, every plugin declares its ops */
            }
            for (const RadOpSchema* q : staged_schemas) {
                if (std::strcmp(q->op, sch->op) == 0 && !schema_same(*q, *sch, &diff)) {
                    err_("kernel plugin '%s' declares op '%s' twice with different schemas (%s)",
                         p.name.c_str(), sch->op, diff.c_str());
                    unstage_(s);
                    return RAD_E_DUPLICATE;
                }
            }
            staged_schemas.push_back(sch);
        }

        const int n_kernels = k_n();
        if (n_kernels < 0) {
            err_("kernel plugin '%s' reports a negative kernel count (%d)",
                 p.name.c_str(), n_kernels);
            unstage_(s);
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n_kernels; ++i) {
            const RadKernelInfo* k = k_at(i);
            if (!k || !k->name || !k->op || !k->op[0]) {
                err_("kernel plugin '%s' declares a kernel with no name or op at index %d",
                     p.name.c_str(), i);
                unstage_(s);
                return RAD_E_INVAL;
            }
            /* A row with no entry point would resolve and then fail to run. */
            if (!k->launch) {
                err_("kernel '%s' in plugin '%s' has no launch function", k->name, p.name.c_str());
                unstage_(s);
                return RAD_E_INVAL;
            }
            if (k->domain != RAD_DOMAIN_DEVICE && k->domain != RAD_DOMAIN_HOST) {
                err_("kernel '%s' in plugin '%s' declares domain %d, which is neither device nor "
                     "host", k->name, p.name.c_str(), k->domain);
                unstage_(s);
                return RAD_E_INVAL;
            }
            /* The selector reads every constraint of every row at every query, and the tuner every
             * tunable, so their tables must exist wherever a count says they do. */
            if (k->n_tunables < 0 || (k->n_tunables && !k->tunables) || k->n_constraints < 0 ||
                (k->n_constraints && !k->constraints)) {
                err_("kernel '%s' in plugin '%s' declares %d tunables and %d constraints with a "
                     "missing table", k->name, p.name.c_str(), k->n_tunables, k->n_constraints);
                unstage_(s);
                return RAD_E_INVAL;
            }
            for (int c = 0; c < k->n_constraints; ++c) {
                const RadConstraint& con = k->constraints[c];
                if (!con.key || !con.key[0] || con.op < RAD_C_EQ || con.op > RAD_C_IN ||
                    (con.op == RAD_C_IN && !con.sval) ||
                    (con.op == RAD_C_DIV && con.ival <= 0)) {
                    err_("kernel '%s' in plugin '%s' declares invalid constraint %d (missing key, "
                         "unknown operator, missing IN set, or non-positive DIV divisor)",
                         k->name, p.name.c_str(), c);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
            }
            /* Every tunable axis must carry a default that is one of its own values. Untuned
             * shapes (no cache, an unmeasured shape, another card's cache) run the defaults, with
             * no other fallback (spec §15). Checked at load rather than first use so a bad axis
             * fails at startup, not when some shape first misses the cache. */
            for (int v = 0; v < k->n_tunables; ++v) {
                const RadTunable& t = k->tunables[v];
                if (!t.key || !t.key[0] || !t.values || t.n_values <= 0) {
                    err_("kernel '%s' in plugin '%s' declares tunable %d with no key or no legal "
                         "values", k->name, p.name.c_str(), v);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
                bool ok = false;
                for (int j = 0; j < t.n_values; ++j) if (t.values[j] == t.deflt) ok = true;
                if (!ok) {
                    err_("kernel '%s' in plugin '%s': tunable '%s' defaults to %lld, which is not "
                         "one of its declared values",
                         k->name, p.name.c_str(), t.key, (long long)t.deflt);
                    unstage_(s);
                    return RAD_E_INVAL;
                }
                for (int w = 0; w < v; ++w)
                    if (k->tunables[w].key && std::strcmp(k->tunables[w].key, t.key) == 0) {
                        err_("kernel '%s' in plugin '%s' declares tunable '%s' twice", k->name,
                             p.name.c_str(), t.key);
                        unstage_(s);
                        return RAD_E_INVAL;
                    }
            }
            staged_rows.emplace_back(k, i);
        }

        /* On the host backend (set_no_device_code) no GPU code runs at all in this process, so
         * device rows are dropped once here and host rows stay. On a GPU backend, every plugin's
         * fat-binary range [code_from, code_to) is kept on its Plugin entry and checked per
         * Registry against that engine's own code_device_ (rebuild_device_filter_ / select.cpp),
         * so one process can serve engines on cards of different architectures from a single
         * loaded plugin set. */
        int n_device = 0;
        for (const auto& r : staged_rows) n_device += r.first->domain == RAD_DOMAIN_DEVICE;
        if (n_device > 0 && set_->no_device_code) {
            std::vector<std::pair<const RadKernelInfo*, int>> keep;
            for (const auto& r : staged_rows)
                if (r.first->domain != RAD_DOMAIN_DEVICE) keep.push_back(r);
            RAD_WARN("kernel plugin '%s' has no device code on this host-only backend: "
                     "no card is visible, so no GPU code object runs here. Its %d device "
                     "kernel(s) are left out of selection here%s.", p.name.c_str(), n_device,
                     keep.empty() ? "" : fmt(" and its %zu host kernel(s) stay", keep.size()).c_str());
            staged_rows.swap(keep);
            p.device_code_absent = true;
        }
    } else if (p.kind == RAD_PLUGIN_QUANT) {
        auto q_n  = dl_fn<int (*)(void)>(s.handle, "rad_quant_count");
        auto q_at = dl_fn<const RadQuantizerInfo* (*)(int)>(s.handle, "rad_quant_at");
        if (!q_n || !q_at) {
            err_("quantiser plugin '%s' is missing rad_quant_count or rad_quant_at",
                 p.name.c_str());
            unstage_(s);
            return RAD_E_INVAL;
        }
        /* All checked before any is registered, as with kernel schemas. */
        const int n_quants = q_n();
        if (n_quants < 0) {
            err_("quantiser plugin '%s' reports a negative quantiser count (%d)",
                 p.name.c_str(), n_quants);
            unstage_(s);
            return RAD_E_INVAL;
        }
        for (int i = 0; i < n_quants; ++i) {
            const RadQuantizerInfo* q = q_at(i);
            if (!q || !q->name || !q->name[0] || !q->encoding || !q->quantize) {
                err_("quantiser plugin '%s' declares a quantiser with no name, no encoding hook or "
                     "no quantize hook at index %d", p.name.c_str(), i);
                unstage_(s);
                return RAD_E_INVAL;
            }
            /* Quantiser names are unique, so a recipe means the same thing whatever the load
             * order. */
            auto clash = [&](const char* other) { return std::strcmp(other, q->name) == 0; };
            for (const QuantRow& r : set_->quants)
                if (clash(r.info->name)) {
                    err_("quantiser '%s' is offered by both '%s' and '%s' -- refusing '%s'",
                         q->name, r.plugin.c_str(), p.name.c_str(), p.name.c_str());
                    unstage_(s);
                    return RAD_E_DUPLICATE;
                }
            for (const RadQuantizerInfo* o : staged_quants)
                if (clash(o->name)) {
                    err_("quantiser plugin '%s' declares '%s' twice", p.name.c_str(), q->name);
                    unstage_(s);
                    return RAD_E_DUPLICATE;
                }
            staged_quants.push_back(q);
        }
    } else {
        err_("plugin '%s' declares kind %u, which is not a kernel, architecture or quantiser "
             "plugin", p.name.c_str(), p.kind);
        unstage_(s);
        return RAD_E_INVAL;
    }

    /* Brilliance: the plugin's own lines through this logger (rad_plugin_set_log, optional), so its
     * W lines count into the startup report's FINDINGS; handed over before it opens, which logs. */
    if (auto set_log = dl_fn<RadPluginSetLogFn>(s.handle, "rad_plugin_set_log")) set_log(&log_line_at);

    /* Called once after load, before any selection (rad_abi.h). A plugin that cannot open is
     * refused. */
    if (!set_->skip_open) {
        if (auto open = dl_fn<RadPluginOpenFn>(s.handle, "rad_plugin_open")) {
            int st = open();
            /* RAD_E_UNSUPPORTED: the plugin does not serve this machine (e.g. a library for another
             * card). A skip, not a failure. */
            if (st == RAD_E_UNSUPPORTED) {
                RAD_INFO("plugin '%s' declines this machine and is not loaded", p.name.c_str());
                unstage_(s);
                return 1;
            }
            if (st < 0) {
                err_("plugin '%s' refused to open: %s", p.name.c_str(), rad_strerror(st));
                unstage_(s);
                return st;
            }
        }
    }

#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    auto* refs = w6_trace::references(set_->plugins);
    if (refs) refs->prepared(s.handle, p.close);
#endif
    /* What the plugin declares, including ops an earlier plugin already fixed; schema_owner()
     * answers which plugin fixed an op. */
    p.n_schemas = n_declared_schemas;
    p.n_kernels = (int)staged_rows.size();
    for (const RadOpSchema* sch : staged_schemas) set_->schemas[sch->op] = SchemaEntry{sch, p.name};
    for (const RadQuantizerInfo* q : staged_quants) {
        set_->quants.push_back(QuantRow{ q, p.name });
        /* Register its decoder so every weight reader can decode its schemes. */
        if (q->decode) {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
            try { enc_add_decoder(q->decode); }
            catch (...) { set_->quants.pop_back(); throw; }
#else
            enc_add_decoder(q->decode);
#endif
        }
    }
    const auto concurrent = dl_fn<RadKernelConcurrentFn>(s.handle, "rad_kernel_concurrent");
    const auto collective = dl_fn<RadKernelCollectiveFn>(s.handle, "rad_kernel_collective");
    const auto chainable  = dl_fn<RadKernelChainFn>(s.handle, "rad_kernel_chain");
    const auto fetches    = dl_fn<RadKernelFetchesRowsFn>(s.handle, "rad_kernel_fetches_rows");
    /* Per row when exported, else the library's own answer: a plugin that ships a device row and
     * its host oracle in one library must not have the oracle's status leak onto the device row. */
    const auto kern_ref = dl_fn<RadKernelReferenceFn>(s.handle, "rad_kernel_reference");
    for (const auto& sr : staged_rows) {
        KernelRow row;
        row.info         = sr.first;
        row.plugin       = p.name;
        row.plugin_order = order;
        row.index        = sr.second;
        row.concurrent   = concurrent && concurrent(sr.second) != 0;
        const int coll   = collective ? collective(sr.second) : 0;
        row.collective   = coll != 0;
        row.releases_link = coll == 2;
        row.reference    = kern_ref ? kern_ref(sr.second) != 0 : p.reference;
        const int chains = chainable ? chainable(sr.second) : 0;
        row.chain        = chains != 0;
        row.chain_fenced = chains == 2;
        row.fetches_rows = fetches && fetches(sr.second) != 0;
        set_->rows.push_back(row);
    }

    /* A library built for another card fails at every launch with an unhelpful driver error;
     * warn once here instead. Only a warning: build_target is author-written text, not derived
     * from the binary, so it cannot justify a refusal. "host" (CPU kernels) and "" (no claim) say
     * nothing about a device. Applies to libraries whose dlopen registered no fat binaries. */
    if (p.kind == RAD_PLUGIN_KERNEL && s.code_to == s.code_from && !p.build_target.empty() &&
        p.build_target != "host" && code_device_ >= 0) {
        RadDeviceProps dp{};
        if (rad_dev_count() > code_device_ && rad_dev_props(code_device_, &dp) == RAD_OK &&
            dp.arch[0] && !target_covers(p.build_target, dp.arch))
            RAD_WARN("kernel plugin '%s' declares it was built for %s and this machine reports %s. "
                     "Its kernels will fail to launch; build it for %s, or leave it out with "
                     "--kernels.",
                     p.name.c_str(), p.build_target.c_str(), dp.arch, dp.arch);
    }

    RAD_DEBUG("plugin %d: %s %s (%s) -- %d kernels, %d schemas, %zu fat binaries, %s", order,
              p.name.c_str(), p.version.c_str(), p.path.c_str(), p.n_kernels, p.n_schemas,
              s.code_to - s.code_from, p.build_target.empty() ? "portable" : p.build_target.c_str());
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    // Until insertion there is no registry entry to remove a free hook.
    const auto hook = refs ? std::exchange(p.freed, nullptr) : nullptr;
#endif
    if (p.freed) rad_dev_on_free(p.freed);
    const size_t new_idx = set_->plugins.size();
    set_->plugin_idx[p.name] = new_idx;
    set_->plugins.push_back(std::move(p));
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (refs) {
        refs->transfer(s.handle);
        s.handle = nullptr;
        if (hook) {
            rad_dev_on_free(hook);
            set_->plugins.back().freed = hook;
        }
    }
#endif
    index_rows_();
    if (code_device_ >= 0) {
        rebuild_device_filter_(false);
        std::string why;
        int failed_dev = -1;
        for (int dev : code_devices_) {
            if (!probe_plugin_device_(set_->plugins[new_idx], dev, &why)) {
                failed_dev = dev;
                break;
            }
        }
        if (failed_dev >= 0) {
            int n_dev = 0, n_host = 0;
            for (const KernelRow& r : set_->rows)
                if (r.plugin == set_->plugins[new_idx].name && r.info)
                    (r.info->domain == RAD_DOMAIN_DEVICE ? n_dev : n_host) += 1;
            if (n_dev > 0)
                RAD_WARN("kernel plugin '%s' has no device code for device %d: %s. Its %d device "
                         "kernel(s) are left out of selection here%s.",
                         set_->plugins[new_idx].name.c_str(), failed_dev, why.c_str(), n_dev,
                         n_host == 0 ? "" : fmt(" and its %d host kernel(s) stay", n_host).c_str());
        }
    }
    s.handle = nullptr;   /* the Plugin owns it now */
    return RAD_OK;
}

/* The per-op index select() walks, in (hierarchy order, declaration order). Rebuilt whole on
 * every registration; there are only hundreds of rows, at startup. */
void Registry::index_rows_() {
    set_->by_op.clear();
    for (const KernelRow& r : set_->rows) set_->by_op[r.info->op].push_back(&r);
    for (auto& kv : set_->by_op) {
        std::stable_sort(kv.second.begin(), kv.second.end(),
                         [](const KernelRow* a, const KernelRow* b) {
                             if (a->plugin_order != b->plugin_order)
                                 return a->plugin_order < b->plugin_order;
                             return a->index < b->index;
                         });
    }
}

bool Registry::probe_plugin_device_(const Plugin& p, int device, std::string* why) const {
    if (device < 0 || p.kind != RAD_PLUGIN_KERNEL) return true;
    if (set_->code_probe) return set_->code_probe(p, device, why);
    if (p.code_to <= p.code_from) return true;
    return rad::dev_code_runs(p.code_from, p.code_to, device, why) != 0;
}

void Registry::rebuild_device_filter_(bool log_absent) {
    plugin_runs_.clear();
    by_op_filtered_.clear();
    device_filter_active_ = false;
    if (code_devices_.empty()) return;

    plugin_runs_.assign(set_->plugins.size(), 1);
    for (size_t i = 0; i < set_->plugins.size(); ++i) {
        const Plugin& p = set_->plugins[i];
        int failed_dev = -1;
        std::string why;
        for (int dev : code_devices_) {
            why.clear();
            if (!probe_plugin_device_(p, dev, &why)) {
                failed_dev = dev;
                break;
            }
        }
        if (failed_dev >= 0) {
            plugin_runs_[i] = 0;
            device_filter_active_ = true;
            if (log_absent) {
                int n_dev = 0, n_host = 0;
                for (const KernelRow& r : set_->rows)
                    if (r.plugin == p.name && r.info)
                        (r.info->domain == RAD_DOMAIN_DEVICE ? n_dev : n_host) += 1;
                if (n_dev > 0)
                    RAD_WARN("kernel plugin '%s' has no device code for device %d: %s. Its %d "
                             "device kernel(s) are left out of selection here%s.",
                             p.name.c_str(), failed_dev, why.c_str(), n_dev,
                             n_host == 0 ? "" : fmt(" and its %d host kernel(s) stay", n_host).c_str());
            }
        } else if (log_absent && p.kind == RAD_PLUGIN_KERNEL && p.code_to == p.code_from &&
                   !p.build_target.empty() && p.build_target != "host") {
            for (int dev : code_devices_) {
                RadDeviceProps dp{};
                if (rad_dev_count() > dev && rad_dev_props(dev, &dp) == RAD_OK &&
                    dp.arch[0] && !target_covers(p.build_target, dp.arch)) {
                    RAD_WARN("kernel plugin '%s' declares it was built for %s and this machine reports "
                             "%s. Its kernels will fail to launch; build it for %s, or leave it out "
                             "with --kernels.",
                             p.name.c_str(), p.build_target.c_str(), dp.arch, dp.arch);
                    break;
                }
            }
        }
    }

    if (!device_filter_active_) return;
    for (const auto& kv : set_->by_op) {
        std::vector<const KernelRow*> kept;
        kept.reserve(kv.second.size());
        for (const KernelRow* r : kv.second) {
            if (!r || !r->info) continue;
            if (r->info->domain == RAD_DOMAIN_DEVICE) {
                auto it = set_->plugin_idx.find(r->plugin);
                if (it != set_->plugin_idx.end() && !plugin_runs_on_device((int)it->second))
                    continue;
            }
            kept.push_back(r);
        }
        by_op_filtered_.emplace(kv.first, std::move(kept));
    }
}

void Registry::set_code_devices(const std::vector<int>& devices) {
    std::vector<int> clean;
    clean.reserve(devices.size());
    for (int d : devices)
        if (d >= 0 && std::find(clean.begin(), clean.end(), d) == clean.end())
            clean.push_back(d);
    const int primary = clean.empty() ? -1 : clean.front();
    if (code_device_ != primary || code_devices_ != clean) {
        code_device_ = primary;
        code_devices_ = std::move(clean);
        /* Isolate per-engine tuning rows when binding a shared Registry to a card so another
         * architecture's cache never leaks across engines; callers load this card's cache via
         * load_tune(). */
        if (primary >= 0 && shared()) {
            own_tune_ = TuneCache{};
            has_own_tune_ = true;
        }
    }
    rebuild_device_filter_(true);
}

void Registry::set_code_device(int device) {
    set_code_devices(device >= 0 ? std::vector<int>{ device } : std::vector<int>{});
}

void Registry::set_device_code_probe(DeviceCodeProbe fn) {
    set_->code_probe = std::move(fn);
    if (code_device_ >= 0) rebuild_device_filter_(false);
}

bool Registry::plugin_runs_on_device(int plugin_idx) const {
    if (code_device_ < 0 || plugin_idx < 0 || (size_t)plugin_idx >= set_->plugins.size())
        return true;
    if ((size_t)plugin_idx < plugin_runs_.size())
        return plugin_runs_[(size_t)plugin_idx] != 0;
    for (int dev : code_devices_) {
        if (!probe_plugin_device_(set_->plugins[(size_t)plugin_idx], dev, nullptr))
            return false;
    }
    return true;
}

bool Registry::row_runs_on_device(const KernelRow& r) const {
    if (!r.info || r.info->domain != RAD_DOMAIN_DEVICE) return true;
    if (set_->no_device_code) return false;
    if (code_device_ < 0) return true;
    auto it = set_->plugin_idx.find(r.plugin);
    if (it == set_->plugin_idx.end()) return true;
    return plugin_runs_on_device((int)it->second);
}

/* ------------------------------------------------------------------ the public loading API */
Registry::Registry() : set_(std::make_shared<Set>()) {}

std::unique_ptr<Registry> Registry::share() const {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (auto* refs = w6_trace::references(set_->plugins); refs && refs->blocked()) {
        if (refs->draining || refs->lend != this || shared()) {
            refs->result.failed = true;
            return {};
        }
        refs->lend = nullptr; // one share from the process registry only
    }
    if (w6_trace::active) {
        w6_trace::active->reject();
        if (w6_trace::active->owner == &set_->plugins) return {};
    }
#endif
    auto r = std::unique_ptr<Registry>(new Registry(set_));
    r->code_device_ = code_device_;
    r->code_devices_ = code_devices_;
    if (has_own_tune_) {
        r->own_tune_ = own_tune_;
        r->has_own_tune_ = true;
    }
    if (r->code_device_ >= 0) r->rebuild_device_filter_(false);
    return r;
}

int Registry::load_plugin(const std::string& path, int order) {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (auto* refs = w6_trace::references(set_->plugins); refs && refs->blocked()) {
        refs->result.failed = true;
        return RAD_E_STATE;
    }
    if (w6_trace::active) {
        w6_trace::active->reject();
        return RAD_E_STATE;
    }
#endif
    if (shared()) {
        err_("%s: the plugin set is shared by a running engine; it is loaded once, before the first", path.c_str());
        return RAD_E_STATE;
    }
    Staged s;
    int st = stage_(path, &s);
    if (st < 0) return st;
    return commit_(s, order);
}

int Registry::scan_options(const std::vector<std::string>& dirs,
                           const std::vector<std::string>& hierarchy,
                           std::vector<PluginOptionSchema>* out) {
    if (!out) return RAD_E_INVAL;
    out->clear();
    scan_ = out;
    const int st = load_dirs(dirs, hierarchy);
    scan_ = nullptr;
    return st;
}

int Registry::load_dir(const std::string& dir, const std::vector<std::string>& hierarchy) {
    return load_dirs({ dir }, hierarchy);
}

int Registry::load_dirs(const std::vector<std::string>& dirs,
                        const std::vector<std::string>& hierarchy,
                        [[maybe_unused]] std::string_view arch_index) {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (auto* refs = w6_trace::references(set_->plugins); refs && refs->blocked()) {
        refs->result.failed = true;
        return RAD_E_STATE;
    }
    auto* const trace = w6_trace::current(set_->plugins);
    if (trace) {
        trace->begin(set_->plugins, scan_ || shared() || brl::brt::ppc_rank::active);
        if (trace->failed) return RAD_E_STATE;
    }
#endif
    if (shared()) {
        err_("the plugin set is shared by a running engine; it is loaded once, before the first");
        return RAD_E_STATE;
    }
    int first_error = RAD_OK;

    /* Directories in the given order, files in filename order, so an unconfigured set loads
     * reproducibly. A file name an earlier directory already supplied is shadowed: the operator's
     * own plugins come ahead of an installation's, and loading both would be a duplicate name. */
    std::vector<std::string> files, stems;
    std::string where;
    for (const std::string& dir : dirs) {
        DIR* d = opendir(dir.c_str());
        if (!d) {
            err_("plugin directory '%s': %s", dir.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        where += (where.empty() ? "" : ", ") + dir;
        std::vector<std::string> here;
        while (const dirent* e = readdir(d)) {
            const std::string n = e->d_name;
#if defined(_WIN32)
            if (!is_plugin_file(n)) continue;   /* Brilliance: *.dll */
            // Keep the optional prefill override out of automatic discovery. So too the KTQ delta
            // libraries whose rows serve stock op schemas: libr4d_museglimmer (radiance-ktq,
            // since ktq-2.11.0-r0.7.1) serves attn_paged and attn_paged_qrow_tree for any head-128 GQA
            // 16/8/4 model above stock libr4d; model_plugins.py names it for Muse Glimmer.
            if (hierarchy.empty() && (_stricmp(n.c_str(), "pearce_r4d.dll") == 0 ||
                                      _stricmp(n.c_str(), "libr4d_nemochonk.dll") == 0 ||
                                      _stricmp(n.c_str(), "libr4d_museglimmer.dll") == 0)) continue;
#else
            if (n.size() < 4 || n.compare(n.size() - 3, 3, ".so") != 0) continue;
#endif
            const std::string path = dir + "/" + n;
            struct stat st {};
            if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            here.push_back(path);
        }
        closedir(d);
        std::sort(here.begin(), here.end());
        for (const std::string& f : here) {
            const std::string stem = stem_of(f);
            auto at = std::find(stems.begin(), stems.end(), stem);
            if (at != stems.end()) {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
                if (trace) trace->reject();
#endif
                RAD_INFO("plugin %s is shadowed by %s, which comes first on the search path",
                         f.c_str(), files[(size_t)(at - stems.begin())].c_str());
                continue;
            }
            files.push_back(f);
            stems.push_back(stem);
        }
    }

#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (trace && !trace->discovered(files)) return RAD_E_STATE;
#endif
#if defined(_WIN32)
    const auto index = scan_ && !dirs.empty() &&
        std::filesystem::path(dirs.front()).filename() == "architectures"
        ? parse_arch_index(packaged_arch_index()) : parse_arch_index(arch_index);
#endif
    std::vector<Staged> staged;
    for (const std::string& f : files) {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
        if (trace && trace->failed) break;
#endif
        Staged s;
#if defined(_WIN32)
        if ((s.indexed = indexed_arch(index, f))) {
            s.file = s.indexed->file;
            s.name = s.indexed->name;
            s.path = f;
            s.options = s.indexed->options;
            staged.push_back(std::move(s));
            continue;
        }
#endif
        int st = stage_(f, &s);
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
        if (trace && st != RAD_OK) trace->reject();
#endif
        if (st < 0) {
            if (first_error == RAD_OK) first_error = st;
            continue;
        }
        staged.push_back(s);
    }

    /* An entry matches a library's declared name or its file: `libr4d`, `r4d`, `libr4d.so` and a
     * path to it are one library. */
    auto names = [](const std::string& h, const Staged& s) {
        return h == s.name || h == s.file || stem_of(h) == s.file;
    };
    std::string found;   /* every kernel library on the search path, for a list that names none */
    for (const Staged& s : staged)
        if (s.info && s.info->kind == RAD_PLUGIN_KERNEL)
            found += (found.empty() ? "" : ", ") + s.name;

    /* A non-empty hierarchy is exclusive. Ordering alone cannot keep a library out: selection
     * runs per domain, so an op the named library has no device row for would fall to an unnamed
     * one. Unnamed kernel libraries are closed before registering anything, except a generic GPU
     * library (`rad_plugin_generic`) when a named library imports from it
     * (`rad_plugin_uses_generic`). Architecture and quantiser plugins are never ranked. */
    bool auto_generic = false;
    if (!hierarchy.empty()) {
        bool any_uses_generic = false, any_generic_named = false;
        for (const Staged& s : staged) {
            if (!s.info || s.info->kind != RAD_PLUGIN_KERNEL) continue;
            const bool named = std::find_if(hierarchy.begin(), hierarchy.end(),
                                            [&](const std::string& h) {
                                                return names(h, s);
                                            }) != hierarchy.end();
            if (named && s.uses_generic) any_uses_generic = true;
            if (named && s.generic) any_generic_named = true;
        }
        auto_generic = any_uses_generic && !any_generic_named;
        std::vector<Staged> kept;
        std::string left_out;
        for (Staged& s : staged) {
            const bool kernel = s.info && s.info->kind == RAD_PLUGIN_KERNEL;
            const bool named = std::find_if(hierarchy.begin(), hierarchy.end(),
                                            [&](const std::string& h) {
                                                return names(h, s);
                                            }) != hierarchy.end();
            if (!kernel || named || (auto_generic && s.generic)) {
                kept.push_back(s);
                continue;
            }
            left_out += (left_out.empty() ? "" : ", ") + s.name;
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
            if (trace && s.handle) {
                trace->filtering(s.handle, s.path, s.name);
                const int status = w6_trace::references(set_->plugins)->release(
                    s.handle, w6_trace::Phase::Filter, dlclose);
                if (w6_trace::references(set_->plugins)->result.mapping_failed) trace->reject();
                trace->closed(s.handle, status);
                s.handle = nullptr;  // one release attempt, even on error
            }
#endif
            unstage_(s);
        }
        staged.swap(kept);
        if (!left_out.empty())
            RAD_INFO("kernel libraries on the search path that --kernels (or RADIANCE_KERNELS) "
                     "does not name, and so not loaded: %s", left_out.c_str());
    }

    /* A named library takes its position in the list; unnamed ones follow. A generic GPU library
     * (`rad_plugin_generic`) ranks after chip-specific unnamed libraries and before reference
     * libraries (or immediately after the last importing library when auto-included under
     * --kernels). A reference library (RadPluginReferenceFn) is pinned below every other unnamed
     * plugin. */
    const size_t kUnnamed = (size_t)INT_MAX - 2;
    const size_t kGeneric = (size_t)INT_MAX - 1;
    std::vector<std::pair<size_t, int>> rank(staged.size());
    for (size_t i = 0; i < staged.size(); ++i) {
        const size_t r = staged[i].reference ? (size_t)INT_MAX
                       : staged[i].generic   ? kGeneric
                                             : kUnnamed;
        rank[i] = { r, 0 };
    }
    size_t last_importer = 0;
    for (size_t h = 0; h < hierarchy.size(); ++h) {
        bool hit = false;
        for (size_t i = 0; i < staged.size(); ++i) {
            if (staged[i].info && staged[i].info->kind == RAD_PLUGIN_KERNEL &&
                names(hierarchy[h], staged[i])) {
                rank[i] = { h, 0 };
                if (staged[i].uses_generic) last_importer = h;
                hit = true;
            }
        }
        /* The list is what loads: an entry that matches nothing loads nothing in its place. */
        if (!hit)
            RAD_WARN("--kernels (or RADIANCE_KERNELS) names '%s', which is no kernel library in "
                     "%s, so nothing loads in its place; the kernel libraries there are: %s",
                     hierarchy[h].c_str(), where.c_str(), found.empty() ? "none" : found.c_str());
    }
    if (auto_generic) {
        for (size_t i = 0; i < staged.size(); ++i)
            if (staged[i].generic) rank[i] = { last_importer, 1 };
    }
    std::vector<size_t> idx(staged.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(),
                     [&](size_t a, size_t b) { return rank[a] < rank[b]; });

    /* Continue from what is already loaded, so loading kernels/ then architectures/ does not put
     * two plugins at position 0. */
    int order = 0;
    for (const Plugin& p : set_->plugins) order = std::max(order, p.order + 1);

    for (size_t i : idx) {
        if (scan_) {
            scan_->push_back({ staged[i].name, staged[i].options });
            unstage_(staged[i]);
            continue;
        }
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
        if (trace && !trace->ready(staged[i].handle, staged[i].path, staged[i].name)) {
            unstage_(staged[i]);
            continue;
        }
#endif
        int st = commit_(staged[i], order);
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
        if (trace) {
            if (st == RAD_OK) trace->committed(set_->plugins);
            else trace->reject();  // includes a positive device decline
        }
#endif
        if (st < 0) {
            if (first_error == RAD_OK) first_error = st;
            continue;   /* refused, and the next plugin still gets its chance */
        }
        if (st > 0) continue;   /* declined this machine */
        ++order;
    }

    if (!scan_) {
        int st = check_complete();
        if (st < 0 && first_error == RAD_OK) first_error = st;
    }
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (trace && !trace->end(first_error) && first_error == RAD_OK) return RAD_E_STATE;
#endif
    return first_error;
}

/* ------------------------------------------------------------------ the tuning cache (§15) */
int Registry::load_tune(const std::string& radiance_home, const std::string& machine) {
    const std::string key = machine.empty()
        ? (code_device_ >= 0 ? rad_machine_key_for(code_device_) : rad_machine_key())
        : machine;
    const bool per_reg = shared() || code_device_ >= 0;
    TuneCache& dst = per_reg ? own_tune_ : set_->tune;
    if (per_reg) {
        own_tune_ = TuneCache{};
        has_own_tune_ = true;
    }
    const int s = dst.load(radiance_home, key);
    if (s < 0) return s;
    /* `load` refuses a file whose machine key (line 2, tunecache.h) is another machine's, so
     * these rows are this card's. */
    return (int)dst.rows().size();
}

/* A row whose op has no schema in the loaded set cannot have its parameters checked, so a typo
 * would become a silent miss. Checked once the set is complete, because an override plugin may
 * rely on the schema of a plugin below it, which loads later. */
int Registry::check_complete() {
    int st = RAD_OK;
    for (const KernelRow& r : set_->rows) {
        if (set_->schemas.find(r.info->op) == set_->schemas.end()) {
            err_("kernel '%s' in plugin '%s' implements op '%s', which no loaded plugin declares a "
                 "schema for", r.info->name, r.plugin.c_str(), r.info->op);
            st = RAD_E_NOSCHEMA;
        }
    }
    return st;
}

/* ------------------------------------------------------------------ lookup and teardown */
const Plugin* Registry::plugin(std::string_view name) const {
    for (const Plugin& p : set_->plugins) {
        if (p.name != name && p.file != name) continue;
#if defined(_WIN32)
        if (auto slot = p.deferred) {
            // Keep the shared vector stable. The ordinary ABI, exports and
            // registration checks still run before handing out any callback.
            std::call_once(slot->once, [&] {
                auto r = std::make_unique<Registry>();
                if (r->load_plugin(p.path, p.order) == RAD_OK &&
                    arch_record(r->plugins().front()) == arch_record(p))
                    slot->loaded = std::move(r);
                else
                    RAD_ERR("architecture DLL no longer matches its declaration: %s", p.path.c_str());
            });
            return slot->loaded ? &slot->loaded->plugins().front() : nullptr;
        }
#endif
        return &p;
    }
    return nullptr;
}

const Registry::QuantRow* Registry::quantizer(std::string_view name) const {
    for (const QuantRow& q : set_->quants)
        if (name == q.info->name) return &q;
    return nullptr;
}

const std::vector<const KernelRow*>* Registry::rows_for(std::string_view op) const {
    const auto& by_op = device_filter_active_ ? by_op_filtered_ : set_->by_op;
    auto it = by_op.find(std::string(op));
    return it == by_op.end() ? nullptr : &it->second;
}

void Registry::close() {
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    if (w6_trace::active) {
        w6_trace::active->reject();
        // Defer even startup's failure cleanup until all stage frames unwind.
        if (w6_trace::active->owner == &set_->plugins) return;
    }
    auto* refs = w6_trace::references(set_->plugins);
    if (refs && refs->held) {
        // Engine::~Engine closes its own share first. Only this exact
        // object may detach, once, while the process registry retains it.
        if (refs->detach != this || !shared()) {
            refs->result.failed = true;
            return;
        }
        refs->detach = nullptr;
        refs = nullptr;
    }
    if (refs && std::exchange(refs->draining, true)) {
        refs->result.failed = true;
        return;
    }
#endif
    fini_instances();
    clear_selections();
    device_facts_ = Geometry{};
    code_device_ = -1;
    code_devices_.clear();
    plugin_runs_.clear();
    device_filter_active_ = false;
    by_op_filtered_.clear();
    has_own_tune_ = false;
    own_tune_ = TuneCache{};
    tp_group_ = -1;
    ar_windowed_ = 0;
#if defined(_WIN32)
    sand_file_.clear();
    attempt_wgps_ = 0;
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        options_.reset();
    }
    /* Another registry still selects from the set: leave it loaded and take an empty one. Engines
     * are created and destroyed by one thread (the fleet), so the count cannot race a share(). */
    if (shared()) {
        set_ = std::make_shared<Set>();
        return;
    }
#if defined(_WIN32)
    transport::retire(set_->plugins);
#endif
    for (const QuantRow& q : set_->quants)
        if (q.info && q.info->decode) enc_remove_decoder(q.info->decode);
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
    // An interrupted commit may already have installed decoder callbacks.
    // Only now may its module and the unstaged tail be released.
    if (refs) refs->unwind(dlclose);
#endif
    /* Reverse load order: a later plugin may depend on state an earlier one established. */
    for (auto it = set_->plugins.rbegin(); it != set_->plugins.rend(); ++it) {
#if defined(_WIN32)
        it->deferred.reset();
#endif
        if (it->freed) rad_dev_off_free(it->freed);
#if defined(_WIN32) && defined(BRL_BRT_PPC_TRACE)
        if (refs) {
            try { if (it->close) it->close(); } catch (...) { refs->result.failed = true; }
            refs->release(it->handle, w6_trace::Phase::Registered, dlclose);
            continue;
        }
#endif
        if (it->close) it->close();
        if (it->handle) {
            [[maybe_unused]] const int rc = dlclose(it->handle);
#if defined(_WIN32) && defined(BRL_BRT_THREADED)
            if (auto* g = brl::brt::rank_images::active.load()) g->closed(it->handle, rc);
#endif
        }
    }
    set_->plugins.clear();
    set_->plugin_idx.clear();
    set_->rows.clear();
    set_->quants.clear();
    set_->by_op.clear();
    set_->schemas.clear();
    set_->load_errors.clear();
    set_->code_probe = nullptr;
    set_->tune = TuneCache{};
    set_->no_device_code = false;
}

Registry::~Registry() { close(); }

}  /* namespace rad */
