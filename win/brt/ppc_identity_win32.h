/* Private Windows PPC launch identity, one owner per process. No device calls,
 * DLL loading or process-environment mutation. Retain through the last user. */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_launch.h"
#include "fleet/config.h"
#include "util/json.h"
#include "brl_plugin_sdk.h"
#include "brt/card_file_win32.h"
#include <bcrypt.h>
#include <psapi.h>

#include <algorithm>
#include <bit>
#include <iterator>
#include <map>
#include <memory>
#include <utility>

namespace brl::brt::ppc_identity {
using ppc_launch::Digest;
using ppc_launch::Identities;
using std::uint64_t;
using std::wstring;
using std::wstring_view;

inline constexpr uint64_t kModelBytes = 270517260288ull;
enum class Input { Profile, Model, Template };
enum class Error {
    Ok, State, Profile, Environment, Settings, Executable, Runtime, Inventory,
    Plugin, Model, Template, DigestFailure, Changed, Module, Resource, Registration
};

namespace detail {
using Native = card_file::detail::Win32;
using Stamp = card_file::detail::Stamp;
constexpr size_t kPath = 4096, kBlock = 262144, kFiles = 256;
constexpr uint64_t kText = 8ull << 20, kImage = 1ull << 30, kTotal = 4ull << 30;
constexpr wstring_view kModel = L"deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";
constexpr wstring_view kBakonModel = L"deepseek-v4.1-flash-1214-uncensored.rad";
constexpr uint64_t kBakonBytes = 284954742784ull;
constexpr wstring_view kExpert = L"ds41-1214-live-expert-profile-43l.json";
inline constexpr Digest kExpertSha{
    0xd3, 0x8a, 0xca, 0xb2, 0xe9, 0x79, 0xd2, 0x6e,
    0x18, 0x24, 0xff, 0x30, 0x6c, 0x7e, 0xd0, 0xc9,
    0x77, 0xee, 0x6c, 0xf4, 0xc0, 0x77, 0x8a, 0x01,
    0x5d, 0x44, 0x5e, 0x04, 0x80, 0x5f, 0xb3, 0xf0
};
constexpr wstring_view kTemplate = L"deepseek41-1214-minja.jinja";

static_assert(sizeof(wchar_t) == 2 && std::endian::native == std::endian::little);
static_assert(RAD_ABI_VERSION == ppc_launch::kProtocol.radiance.get());
static_assert(BRL_PLUGIN_ABI_VERSION == ppc_launch::kProtocol.sdk.get());

// Every compound field is length-prefixed in bytes. Integers are unsigned LE64.
// File SHA-256 itself has no framing. BCrypt owns the hash object buffer.
class Sha final {
    BCRYPT_ALG_HANDLE alg_ = nullptr;
    BCRYPT_HASH_HANDLE hash_ = nullptr;
    bool ok_ = false;
public:
    Sha() noexcept {
        ok_ = BCryptOpenAlgorithmProvider(&alg_, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0 &&
              BCryptCreateHash(alg_, &hash_, nullptr, 0, nullptr, 0, 0) >= 0;
    }
    Sha(const Sha&) = delete;
    Sha& operator=(const Sha&) = delete;
    ~Sha() {
        if (hash_) BCryptDestroyHash(hash_);
        if (alg_) BCryptCloseAlgorithmProvider(alg_, 0);
    }
    bool raw(const void* p, size_t n) noexcept {
        ok_ = ok_ && n <= UINT32_MAX && (!n || BCryptHashData(hash_,
            static_cast<PUCHAR>(const_cast<void*>(p)), static_cast<ULONG>(n), 0) >= 0);
        return ok_;
    }
    void field(const void* p, size_t n) noexcept {
        const uint64_t len = n;
        if (raw(&len, sizeof len)) raw(p, n);
    }
    void number(uint64_t n) noexcept { field(&n, sizeof n); }
    void text(std::string_view s) noexcept { field(s.data(), s.size()); }
    void wide(wstring_view s) noexcept { field(s.data(), s.size() * sizeof(wchar_t)); }
    void digest(const Digest& d) noexcept { field(d.data(), d.size()); }
    bool finish(Digest& d) noexcept {
        d = {};
        Digest result{};
        if (!ok_ || BCryptFinishHash(hash_, result.data(), static_cast<ULONG>(result.size()), 0) < 0 ||
            result == Digest{}) return false;
        d = result;
        ok_ = false;
        return true;
    }
};

inline bool equal(wstring_view a, wstring_view b) noexcept {
    return a.size() == b.size() && a.size() < kPath && !a.empty() &&
           CompareStringOrdinal(a.data(), static_cast<int>(a.size()), b.data(),
                                static_cast<int>(b.size()), TRUE) == CSTR_EQUAL;
}
inline wstring_view leaf(wstring_view path) { return path.substr(path.rfind(L'\\') + 1); }

inline bool local(wstring_view p) {
    return p.size() > 3 && p.size() < kPath && p[1] == L':' && p[2] == L'\\' &&
           ((p[0] >= L'A' && p[0] <= L'Z') || (p[0] >= L'a' && p[0] <= L'z')) &&
           p.find_first_of(L":*?\"<>|;", 2) == p.npos && p.find(L'\0') == p.npos;
}
inline wstring absolute(wstring p, bool relative = false) {
    if (p.empty() || p.size() >= kPath || p.find(L'\0') != p.npos) return {};
    std::replace(p.begin(), p.end(), L'/', L'\\');
    if (!local(p) && (!relative || p.front() == L'\\' || p.find(L':') != p.npos)) return {};
    wchar_t buf[kPath];
    const DWORD n = GetFullPathNameW(p.c_str(), kPath, buf, nullptr);
    if (!n || n >= kPath || !local({buf, n})) return {};
    wstring full(buf, n);
    if (full.back() == L'\\') full.pop_back();
    return full;
}
inline wstring path(std::string_view s, bool relative = false) {
    if (s.empty() || s.size() >= kPath * 4 || s.find('\0') != s.npos) return {};
    wchar_t buf[kPath];
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                                      static_cast<int>(s.size()), buf, kPath);
    return n > 0 ? absolute(wstring(buf, n), relative) : wstring{};
}
inline wstring module_path(HMODULE module) {
    wchar_t buf[kPath];
    const DWORD n = GetModuleFileNameW(module, buf, kPath);
    return n && n < kPath ? absolute(wstring(buf, n)) : wstring{};
}

// Disallow redirects in the complete path including each directory ancestor.
inline bool direct(const std::wstring& path) {
    if (!local(path)) return false;
    for (size_t i = 3;; ++i) {
        i = path.find(L'\\', i);
        const DWORD attrs = GetFileAttributesW(path.substr(0, i).c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) return false;
        if (i == path.npos) return !(attrs & FILE_ATTRIBUTE_DIRECTORY);
        if (!(attrs & FILE_ATTRIBUTE_DIRECTORY)) return false;
    }
}

struct Close { void operator()(HANDLE h) const noexcept { CloseHandle(h); } };
using Handle = std::unique_ptr<void, Close>;
inline Handle open(const wstring& p) {
    if (!local(p)) return {};
    const HANDLE h = Native{}.open(p.c_str());  // GENERIC_READ, FILE_SHARE_READ only
    return Handle(Native{}.valid(h) ? h : nullptr);
}

enum class Role : uint64_t { Exe = 1, Hip, Kernel, Architecture, Quantizer, Adjacent,
                             Profile, Model, Template, MatrixModel, BakonModel, Engine, Private };
inline constexpr wchar_t kEngine[] = L"brl_engine.dll";
// Sorted as scan() enumerates bin. The staged regression exercises every
// name in win/cmake/rank-modules.txt independently of this table.
inline constexpr const wchar_t* kRankDlls[] = {
    L"brl_diagnostics.dll", kEngine, L"brl_service.dll"
};
inline bool rank_dll(wstring_view name) {
    return std::any_of(std::begin(kRankDlls), std::end(kRankDlls),
                       [&](auto dll) { return equal(name, dll); });
}
inline Role bin_role(wstring_view name) {
    if (equal(name, kEngine)) return Role::Engine;
    return rank_dll(name) ? Role::Private : Role::Adjacent;
}
inline bool rank_dll(Role role) { return role == Role::Engine || role == Role::Private; }
inline bool plugin(Role role) {
    return role == Role::Kernel || role == Role::Architecture || role == Role::Quantizer;
}

// The rank runs this code inside the engine. Bind that image, even if a
// different module with the expected basename also appears in the loader.
inline HMODULE engine_module() noexcept {
    static wchar_t anchor;
    HMODULE base{};
    return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                              &anchor, &base) ? base : nullptr;
}
inline bool is_model(Role role) {
    return role == Role::Model || role == Role::MatrixModel || role == Role::BakonModel;
}
inline bool acceptable(Role role, const Stamp& s) {
    if (!s.valid()) return false;
    if (rank_dll(role) && s.links != 1) return false;
    if (role == Role::Model) return static_cast<uint64_t>(s.bytes) == kModelBytes;
    if (role == Role::BakonModel) return static_cast<uint64_t>(s.bytes) == kBakonBytes;
    if (role == Role::MatrixModel) return s.bytes > 0;
    const auto limit = role == Role::Profile || role == Role::Template ? kText : kImage;
    return static_cast<uint64_t>(s.bytes) <= limit;
}

struct File {
    Role role{};
    wstring name;
    Handle handle;
    Stamp stamp{};
    Digest sha{};

    bool matches(HANDLE reader) const noexcept {
        Stamp s{};
        return handle && Native{}.read(reader, s) && s == stamp;
    }
    bool stable() const {
        return (!rank_dll(role) || direct(name)) && matches(handle.get()) && matches(open(name).get());
    }
    bool acquire(Role r, const wstring& p, uint64_t& left, std::string* bytes = nullptr) {
        if (handle || (rank_dll(r) && !direct(p))) return false;
        role = r;
        name = p;
        handle = open(name);
        if (!handle || !Native{}.read(handle.get(), stamp) || !acceptable(role, stamp)) return false;
        if (!is_model(role)) {
            auto remaining = static_cast<uint64_t>(stamp.bytes);
            if (remaining > left) return false;
            left -= remaining;
            if (bytes) bytes->clear();
            Sha hash;
            unsigned char buf[65536];
            while (remaining) {
                const auto want = static_cast<DWORD>((std::min)(remaining, uint64_t{sizeof buf}));
                DWORD got = 0;
                if (!ReadFile(handle.get(), buf, want, &got, nullptr) || got != want ||
                    !hash.raw(buf, got)) return false;
                if (bytes) bytes->append(reinterpret_cast<const char*>(buf), got);
                remaining -= got;
            }
            if (!hash.finish(sha)) return false;
        }
        return stable();
    }

    void write(Sha& h) const {
        h.number(static_cast<uint64_t>(role));
        h.wide(name);
        h.wide(stamp.volume.data());
        h.number(stamp.serial);
        h.field(stamp.id.data(), stamp.id.size());
        h.number(stamp.bytes);
        h.number(stamp.created);
        h.number(stamp.written);
        h.number(stamp.changed);
        h.number(stamp.attributes);
        h.number(stamp.links);
        if (!is_model(role)) h.digest(sha);
    }

    // Borrow a live image base from the loader/registry. Confirm both the loader
    // name and the memory manager's mapped NT name against the guarded file.
    bool mapped(HMODULE module) const {
        if (!module || !handle || (role == Role::Engine && module != engine_module())) return false;
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(module, &info, sizeof info) || info.Type != MEM_IMAGE ||
            info.AllocationBase != module) return false;
        const auto loaded = module_path(module);
        if (!equal(loaded, name) || !matches(open(loaded).get())) return false;
        wchar_t expected[kPath], actual[kPath];
        const auto n = GetFinalPathNameByHandleW(handle.get(), expected, kPath, VOLUME_NAME_NT);
        const auto m = GetMappedFileNameW(GetCurrentProcess(), module, actual, kPath);
        return n && n < kPath && m && m < kPath && equal({expected, n}, {actual, m});
    }
};

struct Entry {
    Role role;
    wstring name;
    bool operator==(const Entry&) const = default;
};
using Inventory = std::vector<Entry>;

inline bool scan(Inventory& files, Role role, const wstring& dir) {
    if (!local(dir) || dir.size() + 6 >= kPath) return false;
    WIN32_FIND_DATAW data{};
    struct Search {
        HANDLE h;
        ~Search() { if (h != INVALID_HANDLE_VALUE) FindClose(h); }
    } search{FindFirstFileW((dir + L"\\*.dll").c_str(), &data)};
    if (search.h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        return role == Role::Quantizer && (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND);
    }
    const size_t first = files.size();
    do {
        const wstring_view n = data.cFileName;
        if (n.size() <= 4 || !equal(n.substr(n.size() - 4), L".dll") ||
            (data.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
            files.size() >= kFiles) return false;
        auto p = dir + L"\\" + wstring(n);
        if (!local(p)) return false;
        for (const auto& f : files)
            if (equal(leaf(f.name), n)) return false;  // ambiguous image by basename
        files.push_back({role, std::move(p)});
    } while (FindNextFileW(search.h, &data));
    if (GetLastError() != ERROR_NO_MORE_FILES) return false;
    std::sort(files.begin() + static_cast<std::ptrdiff_t>(first), files.end(),
              [](const Entry& a, const Entry& b) { return a.name < b.name; });
    return true;
}

// A bounded local snapshot checks the specific guarded build. It cannot
// authenticate the launch itself or prove continuity between observations.
struct Module {
    HMODULE base{};
    std::wstring path;
};
inline constexpr size_t max_modules = 2048;

inline bool local_modules(std::vector<Module>& out) {
    if (!out.empty()) return false;
    HMODULE before[max_modules], after[max_modules];
    DWORD bytes{}, again{};
    const auto proc = GetCurrentProcess();
    if (!EnumProcessModules(proc, before, sizeof before, &bytes) ||
        !bytes || bytes > sizeof before || bytes % sizeof(HMODULE)) return false;
    const size_t count = bytes / sizeof(HMODULE);
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!before[i]) return false;
        auto path = module_path(before[i]);
        if (path.empty()) return false;
        out.push_back({before[i], std::move(path)});
    }
    return EnumProcessModules(proc, after, sizeof after, &again) && again == bytes &&
           std::equal(before, before + count, after);
}

// All rank DLLs must be mapped once from the guarded bin directory. Bind
// each handle to its own file, including the anchor in the running engine.
template<class Verify>
inline bool rank_modules(const Inventory& list, const std::vector<Module>& loaded, Verify verify) {
    size_t count = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        const auto& f = list[i];
        if (!rank_dll(f.role)) continue;
        HMODULE base{};
        for (const auto& m : loaded) {
            if (!equal(leaf(m.path), leaf(f.name))) continue;
            if (base || !m.base || !equal(m.path, f.name)) return false;
            base = m.base;
        }
        if (!base || !verify(i, base)) return false;
        ++count;
    }
    return count == std::size(kRankDlls);
}

// Baseline DS1214 names libr4d,libref. Registry::load_dirs inserts libgeneric
// after its importer libr4d. With DSpark, dspark_layout also binds spechub's
// position. Preserve one inventory order independent of the selected subset.
inline constexpr wstring_view kKernelOrder[] = {L"libr4d.dll", L"libgeneric.dll", L"libref.dll"};

// The separate, statically linked threaded observer has its own pinned set.
enum class Program { Radiance, Threaded };
inline bool scan_bin(Inventory& files, const wstring& bin, Program program) {
    if (!scan(files, Role::Adjacent, bin)) return false;
    size_t found = 0;
    for (auto& f : files) {
        const auto role = bin_role(leaf(f.name));
        if (!rank_dll(role)) continue;
        if (program != Program::Radiance || f.role != Role::Adjacent) return false;
        f.role = role;
        ++found;
    }
    // scan rejects duplicate basenames across all directories.
    return program == Program::Threaded || found == std::size(kRankDlls);
}

// Include every DLL in the digest, even kernels filtered out after staging.
inline bool inventory(const wstring& home, const wstring& bin, Inventory& out, bool draft = false,
                      Program program = Program::Radiance) {
    if (!local(home) || !local(bin)) return false;
    Inventory files;
    if (!scan(files, Role::Kernel, home + L"\\kernels") ||
        !scan(files, Role::Architecture, home + L"\\architectures") ||
        !scan(files, Role::Quantizer, home + L"\\quantizers") ||
        !scan_bin(files, bin, program)) return false;
    const auto find = [&](Role r, wstring_view n) {
        return std::find_if(files.begin(), files.end(), [&](const Entry& f) {
            return f.role == r && equal(leaf(f.name), n);
        });
    };
    if (find(Role::Architecture, L"deepseek41.dll") == files.end() ||
        (draft && find(Role::Kernel, L"spechub.dll") == files.end())) return false;
    size_t count = 0;
    const auto promote = [&](Role role, wstring_view name) {
        auto it = find(role, name);
        if (it == files.end()) return false;
        it->role = role == Role::Adjacent ? Role::Hip : role;
        std::rotate(files.begin() + static_cast<std::ptrdiff_t>(count++), it, it + 1);
        return true;
    };
    for (const auto name : kKernelOrder)
        if (!promote(Role::Kernel, name)) return false;
    if (!promote(Role::Adjacent, L"amdhip64_7.dll")) return false;
    out = std::move(files);
    return true;
}

struct Environment {
    wstring home;
    Digest digest{};
    std::vector<std::string> legacy;
};

inline bool common(wstring_view key) {
    if (key == L"BRILLIANCE_PPC_RANK" || key == L"BRILLIANCE_PPC_RANK_CARD" || key == L"BRILLIANCE_PPC_LOG" ||
        key == L"BRILLIANCE_STOP_LOG" || key == L"HIP_VISIBLE_DEVICES") return false;
    for (auto prefix : {L"RADIANCE_", L"R4D_", L"BRILLIANCE_", L"BRL_", L"HIP_", L"HSA_",
                        L"ROCR_", L"AMD_", L"GPU_", L"CUDA_", L"ROCM_"})
        if (key.starts_with(prefix)) return true;
    return key == L"PATH";
}

// Preserve the existing ident.config fold separately, including its prefix
// exclusions. The stronger descriptor uses exact exclusions and includes VMM.
inline bool legacy_record(wstring_view s, Environment& out) {
    if (!(s.starts_with(L"RADIANCE_") || s.starts_with(L"R4D_") || s.starts_with(L"BRILLIANCE_")) ||
        s.starts_with(L"BRILLIANCE_PPC_RANK") || s.starts_with(L"BRILLIANCE_VMM") ||
        s.starts_with(L"BRILLIANCE_PPC_LOG") || s.starts_with(L"BRILLIANCE_STOP_LOG")) return true;
    const int n = static_cast<int>(s.size());
    const int bytes = WideCharToMultiByte(CP_OEMCP, 0, s.data(), n, nullptr, 0, nullptr, nullptr);
    if (bytes <= 0) return false;
    auto& line = out.legacy.emplace_back(static_cast<size_t>(bytes), '\0');
    return WideCharToMultiByte(CP_OEMCP, 0, s.data(), n, line.data(), bytes, nullptr, nullptr) == bytes;
}

// Span includes both terminating NULs. Never log this block or its entries.
inline bool parse_environment(wstring_view block, Environment& out) {
    if (block.size() < 2 || block.size() > kBlock || !block.ends_with(wstring_view(L"\0\0", 2)))
        return false;
    Environment env;
    std::map<wstring, wstring_view> rows;
    size_t count = 0;
    while (block.size() > 1) {
        const auto len = block.find(L'\0');
        if (!len || len > 32767 || ++count > 4096) return false;
        const auto line = block.substr(0, len);
        block.remove_prefix(len + 1);
        if (line.front() == L'=') continue;  // hidden drive working directories
        const auto split = line.find(L'=');
        if (!split || split == line.npos || split > 1024) return false;
        wstring key(line.substr(0, split));
        for (auto& c : key)
            if (c >= L'a' && c <= L'z') c = static_cast<wchar_t>(c - L'a' + L'A');
        if (!common(key)) continue;
        if (!rows.emplace(key, line.substr(split + 1)).second || !legacy_record(line, env)) return false;
    }
    const auto home = rows.find(L"RADIANCE_HOME"), mb = rows.find(L"BRILLIANCE_MAILBOX_SECTIONS");
    if (home == rows.end() || home->second.size() >= kPath || mb == rows.end() ||
        (mb->second != L"1" && mb->second != L"on")) return false;
    env.home = absolute(wstring(home->second));
    if (env.home.empty()) return false;
    Sha hash;
    hash.text("brt/ds1214/environment/1");
    hash.number(rows.size());
    for (const auto& [k, v] : rows) {
        hash.wide(k);
        hash.wide(v);
    }
    if (!hash.finish(env.digest)) return false;
    std::sort(env.legacy.begin(), env.legacy.end());
    out = std::move(env);
    return true;
}

inline bool process_environment(Environment& out) {
    struct Block {
        wchar_t* p = GetEnvironmentStringsW();
        ~Block() { if (p) FreeEnvironmentStringsW(p); }
    } block;
    if (!block.p) return false;
    for (size_t i = 1; i < kBlock; ++i)
        if (!block.p[i - 1] && !block.p[i]) return parse_environment({block.p, i + 1}, out);
    return false;
}

// Known local TP4 layouts. The launcher stages one isolated plugin home,
// including any overlay. Rank registration must match the resolved imports.
struct Layout {
    wstring_view name, architecture;
    uint64_t bytes;
    std::vector<wstring_view> kernels;
};
inline const Layout* layout(const rad::Config& c) {
    static const std::vector<wstring_view> automatic{
        L"glm.dll", L"ktqi.dll", L"libavx.dll", L"libr4d.dll", L"spechub.dll", L"libgeneric.dll", L"libref.dll"};
    static const Layout rows[]{
        {L"ling-3.0-flash-sante-w4a8.rad", L"bailing_hybrid.dll", 68827367744ull,
            {L"libr4d.dll", L"libgeneric.dll", L"libavx.dll"}},
        {L"gpt-oss-120b-iq4r-v4.rad", L"gptoss.dll", 69054034272ull,
            {L"libr4d.dll", L"libgeneric.dll", L"libref.dll"}},
        {L"hy4-flash-exl3-v3-m410.rad", L"hyv4flash.dll", 150193049600ull,
            {L"libr4d.dll", L"libgeneric.dll", L"libavx.dll", L"ktqi.dll", L"spechub.dll"}},
        {L"mistral-medium-3.5-q4ks-eagle.rad", L"mistral3.dll", 76290107192ull, automatic},
        {L"ornith-1.5-122b-w4a8-dflash2.rad", L"qwen35_fp8.dll", 68744216576ull, automatic},
        {L"glm53-flash-iqr-v4-mtp.rad", L"glm5next.dll", 174594022936ull,
            {L"glm.dll", L"libr4d.dll", L"libgeneric.dll", L"libavx.dll", L"libref.dll"}},
        {L"ernie55-iq3rs-iq8r-h8-dspark-experimental.rad", L"ernie55.dll", 128977899840ull,
            {L"libr4d_ernie55.dll", L"libr4d.dll", L"libgeneric.dll"}},
        {L"qwen3.8-next-flash-iqr-v4.rad", L"qwen4exp_fp8.dll", 121678372864ull, automatic},
        {L"ling-3.0-flash-sante-exl3-v3-m300.rad", L"bailing_ktq.dll", 51219756032ull,
            {L"libr4d.dll", L"libgeneric.dll", L"libavx.dll", L"ktqi.dll"}}
    };
    static const Layout looper{L"qwen3.8-next-flash-iqr-v4.rad", L"qwen4exp_fp8.dll", 121678372864ull,
        {L"glm.dll", L"ktqi.dll", L"libavx.dll", L"libr4d.dll", L"loopk.dll", L"spechub.dll",
         L"libgeneric.dll", L"libref.dll"}};
    if (c.draft_coupling || c.draft_verify_traversal ||
        equal(leaf(path(c.expert_profile)), kExpert) ||
        c.tp != 4 || !c.process_per_card || !c.tp_wire_exact || c.ppc_pin_limit_gib > 0 ||
        !c.weight_sidecar.empty() || !c.draft_model.empty() || !c.prefill_model.empty()) return nullptr;
    const auto p = path(c.model);
    for (const auto& row : rows) {
        if (!equal(leaf(p), row.name)) continue;
        const bool ernie = row.architecture == L"ernie55.dll";
        if (ernie != !c.override_chat_template.empty() ||
            (ernie || row.architecture == L"glm5next.dll") != !c.expert_profile.empty()) return nullptr;
        if (c.plugin_options.empty()) return &row;
        if (row.name != looper.name || c.plugin_options.size() != 1 ||
            c.plugin_options.begin()->first != "qwen4exp_fp8") return nullptr;
        const auto& opts = c.plugin_options.begin()->second;
        if (opts.size() == 3 && opts.contains("looper-mode") && opts.at("looper-mode").value == "flash-next" &&
            opts.contains("looper-passes") && opts.at("looper-passes").value == "2" &&
            opts.contains("looper-adapter") &&
            equal(leaf(path(opts.at("looper-adapter").value)), L"ckpt_final.safetensors")) return &looper;
    }
    return nullptr;
}

inline const Layout* dspark_layout(const rad::Config& c) {
    static const Layout coupled{kModel, L"deepseek41.dll", kModelBytes,
        {L"libr4d.dll", L"libgeneric.dll", L"spechub.dll", L"libref.dll"}};
    static const Layout bakon{kBakonModel, L"deepseek41.dll", kBakonBytes, coupled.kernels};
    if (equal(leaf(path(c.model)), kBakonModel))
        return c.kernel_hierarchy == std::vector<std::string>{"libr4d", "spechub", "libref"}
            ? &bakon : nullptr;
    static const Layout pearce{kModel, L"deepseek41.dll", kModelBytes,
        {L"pearce_r4d.dll", L"libr4d.dll", L"libgeneric.dll", L"spechub.dll", L"libref.dll"}};
    if (c.kernel_hierarchy == std::vector<std::string>{"pearce_r4d", "libr4d", "spechub", "libref"})
        return &pearce;
    return c.kernel_hierarchy == std::vector<std::string>{"libr4d", "spechub", "libref"}
        ? &coupled : nullptr;
}

inline bool ds1214(const rad::Config& c) {
    const auto model = path(c.model);
    if (equal(leaf(model), kBakonModel)) {
        if (c.tp != 4 || c.n_spec != 5 || !c.override_chat_template.empty() ||
            !c.expert_profile.empty()) return false;
    } else if ((c.tp != 2 && c.tp != 4) || !equal(leaf(model), kModel) ||
               !equal(leaf(path(c.override_chat_template)), kTemplate) ||
               (!c.expert_profile.empty() && !equal(leaf(path(c.expert_profile)), kExpert))) return false;
    if (!c.plugin_options.empty() || !c.weight_sidecar.empty() || !c.prefill_model.empty() ||
        !c.draft_model.empty() || (c.kv_cache_dtype != "bf16" && c.kv_cache_dtype != "fp8") ||
        c.draft_verify_block || c.draft_depth_adaptive || c.draft_window != rad::DraftWindow::Fixed ||
        /* Radiance 2.12.0 turns --draft-hybrid on by default. With no draft head (n_spec 0) the
         * scheduler turns it off, so only a drafting run must have it off, as its proofs ran. */
        c.draft_suffix || (c.draft_hybrid && c.n_spec > 0) || c.draft_hybrid_max || c.draft_depth0 ||
        c.draft_max_lanes || c.draft_min_accept != 0 || c.draft_short_from > 0 ||
        c.spec_ngram || c.dspark_walk || c.pipe_remote_drafter || !c.debug_draft_oracle.empty()) return false;
    if (c.n_spec == 0)
        return !c.draft_coupling && !c.draft_verify_traversal &&
               c.kernel_hierarchy == std::vector<std::string>{"libr4d", "libref"};
    return c.n_spec == 5 && c.tp_wire_exact && c.draft_coupling && c.draft_verify_traversal && dspark_layout(c);
}

inline bool supports_binding(const rad::Config& c) {
    return layout(c) || ds1214(c);
}

// Validate the bounded bytes that were hashed. Never accept the generic
// parser's empty-profile fallback, or infer draft-layer widths from the trunk.
inline bool expert_shape(const std::string& text) {
    bool over = false, deep = false;
    const auto j = rad::Json::parse_container(text, &over, &deep);
    if (over || deep || !j.is_object() || !j.contains("format") ||
        j["format"] != "radiance-expert-stats/1" || !j.contains("counts")) return false;
    auto field = [&](const char* key, uint64_t expected) {
        return j.contains(key) && j[key].is_number_unsigned() && j[key].get<uint64_t>() == expected;
    };
    if (!field("tp", 4) || !field("n_trunk_layers", 40) || !field("n_layers", 43) ||
        !j.contains("layer_experts") || !j["layer_experts"].is_array() ||
        j["layer_experts"].size() != 43) return false;
    const auto& counts = j["counts"];
    if (!counts.contains("decode")) return false;
    for (const char* key : {"decode", "draft"}) {
        if (!counts.contains(key)) continue;
        const auto& rows = counts[key];
        if (!rows.is_array() || rows.size() != 43) return false;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& width = j["layer_experts"][i];
            const auto& row = rows[i];
            if (!row.is_array() || !width.is_number_unsigned() ||
                width.get<uint64_t>() != row.size() || (i < 40 && row.size() != 384)) return false;
            uint64_t sum = 0;
            for (const auto& v : row) {
                if (!v.is_number_unsigned() || v.get<uint64_t>() > UINT64_MAX - sum) return false;
                sum += v.get<uint64_t>();
            }
            if (i < 40 && std::string_view(key) == "decode" && !sum) return false;
        }
    }
    return true;
}

// Keep every companion open with FILE_SHARE_READ through rank exit.
// Digest the exact ordered files on both sides of the launch descriptor.
struct Companions {
    const Layout* row{};
    const Layout* draft{};
    std::vector<File> extra;
    std::string expert_bytes;
    bool embedded_chat() const { return draft && draft->name == kBakonModel; }
    bool acquire_expert(const rad::Config& c, uint64_t& left) {
        const auto p = path(c.expert_profile);
        return equal(leaf(p), kExpert) &&
               extra.emplace_back().acquire(Role::Profile, p, left, &expert_bytes) &&
               extra.back().sha == kExpertSha && expert_shape(expert_bytes);
    }
    bool acquire(const rad::Config& c, File& model, File& chat, uint64_t& left) {
        row = layout(c);
        const auto m = path(c.model), t = path(c.override_chat_template);
        if (!row) {
            if (!ds1214(c)) return false;
            draft = dspark_layout(c);
            if (embedded_chat()) return model.acquire(Role::BakonModel, m, left);
            return model.acquire(Role::Model, m, left) &&
                   chat.acquire(Role::Template, t, left) &&
                   (c.expert_profile.empty() || acquire_expert(c, left));
        }
        if (!model.acquire(Role::MatrixModel, m, left) ||
            static_cast<uint64_t>(model.stamp.bytes) != row->bytes ||
            (!t.empty() && !chat.acquire(Role::Template, t, left)) ||
            (!c.override_chat_template.empty() && !chat.handle)) return false;
        if (!c.expert_profile.empty() &&
            !extra.emplace_back().acquire(Role::Profile, path(c.expert_profile), left)) return false;
        if (!c.plugin_options.empty()) {
            auto adapter = path(c.plugin_options.begin()->second.at("looper-adapter").value);
            if (!extra.emplace_back().acquire(Role::Adjacent, adapter, left)) return false;
            adapter.replace(adapter.rfind(L'.'), wstring::npos, L".json");
            if (!extra.emplace_back().acquire(Role::Profile, adapter, left)) return false;
        }
        return true;
    }
    bool stable(const File& chat) const {
        if ((chat.handle || (!row && !embedded_chat())) && !chat.stable()) return false;
        return std::all_of(extra.begin(), extra.end(), [](const File& f) { return f.stable(); });
    }
};

// ModelEntry::args is the parser's ordered merged flag vector, including
// launcher overrides. Bind the post-parse DS1214 settings and defaults too.
inline bool settings(const rad::fleet::FleetConfig& fleet, const Environment& env, Digest& out) {
    if (fleet.models.size() != 1 || !fleet.virtuals.empty()) return false;
    const auto& m = fleet.models.front();
    const auto& c = m.cfg;
    const auto* matrix = layout(c);
    if ((!matrix && !ds1214(c)) || !equal(path(c.radiance_home), env.home) ||
        m.args.empty() || m.args.size() > 2048) return false;
    Sha h;
    h.text(matrix ? "brt/tp4/settings/1" : "brt/ds1214/settings/2");
    h.digest(env.digest);
    h.number(m.args.size());
    size_t left = 1u << 20;
    const auto add = [&](const std::string& s) {
        if (s.size() > 32767 || s.size() > left || s.find('\0') != s.npos) return false;
        left -= s.size();
        h.text(s);
        return true;
    };
    for (const auto& arg : m.args) if (!add(arg)) return false;
    if (!matrix) {
        h.number(c.kernel_hierarchy.size());
        if (!add(c.expert_profile) || !add(c.expert_split)) return false;
        h.number(static_cast<uint64_t>(c.draft_window));
        h.number(c.draft_coupling);
        h.number(c.draft_verify_traversal);
        h.number(c.draft_verify_block);
        h.number(c.draft_depth_adaptive);
        h.number(c.dspark_walk);
    }
    if (matrix) {
        h.number(c.kernel_hierarchy.size());
        if (!add(c.expert_profile)) return false;
        for (const auto& [plugin, options] : c.plugin_options) {
            if (!add(plugin)) return false;
            for (const auto& [key, option] : options)
                if (!add(key) || !add(option.value)) return false;
        }
    }
    for (auto* s : {&m.name, &c.model, &c.override_chat_template, &c.radiance_home})
        if (!add(*s)) return false;
    for (const auto& kernel : c.kernel_hierarchy) if (!add(kernel)) return false;
    for (auto* s : {&c.host, &c.placement,
                    &c.kv_cache_dtype, &fleet.disk_tier, &c.api_key_env, &c.api_key})
        if (!add(*s)) return false;
    const std::int64_t values[] = {
        c.tp, c.tp_wire_exact, c.p2p, c.tp_attn_rows, c.shard_attn, c.shard_trunk,
        c.max_tok, c.max_seqs, c.max_ctx, c.n_spec, c.deterministic, c.prefix_cache_mib,
        c.prefill_stage_static, c.host_pool_mib, c.host_headroom_mib, c.host_pool_noncoherent,
        c.weights_disk_tier, c.expert_ram_mib, c.gpu_headroom_mib, c.gpu_memory_mib,
        c.override_add_bos, c.weight_prefetch, c.row_prefetch, c.plan_only, c.kv_resident,
        static_cast<int>(c.ngram_placement), static_cast<int>(c.embedding_placement),
        c.process_per_card, c.port, fleet.load_timeout_ms, fleet.drain_timeout_ms,
        fleet.host_mib, fleet.pinned_numa_node, fleet.queue_reserve, fleet.stuck_exit_ms
    };
    h.number(std::size(values));
    for (auto v : values) h.number(static_cast<uint64_t>(v));
    h.number(std::bit_cast<uint64_t>(c.ppc_pin_limit_gib));
    return h.finish(out);
}

inline bool manifest(const std::vector<File>& images, const wstring& home, Digest& out) {
    Sha h;
    h.text("brt/ds1214/activation/1");
    h.number(RAD_ABI_VERSION);
    h.number(BRL_PLUGIN_ABI_VERSION);
    h.wide(home);
    h.number(images.size());
    for (const auto& f : images) f.write(h);
    return h.finish(out);
}

inline bool configuration(const File& exe, const File& profile, const File& model,
                          const File& chat, const Digest& effective, Digest& out, const Companions* companions = nullptr) {
    Sha h;
    h.text("brt/ds1214/config/1");
    exe.write(h);
    profile.write(h);
    model.write(h);
    if (companions && companions->row) {
        h.text("brt/tp4/inputs/1");
        h.number(chat.handle ? 1 : 0);
        if (chat.handle) chat.write(h);
        h.number(companions->extra.size());
        for (const auto& f : companions->extra) f.write(h);
    } else if (companions && companions->embedded_chat()) {
        // The locked model also supplies the template. Never accept an external companion.
        if (chat.handle || !companions->extra.empty() || model.role != Role::BakonModel) return false;
        h.text("brt/ds1214/embedded-chat/1");
    } else {
        chat.write(h);
        if (companions && !companions->extra.empty()) {
            h.text("brt/ds1214/expert/1");
            for (const auto& f : companions->extra) f.write(h);
        }
    }
    h.digest(effective);
    return h.finish(out);
}

// The inventory includes staged-only kernels and adjacent dependencies.
// Registration is a separate, ordered subset. For this qualification every
// architecture and quantizer in the single home must register successfully.
template<class Plugins, class Mapped>
inline bool registration(const std::vector<File>& images, const Plugins& plugins,
                         HMODULE selected, Mapped mapped) {
    if (!selected || plugins.size() <= std::size(kKernelOrder) || plugins.size() > images.size())
        return false;
    size_t i = 0;
    bool found = false;
    for (const auto& f : images) {
        if (i < std::size(kKernelOrder)) {
            if (f.role != Role::Kernel || !equal(leaf(f.name), kKernelOrder[i])) return false;
        } else if (f.role == Role::Hip || f.role == Role::Adjacent || rank_dll(f.role) ||
                   f.role == Role::Kernel) {
            continue;
        }
        if (i >= plugins.size()) return false;
        const auto& p = plugins[i];
        const unsigned kind = f.role == Role::Kernel ? RAD_PLUGIN_KERNEL :
                              f.role == Role::Architecture ? RAD_PLUGIN_ARCH : RAD_PLUGIN_QUANT;
        const auto handle = static_cast<HMODULE>(p.handle);
        if (p.order != static_cast<int>(i) || p.kind != kind || !handle || !mapped(f, handle))
            return false;
        if (f.role == Role::Architecture && detail::equal(detail::leaf(f.name), L"deepseek41.dll"))
            found = selected == handle;
        ++i;
    }
    return found && i == plugins.size();
}

}  // namespace detail

// Serial launch-time owner. Any failed check must abort the launch. No
// publication from an incomplete capture, and no successful second capture.
class Frozen final {
    using File = detail::File;
    using Role = detail::Role;
    enum class Phase { Empty, Profile, Supervisor, Rank, Failed };
    Phase phase_ = Phase::Empty;
    detail::Environment env_;
    detail::Inventory list_;
    std::vector<File> images_;
    File exe_, profile_, model_, chat_;
    detail::Companions companions_;
    wstring bin_;
    uint64_t left_ = detail::kTotal;
    Digest effective_{};
    Identities ids_{};

    bool ready() const { return phase_ == Phase::Supervisor || phase_ == Phase::Rank; }
    bool stable() const {
        detail::Inventory now;
        if (!exe_.stable() || !profile_.stable() || !model_.stable() || !companions_.stable(chat_) ||
            !detail::inventory(env_.home, bin_, now) || now != list_) return false;
        for (const auto& f : images_) if (!f.stable()) return false;
        return true;
    }

    Error capture(const rad::fleet::FleetConfig& fleet, bool rank, wstring_view block) {
        if (phase_ != Phase::Profile) return Error::State;
        phase_ = Phase::Failed;
        if (!(rank ? detail::process_environment(env_) : detail::parse_environment(block, env_)))
            return Error::Environment;
        if (detail::path(fleet.path, true) != profile_.name || !profile_.stable()) return Error::Profile;
        if (!detail::settings(fleet, env_, effective_)) return Error::Settings;
        const auto& cfg = fleet.models.front().cfg;
        if (!companions_.acquire(cfg, model_, chat_, left_)) return Error::Model;
        const auto exe = detail::module_path(nullptr);
        if (!detail::equal(detail::leaf(exe), L"radiance.exe") ||
            !exe_.acquire(Role::Exe, exe, left_) ||
            !exe_.mapped(GetModuleHandleW(nullptr))) return Error::Executable;
        bin_ = exe.substr(0, exe.rfind(L'\\'));
        if (!detail::inventory(env_.home, bin_, list_, companions_.draft != nullptr))
            return Error::Inventory;
        images_.reserve(list_.size());
        for (const auto& e : list_) {
            auto& f = images_.emplace_back();
            if (!f.acquire(e.role, e.name, left_))
                return e.role == Role::Hip || detail::rank_dll(e.role) ? Error::Runtime : Error::Plugin;
            if (e.role == Role::Hip) ids_.runtime = f.sha;
        }
        std::vector<detail::Module> loaded;
        if (!detail::local_modules(loaded) || !rank_modules(loaded)) return Error::Module;
        ids_.executable = exe_.sha;
        if (!detail::manifest(images_, env_.home, ids_.plugins) ||
            !detail::configuration(exe_, profile_, model_, chat_, effective_, ids_.config, &companions_))
            return Error::DigestFailure;
        if (!stable()) return Error::Changed;
        phase_ = rank ? Phase::Rank : Phase::Supervisor;
        return Error::Ok;
    }

    bool rank_modules(const std::vector<detail::Module>& loaded) const {
        return detail::rank_modules(list_, loaded, [&](size_t i, HMODULE base) {
            return images_[i].mapped(base);
        });
    }

    // Inspect only the local process. No GetModuleHandle by basename.
    bool modules(HMODULE hip) const {
        std::vector<detail::Module> loaded;
        if (!hip || !exe_.mapped(GetModuleHandleW(nullptr)) ||
            !detail::local_modules(loaded) || !rank_modules(loaded)) return false;
        bool seen = false;
        for (const auto& m : loaded) {
            for (const auto& f : images_) {
                if (detail::rank_dll(f.role) || !detail::equal(detail::leaf(m.path), detail::leaf(f.name)))
                    continue;
                if (!f.mapped(m.base)) return false;
                if (f.role == Role::Hip) {
                    if (seen || m.base != hip) return false;
                    seen = true;
                }
            }
        }
        return seen;
    }

public:
    Frozen() = default;
    Frozen(const Frozen&) = delete;
    Frozen& operator=(const Frozen&) = delete;

    // Call before fleet::load on both sides. Use the same absolute --config.
    [[nodiscard]] Error lock_profile(std::string_view path) noexcept try {
        if (phase_ != Phase::Empty) return Error::State;
        phase_ = Phase::Failed;
        if (!profile_.acquire(Role::Profile, detail::path(path, true), left_)) return Error::Profile;
        phase_ = Phase::Profile;
        return Error::Ok;
    } catch (...) { return Error::Resource; }

    // Pass the complete, finalized CreateProcessW child environment, never the
    // supervisor's ambient environment. Check every other block with check_child.
    [[nodiscard]] Error supervisor(const rad::fleet::FleetConfig& fleet,
                                   wstring_view child) noexcept try {
        return capture(fleet, false, child);
    } catch (...) { return Error::Resource; }

    [[nodiscard]] Error check_child(wstring_view child) const noexcept try {
        if (phase_ != Phase::Supervisor) return Error::State;
        detail::Environment other;
        return detail::parse_environment(child, other) && other.digest == env_.digest &&
               other.legacy == env_.legacy ? Error::Ok : Error::Environment;
    } catch (...) { return Error::Resource; }

    [[nodiscard]] Error rank(const rad::fleet::FleetConfig& fleet) noexcept try {
        return capture(fleet, true, {});
    } catch (...) { return Error::Resource; }

    [[nodiscard]] Error identities(Identities& out) const noexcept try {
        out = {};
        if (!ready()) return Error::State;
        if (!stable()) return Error::Changed;
        out = ids_;
        return Error::Ok;
    } catch (...) { return Error::Resource; }

    std::int64_t model_bytes() const noexcept { return model_.stamp.bytes; }
    // Parse the same immutable bytes that contributed to IDENT, after agreement.
    const std::string* expert(const std::string& path) const {
        if (phase_ != Phase::Rank || companions_.row || companions_.extra.size() != 1 ||
            companions_.expert_bytes.empty()) return nullptr;
        const auto& f = companions_.extra.front();
        return detail::path(path) == f.name && f.sha == detail::kExpertSha && f.stable()
            ? &companions_.expert_bytes : nullptr;
    }
    bool external_chat() const noexcept { return !!chat_.handle; }
    const wstring& executable() const noexcept { return exe_.name; }

    // Check the parsed entry again before handoff. This never consults the
    // live environment or hashes a rank's later device-specific plan.
    [[nodiscard]] Error check_settings(const rad::fleet::FleetConfig& fleet) const noexcept try {
        if (!ready()) return Error::State;
        Digest now{};
        return detail::path(fleet.path, true) == profile_.name &&
               detail::settings(fleet, env_, now) && now == effective_ ? Error::Ok : Error::Settings;
    } catch (...) { return Error::Resource; }

    // Only the legacy environment suffix. Feed the existing model/scalar/
    // prefill hash as seed. Never sample the live environment during IDENT.
    [[nodiscard]] bool fold_environment(uint64_t& seed) const noexcept {
        if (!ready()) return false;
        for (const auto& s : env_.legacy) seed = rad::ppc::fnv1a(s.c_str(), s.size() + 1, seed);
        return true;
    }

    [[nodiscard]] bool matches_reader(Input which, HANDLE reader) const noexcept {
        if (which == Input::Profile)
            return (phase_ == Phase::Profile || ready()) && profile_.matches(reader);
        if (!ready()) return false;
        if (which == Input::Model) return model_.matches(reader);
        return which == Input::Template && chat_.matches(reader);
    }

    [[nodiscard]] Error verify_runtime(HMODULE hip) const noexcept try {
        if (phase_ != Phase::Rank) return Error::State;
        return modules(hip) ? Error::Ok : Error::Module;
    } catch (...) { return Error::Resource; }

    // Call for every stage_, even if the hierarchy will unstage the DLL.
    [[nodiscard]] Error verify_stage(HMODULE module) const noexcept try {
        if (phase_ != Phase::Rank) return Error::State;
        if (module) {
            const auto p = detail::module_path(module);
            for (const auto& f : images_)
                if (detail::plugin(f.role) &&
                    detail::equal(p, f.name) && f.mapped(module)) return Error::Ok;
        }
        return Error::Module;
    } catch (...) { return Error::Resource; }

    // Pass the complete Registry::plugins() view and the handle of the
    // architecture picked by the loader. The registry keeps the modules live.
    template<class Plugins>
    [[nodiscard]] Error verify_rank_modules(HMODULE hip, const Plugins& plugins,
                                            HMODULE selected) const noexcept try {
        if (phase_ != Phase::Rank) return Error::State;
        if (!stable()) return Error::Changed;
        if (!selected || plugins.size() > images_.size() || !modules(hip)) return Error::Module;
        if (const auto* row = companions_.row ? companions_.row : companions_.draft) {
            size_t index = 0;
            bool found = false;
            auto consume = [&](const File& file, unsigned kind) {
                if (index >= plugins.size()) return false;
                const auto& p = plugins[index];
                const auto handle = static_cast<HMODULE>(p.handle);
                if (p.order != static_cast<int>(index) || p.kind != kind || !file.mapped(handle)) return false;
                if (kind == RAD_PLUGIN_ARCH && detail::equal(detail::leaf(file.name), row->architecture))
                    found = selected == handle;
                ++index;
                return true;
            };
            for (const auto name : row->kernels) {
                const auto it = std::find_if(images_.begin(), images_.end(), [&](const File& file) {
                    return file.role == Role::Kernel && detail::equal(detail::leaf(file.name), name);
                });
                if (it == images_.end() || !consume(*it, RAD_PLUGIN_KERNEL)) return Error::Registration;
            }
            for (const auto& f : images_) {
                if (f.role == Role::Architecture && !consume(f, RAD_PLUGIN_ARCH)) return Error::Registration;
                if (f.role == Role::Quantizer && !consume(f, RAD_PLUGIN_QUANT)) return Error::Registration;
            }
            return found && index == plugins.size() ? Error::Ok : Error::Registration;
        }
        return detail::registration(images_, plugins, selected, [](const File& f, HMODULE h) {
            return f.mapped(h);
        }) ? Error::Ok : Error::Registration;
    } catch (...) { return Error::Resource; }
};

}  // namespace brl::brt::ppc_identity
#endif
