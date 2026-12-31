/* DS1214 TP2. Pin the entire reviewed plugin and dependency set before
 * staging. The runner owns this one-shot object through registry close. */
#pragma once
#if defined(_WIN32)
#include "brt/ppc_images_win32.h"
#include <atomic>

namespace brl::brt::rank_images {
namespace id = ppc_identity::detail;
namespace modules = ppc_images::detail;
using id::Role;
using ppc_identity::Digest;

namespace detail {
// audit120 inventory A3EBC81B...8511. SHA-256 over sorted relative ASCII
// paths including a NUL then each raw 32-byte digest. No ambient trust list.
inline bool approved(const std::vector<id::File>& files) {
    if (files.size() != 74) return false;
    std::map<std::string, Digest> rows;
    for (const auto& f : files) {
        std::string key;
        switch (f.role) {
        case Role::Kernel: key = "kernels/"; break;
        case Role::Architecture: key = "architectures/"; break;
        case Role::Quantizer: key = "quantizers/"; break;
        case Role::Hip: case Role::Adjacent: key = "bin/"; break;
        default: return false;
        }
        for (auto c : id::leaf(f.name)) {
            if (c < 32 || c > 126) return false;
            key.push_back(static_cast<char>(c));
        }
        if (f.sha == Digest{} || !rows.emplace(key, f.sha).second) return false;
    }
    id::Sha sha;
    for (const auto& [k, v] : rows)
        if (!sha.raw(k.c_str(), k.size()+1) || !sha.raw(v.data(), v.size())) return false;
    Digest digest{};
    constexpr Digest expected{0xba,0x6f,0x3b,0x77,0x64,0xcb,0x4a,0x4c,0x1b,0x1f,0x8d,0x9b,0xf7,0x9c,0x18,0x3f,
                              0x8b,0x9b,0xbc,0xe7,0xb6,0x62,0x14,0x52,0x1d,0x4b,0xb8,0xeb,0x53,0x95,0x94,0x32};
    return sha.finish(digest) && digest == expected;
}
}  // namespace detail

class Owner final {
    std::wstring home_, bin_;
    id::Inventory inventory_, ordered_;
    std::vector<id::File> files_;
    id::File executable_;
    std::array<void*,65> live_{};
    std::array<bool,65> seen_{};
    size_t pending_ = 65;
    bool started_{}, held_{}, initial_{}, selected_{}, finished_{};
    std::atomic<bool> failed_{};
    bool refuse() noexcept { failed_.store(true); return false; }
    const id::File* find(std::wstring_view path) const {
        for (const auto& f : files_) if (id::equal(path, f.name)) return &f;
        return nullptr;
    }
    bool snapshot() const {
        std::vector<modules::Module> loaded;
        auto exe = GetModuleHandleW(nullptr);
        return stable() && executable_.mapped(exe) && modules::local_modules(loaded) &&
            modules::match_modules<id::Program::Threaded>(ordered_, bin_, exe, live_, loaded, [&](size_t i, HMODULE h) {
                auto* f = i+1 == ordered_.size() ? &executable_ : find(ordered_[i].name);
                return f && f->mapped(h);
            });
    }
public:
    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;

    // File-only preparation also runs in the host build. The executing
    // process must pass a separate mapped-image check before plugin use.
    [[nodiscard]] bool acquire(const std::string& home, const std::wstring& exe) noexcept try {
        if (std::exchange(started_, true) || finished_ || failed_ ||
            id::leaf(exe) != L"brt_threaded.exe" || !modules::direct(exe)) return refuse();
        home_ = id::path(home);
        bin_ = exe.substr(0, exe.rfind(L'\\'));
        uint64_t left = id::kTotal;
        if (!executable_.acquire(Role::Exe, exe, left) || executable_.stamp.links != 1 ||
            !id::inventory(home_, bin_, inventory_, false, id::Program::Threaded) ||
            inventory_.size() != 74) return refuse();
        files_.reserve(inventory_.size());
        for (const auto& e : inventory_) {
            auto& f = files_.emplace_back();
            if (!modules::direct(e.name) || !f.acquire(e.role, e.name, left) ||
                f.stamp.links != 1 || f.stamp.same_object(executable_.stamp)) return refuse();
            for (const auto& other : files_)
                if (&other != &f && f.stamp.same_object(other.stamp)) return refuse();
            if (e.role != Role::Hip && e.role != Role::Adjacent) ordered_.push_back(e);
        }
        if (!detail::approved(files_) || ordered_.size() != live_.size()) return refuse();
        for (auto leaf : modules::threaded_adjacent) {
            auto* f = find(bin_ + L"\\" + leaf);
            if (!f) return refuse();
            ordered_.push_back({f->role, f->name});
        }
        ordered_.push_back({Role::Exe, exe});
        held_ = true;
        return stable() || refuse();
    } catch (...) { return refuse(); }

    [[nodiscard]] bool stable() const {
        id::Inventory now;
        if (!held_ || finished_ || failed_ || !executable_.stable() ||
            !id::inventory(home_, bin_, now, false, id::Program::Threaded) || now != inventory_) return false;
        for (const auto& f : files_) if (!f.stable()) return false;
        return true;
    }
    [[nodiscard]] bool initial() noexcept try {
        if (std::exchange(initial_, true) || selected_ || pending_ != live_.size() || !snapshot()) return refuse();
        return true;
    } catch (...) { return refuse(); }
    [[nodiscard]] bool prepared(const std::string& home) const {
        return initial_ && !selected_ && id::path(home) == home_ && pending_ == live_.size() &&
               std::none_of(seen_.begin(),seen_.end(),[](bool seen){return seen;}) && snapshot();
    }
    [[nodiscard]] bool before(const std::string& path) noexcept try {
        if (!initial_ || !held_ || failed_ || finished_ || selected_ || pending_ != live_.size()) return refuse();
        const auto p = id::path(path);
        for (size_t i = 0; i < live_.size(); ++i) {
            if (!id::equal(ordered_[i].name, p)) continue;
            auto* f = find(p);
            if (!f || seen_[i] || !modules::direct(p) || !f->stable()) return refuse();
            pending_ = i;
            return true;
        }
        return refuse();
    } catch (...) { return refuse(); }
    [[nodiscard]] bool opened(void* handle) noexcept try {
        if (!handle || failed_ || pending_ >= live_.size() ||
            std::find(live_.begin(), live_.end(), handle) != live_.end()) return refuse();
        auto* f = find(ordered_[pending_].name);
        if (!f || !f->mapped(static_cast<HMODULE>(handle))) return refuse();
        seen_[pending_] = true;
        live_[pending_] = handle;
        pending_ = live_.size();
        return true;
    } catch (...) { return refuse(); }
    void closed(void* handle, int rc) noexcept {
        auto i = std::find(live_.begin(), live_.end(), handle);
        if (!handle || i == live_.end() || rc) { refuse(); return; }
        *i = nullptr;
    }
    template<class Plugins>
    [[nodiscard]] bool select(const Plugins& plugins, HMODULE arch) noexcept try {
        if (std::exchange(selected_, true) || pending_ != live_.size() ||
            std::find(seen_.begin(),seen_.end(),false) != seen_.end() || !snapshot() ||
            std::count_if(live_.begin(),live_.end(),[](auto p){return p != nullptr;}) != 61 ||
            !id::registration(files_, plugins, arch, [](const auto& f, HMODULE h){return f.mapped(h);}))
            return refuse();
        return true;
    } catch (...) { return refuse(); }
    [[nodiscard]] bool bound() const {
        return selected_ && std::count_if(live_.begin(),live_.end(),[](auto p){return p != nullptr;}) == 61 &&
               snapshot();
    }
    [[nodiscard]] bool finish() noexcept {
        if (finished_) return false;
        bool ok = false;
        try { ok = selected_ && std::all_of(live_.begin(),live_.end(),[](auto p){return !p;}) && snapshot(); }
        catch (...) {}
        return release() && ok;
    }
    // File-only checks have no registration or module lifetime verdict.
    [[nodiscard]] bool release() noexcept {
        if (finished_) return false;
        finished_ = true;
        bool ok = held_ && !failed_;
        for (auto& f : files_) if (f.handle && !CloseHandle(f.handle.release())) ok = false;
        if (executable_.handle && !CloseHandle(executable_.handle.release())) ok = false;
        return ok;
    }
};
inline std::atomic<Owner*> active{};
}  // namespace brl::brt::rank_images
#endif
