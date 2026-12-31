/* W6 file observations, before any plugin loads. One serial owner per process.
 * A matching observation is necessary but cannot authorize a launch. */
#pragma once

#if defined(_WIN32)
#include "brt/ppc_identity_win32.h"
#include "brt/ppc_order_win32.h"
#include <span>

namespace brl::brt::ppc_images {
using ppc_order::Family;
using ppc_order::Digest;
namespace detail {
namespace id = ppc_identity::detail;
using id::Role;
using List = id::Inventory;

// Discovery order, including kernels discarded by the hierarchy filter.
// Adjacent dependencies and the executable are not registration candidates.
inline constexpr const wchar_t* threaded_adjacent[] = {
    L"amd_comgr.dll", L"amdhip64_7.dll", L"avcodec-62.dll", L"avformat-62.dll", L"avutil-60.dll",
    L"libomp.dll", L"rocm_kpack.dll", L"swresample-6.dll", L"swscale-9.dll"
};
inline constexpr auto adjacent = [] {
    std::array<const wchar_t*, std::size(threaded_adjacent) + std::size(id::kRankDlls)> names{};
    auto next = std::copy(std::begin(threaded_adjacent), std::end(threaded_adjacent), names.begin());
    std::copy(std::begin(id::kRankDlls), std::end(id::kRankDlls), next);
    std::sort(names.begin(), names.end(), [](std::wstring_view a, std::wstring_view b) { return a < b; });
    return names;
}();

inline bool expected(Family family, const std::string& root, const std::string& homes,
                     List& out) {
    if (!out.empty() || !ppc_profiles::detail::root(root)) return false;
    const bool overlay = family == Family::Ernie55Iq3rsDspark;
    if (!overlay && family != Family::Glm53FlashMtp) return false;
    const auto stock = root + "\\radiance_home";
    const auto extra = root + "\\radiance_home_ernie55";
    if (homes != (overlay ? extra + ";" + stock : stock)) return false;
    auto add = [&](Role role, const std::string& path) {
        out.push_back({role, id::path(path)});
    };
    const auto& kernels = ppc_order::detail::kernels;
    for (size_t i = overlay ? 0 : 1; i < std::size(kernels); ++i)
        add(Role::Kernel, (i ? stock : extra) + "\\kernels\\" + kernels[i].name + ".dll");
    for (const auto& arch : ppc_order::detail::architectures)
        add(Role::Architecture, stock + "\\architectures\\" + arch.stem + ".dll");
    add(Role::Quantizer, stock + "\\quantizers\\libquant.dll");
    const auto bin = id::path(root + "\\bin");
    for (const auto* leaf : adjacent)
        out.push_back({id::bin_role(leaf), bin + L"\\" + leaf});
    add(Role::Exe, root + "\\bin\\radiance.exe");
    return std::all_of(out.begin(), out.end(), [](const auto& e) { return id::local(e.name); });
}

using id::direct;

inline bool exact(const List& wanted, const std::wstring& root, bool overlay) {
    const auto stock = root + L"\\radiance_home";
    const auto extra = root + L"\\radiance_home_ernie55";
    List now;
    if (overlay) {
        for (auto tail : {L"\\architectures", L"\\quantizers"}) {
            if (GetFileAttributesW((extra + tail).c_str()) != INVALID_FILE_ATTRIBUTES ||
                GetLastError() != ERROR_FILE_NOT_FOUND) return false;
        }
        if (!id::scan(now, Role::Kernel, extra + L"\\kernels")) return false;
    }
    if (!id::scan(now, Role::Kernel, stock + L"\\kernels") ||
        !id::scan(now, Role::Architecture, stock + L"\\architectures") ||
        !id::scan(now, Role::Quantizer, stock + L"\\quantizers") ||
        !id::scan_bin(now, root + L"\\bin", id::Program::Radiance)) return false;
    now.push_back({Role::Exe, root + L"\\bin\\radiance.exe"});
    return now == wanted;
}
}  // namespace detail

struct Observation {
    Digest binding{};
    std::vector<Digest> bytes;
    bool operator==(const Observation&) const = default;
};

namespace detail {
// Only project plugin rows after comparing the whole file set. A match
// cannot establish the origin of either the manifest or the supervisor.
inline bool project(Family family, const std::string& root, const std::string& homes,
                    const Observation& here, const Observation& supervisor,
                    std::span<const Digest> manifest, ppc_order::Inventory& out) {
    out = {};
    List paths;
    if (here.binding == Digest{} || !expected(family, root, homes, paths) ||
        here.bytes.size() != paths.size() || manifest.size() != paths.size() ||
        here != supervisor) return false;
    for (size_t i = 0; i < paths.size(); ++i)
        if (manifest[i] == Digest{} || manifest[i] != here.bytes[i]) return false;

    ppc_order::Inventory result{root, homes, here.binding, {}};
    const auto stock = root + "\\radiance_home";
    const auto overlay = root + "\\radiance_home_ernie55";
    const auto add = [&](const std::string& path, const char* name, std::uint32_t kind) {
        const auto i = result.images.size();
        if (i >= paths.size() || id::path(path) != paths[i].name) return false;
        result.images.push_back({path, name, kind, here.bytes[i]});
        return true;
    };
    const auto& kernels = ppc_order::detail::kernels;
    for (size_t i = family == Family::Ernie55Iq3rsDspark ? 0 : 1; i < std::size(kernels); ++i) {
        const auto* name = kernels[i].name;
        if (!add((i ? stock : overlay) + "/kernels/" + name + ".dll", name, RAD_PLUGIN_KERNEL))
            return false;
    }
    for (const auto& arch : ppc_order::detail::architectures)
        if (!add(stock + "/architectures/" + arch.stem + ".dll", arch.name, RAD_PLUGIN_ARCH))
            return false;
    if (!add(stock + "/quantizers/libquant.dll", "libquant", RAD_PLUGIN_QUANT) ||
        result.images.size() + std::size(adjacent) + 1 != paths.size()) return false;
    out = std::move(result);
    return true;
}

using id::Module;
using id::max_modules;
using id::local_modules;

template<id::Program program = id::Program::Radiance, class Verify>
bool match_modules(const List& list, std::wstring_view root, HMODULE exe,
                   std::span<void* const> live, std::span<const Module> loaded, Verify verify) {
    const auto p = live.size();
    constexpr bool threaded = program == id::Program::Threaded;
    constexpr size_t dependencies = threaded ? std::size(threaded_adjacent) : std::size(adjacent);
    if (!exe || !id::local(root) || loaded.empty() || loaded.size() > max_modules ||
        (p != 65 && p != 66) || list.size() != p + dependencies + 1) return false;
    for (size_t i = 0; i < dependencies; ++i) {
        const auto name = threaded ? threaded_adjacent[i] : adjacent[i];
        const auto& item = list[p + i];
        if (!id::equal(id::leaf(item.name), name) || (!threaded && item.role != id::bin_role(name)))
            return false;
    }
    std::vector<bool> seen(list.size());
    bool omp = false;
    for (size_t i = 0; i < loaded.size(); ++i) {
        const auto& m = loaded[i];
        if (!m.base || !id::local(m.path)) return false;
        for (size_t j = 0; j < i; ++j) if (m.base == loaded[j].base) return false;
        const auto leaf = id::leaf(m.path);
        if (leaf.empty() || id::equal(leaf, L"brilliance_host.dll") ||
            (threaded && id::rank_dll(leaf)) ||
            (id::equal(leaf.substr(0, 8), L"amdhip64") && !id::equal(leaf, adjacent[1]))) return false;
        size_t index = 0;
        while (index < list.size() && !id::equal(leaf, id::leaf(list[index].name))) ++index;
        if (index == list.size()) {
            if (m.base == exe || (m.path.size() > root.size() && m.path[root.size()] == L'\\' &&
                id::equal(std::wstring_view(m.path).substr(0, root.size()), root))) return false;
            continue;
        }
        if (seen[index] || !id::equal(m.path, list[index].name) ||
            (index == list.size()-1) != (m.base == exe) ||
            (index < p && live[index] != m.base) || !verify(index, m.base)) return false;
        seen[index] = true;
        if (index < p && (id::equal(leaf, L"libavx.dll") || id::equal(leaf, L"libref.dll") ||
                          id::equal(leaf, L"libquant.dll"))) omp = true;
    }
    for (size_t i = 0; i < p; ++i) if (seen[i] != (live[i] != nullptr)) return false;
    // COMGR is dynamic. OpenMP can unload between the last filtered
    // importer and libquant. Both must match exactly whenever present.
    for (size_t i = 1; i < dependencies; ++i)
        if (!seen[p+i] && (omp || !id::equal(id::leaf(list[p+i].name), L"libomp.dll"))) return false;
    return seen.back();
}

}  // namespace detail

class Owner final {
    using File = detail::id::File;
    detail::List list_;
    std::vector<File> files_;
    std::wstring root_;
    std::string build_, homes_;
    ppc_order::Inventory inventory_;
    Observation observed_;
    Digest generation_{}, inputs_{};
    bool started_{}, overlay_{}, held_{}, failed_{}, closed_{};
    bool refuse() noexcept { failed_ = true; return false; }
    bool stable() const {
        if (!held_ || failed_ || closed_ || !detail::exact(list_, root_, overlay_)) return false;
        for (const auto& f : files_) if (!detail::direct(f.name) || !f.stable()) return false;
        return true;
    }
public:
    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;

    // The caller must independently establish the launch generation, input
    // identity and trusted build digests. Do not infer them from this output.
    [[nodiscard]] bool open(Family family, const std::string& root, const std::string& homes,
                            const Digest& generation, const Digest& inputs) noexcept try {
        if (started_ || failed_ || closed_) return refuse();
        started_ = true;
        if (generation == Digest{} || inputs == Digest{} ||
            !detail::expected(family, root, homes, list_)) return refuse();
        root_ = detail::id::path(root);
        build_ = root;
        homes_ = homes;
        overlay_ = family == Family::Ernie55Iq3rsDspark;
        if (!detail::exact(list_, root_, overlay_)) return refuse();
        detail::id::Sha hash;
        hash.text("brt/w6/ppc-images/1");
        hash.number(RAD_ABI_VERSION);
        hash.number(BRL_PLUGIN_ABI_VERSION);
        hash.number(overlay_ ? 1 : 2);
        hash.text(root);
        hash.text(homes);
        hash.digest(generation);
        hash.digest(inputs);
        generation_ = generation;
        inputs_ = inputs;
        hash.number(list_.size());
        std::uint64_t left = detail::id::kTotal;
        files_.reserve(list_.size());
        for (const auto& e : list_) {
            auto& f = files_.emplace_back();
            if (!detail::direct(e.name) || !f.acquire(e.role, e.name, left) ||
                f.stamp.links != 1 || f.sha == Digest{}) return refuse();
            for (const auto& other : files_)
                if (&other != &f && f.stamp.same_object(other.stamp)) return refuse();
            f.write(hash);
            observed_.bytes.push_back(f.sha);
        }
        if (!hash.finish(observed_.binding)) return refuse();
        held_ = true;
        return stable() || refuse();
    } catch (...) { return refuse(); }

    [[nodiscard]] bool evidence(Observation& out) noexcept try {
        out = {};
        if (!stable()) return refuse();
        out = observed_;
        return true;
    } catch (...) { out = {}; return refuse(); }

    // Remains valid only during this owner's lifetime, before finish().
    // A caller must separately verify the live job, inputs and selection.
    [[nodiscard]] const ppc_order::Inventory* compare(
            const Observation& supervisor, std::span<const Digest> manifest) noexcept try {
        const auto family = overlay_ ? Family::Ernie55Iq3rsDspark : Family::Glm53FlashMtp;
        if (inventory_.binding != Digest{} || !stable() ||
            !detail::project(family, build_, homes_, observed_, supervisor, manifest, inventory_)) {
            refuse();
            return nullptr;
        }
        return &inventory_;
    } catch (...) { refuse(); return nullptr; }

    [[nodiscard]] bool bound(Family family, const Digest& generation, const Digest& inputs,
                             const ppc_order::Inventory& projection) noexcept try {
        const auto expected = overlay_ ? Family::Ernie55Iq3rsDspark : Family::Glm53FlashMtp;
        return (family == expected && generation_ == generation && inputs_ == inputs &&
                inventory_.binding != Digest{} && projection.binding == observed_.binding &&
                projection.build_root == build_ && projection.homes == homes_ &&
                projection.images == inventory_.images && stable()) || refuse();
    } catch (...) { return refuse(); }

    // Rebuild the projection independently without repeating the one-shot
    // compare or mutating the inventory borrowed by the loader.
    [[nodiscard]] bool recheck(Family family, const Digest& generation, const Digest& inputs,
                               const Observation& supervisor, std::span<const Digest> manifest) noexcept try {
        ppc_order::Inventory projected;
        return (inventory_.binding != Digest{} && stable() &&
                detail::project(family, build_, homes_, observed_, supervisor, manifest, projected) &&
                bound(family, generation, inputs, projected)) || refuse();
    } catch (...) { return refuse(); }

    [[nodiscard]] bool guarded(const ppc_order::Image& image) noexcept try {
        if (!held_ || closed_ || failed_) return refuse();
        for (size_t i = 0; i < inventory_.images.size(); ++i) {
            if (inventory_.images[i] != image) continue;
            const auto& f = files_[i];
            return (f.sha == image.sha && detail::direct(f.name) && f.stable()) || refuse();
        }
        return refuse();
    } catch (...) { return refuse(); }

    [[nodiscard]] bool mapped(const ppc_order::Image& image, void* handle) noexcept {
        for (size_t i = 0; i < inventory_.images.size(); ++i) {
            if (inventory_.images[i] == image)
                return mapped(i, static_cast<HMODULE>(handle), image.sha);
        }
        return refuse();
    }

    [[nodiscard]] bool mapped(size_t index, HMODULE module, const Digest& sha) noexcept try {
        if (!held_ || closed_ || failed_ || index >= files_.size()) return refuse();
        const auto& f = files_[index];
        return (sha == f.sha && detail::direct(f.name) && f.stable() && f.mapped(module)) || refuse();
    } catch (...) { return refuse(); }

    // Before staging there is no plugin census. Check the launcher, rank
    // DLLs and runtime in the same snapshot.
    [[nodiscard]] HMODULE runtime(const Observation& here) noexcept try {
        std::vector<detail::Module> rows;
        if (!held_ || failed_ || closed_ || here != observed_ ||
            here.bytes.size() <= std::size(detail::adjacent) || !detail::local_modules(rows))
            return nullptr;
        if (!detail::id::rank_modules(list_, rows, [&](size_t i, HMODULE base) {
                return mapped(i, base, here.bytes[i]);
            })) return nullptr;
        HMODULE hip{};
        for (const auto& row : rows) {
            const auto leaf = detail::id::leaf(row.path);
            if (detail::id::equal(leaf.substr(0, 8), L"amdhip64")) {
                if (hip || !detail::id::equal(leaf, detail::adjacent[1])) return nullptr;
                hip = row.base;
            }
        }
        const auto exe = here.bytes.size() - 1;
        const auto first = exe - std::size(detail::adjacent);
        return hip && mapped(exe, GetModuleHandleW(nullptr), here.bytes[exe]) &&
               mapped(first + 1, hip, here.bytes[first + 1])
               ? hip : nullptr;
    } catch (...) { return nullptr; }

    // Only use a complete, acquisition-ordered list from the private loader.
    // Never infer a live reference from a base retained in an old receipt.
    [[nodiscard]] bool modules(std::span<void* const> live) noexcept try {
        if (!held_ || failed_ || closed_ || inventory_.binding == Digest{} ||
            inventory_.images.size() != live.size() || observed_.bytes.size() != files_.size())
            return refuse();
        std::vector<detail::Module> rows;
        return (detail::local_modules(rows) &&
                detail::match_modules(list_, root_, GetModuleHandleW(nullptr), live, rows,
                    [&](size_t i, HMODULE h) { return mapped(i, h, observed_.bytes[i]); })) || refuse();
    } catch (...) { return refuse(); }

    [[nodiscard]] card_file::Finish finish() noexcept {
        if (closed_) return {};
        bool intact = false;
        try { intact = stable(); } catch (...) {}
        closed_ = true;
        bool released = true;
        for (auto& f : files_) {
            if (f.handle && !CloseHandle(f.handle.release())) released = false;
        }
        return {intact && released, released};
    }
};
}  // namespace brl::brt::ppc_images
#endif
