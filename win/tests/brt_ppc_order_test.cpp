/* Synthetic rank observations only. No plugin, filesystem or device calls. */
#include "rad_test.h"
#include "brt/ppc_order_win32.h"
#include "brt/ppc_trace_win32.h"
#include "brt/ppc_images_win32.h"

#include <array>
#include <utility>

namespace {
namespace order = brl::brt::ppc_order;
using order::Family;
using order::Flags;
using order::Outcome;

struct Fixture {
    Family family;
    order::Inventory inventory;
    order::Trace trace;
    std::vector<rad::Plugin> plugins;
    std::array<unsigned char, 66> tokens{};
    std::size_t first_arch{}, selected{}, discarded{};
    bool trusted = true, receipts = true, live = true, picked = true, throws = false;

    // The test verifier supplies opaque local addresses and a synthetic seal.
    // Production must authenticate the entire inventory and stage history.
    bool authenticate(Family f, const order::Inventory& inv) const {
        if (throws) throw 1;
        return trusted && f == family && inv.binding[0] == 99;
    }
    bool observed(std::size_t i, const order::Stage& s) const {
        return receipts && i < tokens.size() && s.handle == &tokens[i];
    }
    bool mapped(const order::Image& image, void* handle) const {
        const auto id = image.sha[0];
        return live && id && id <= tokens.size() && handle == &tokens[id - 1];
    }
    bool selection(const order::Trace& t) const {
        return picked && selected < plugins.size() && t.selected == plugins[selected].handle;
    }
    bool matches() const {
        return order::matches(family, inventory, trace, plugins, *this);
    }

    explicit Fixture(bool ernie) {
        family = ernie ? Family::Ernie55Iq3rsDspark : Family::Glm53FlashMtp;
        inventory.build_root = "C:\\fixture";
        const std::string stock = "C:\\fixture\\radiance_home";
        const std::string overlay = "C:\\fixture\\radiance_home_ernie55";
        inventory.homes = ernie ? overlay + ";" + stock : stock;
        inventory.binding[0] = trace.binding[0] = 99;
        auto stage = [&](std::string path, std::string name, std::uint32_t kind, Flags flags) {
            const auto i = inventory.images.size();
            order::Image image{std::move(path), std::move(name), kind, {}};
            image.sha[0] = static_cast<std::uint8_t>(i + 1);
            inventory.images.push_back(image);
            trace.stages.push_back({image, &tokens[i], flags, Outcome::FilteredAndClosed});
        };
        auto commit = [&](std::size_t i) {
            auto& s = trace.stages[i];
            s.outcome = Outcome::Registered;
            rad::Plugin p;
            p.handle = s.handle;
            p.name = s.image.name;
            p.kind = s.image.kind;
            p.path = s.image.path;
            p.order = static_cast<int>(plugins.size());
            p.reference = s.flags == Flags::Reference;
            plugins.push_back(std::move(p));
        };

        if (ernie)
            stage(overlay + "/kernels/libr4d_ernie55.dll", "libr4d_ernie55",
                  RAD_PLUGIN_KERNEL, Flags::Importer);
        const auto base = trace.stages.size();
        auto kernel = [&](const std::string& name, Flags flags) {
            stage(stock + "/kernels/" + name + ".dll", name, RAD_PLUGIN_KERNEL, flags);
        };
        kernel("glm", Flags::Plain);
        kernel("ktqi", Flags::Plain);
        kernel("libavx", Flags::Plain);
        kernel("libgeneric", Flags::Generic);
        kernel("libr4d", Flags::Importer);
        kernel("libref", Flags::Reference);
        kernel("spechub", Flags::Plain);
        discarded = base + 1;  // ktqi, staged in both cases
        commit(0);
        commit(base + 4);
        commit(base + 3);
        if (!ernie) {
            commit(base + 2);
            commit(base + 5);
        }
        first_arch = plugins.size();
        const std::string target = ernie ? "ernie55" : "glm5next";
        for (const auto& arch : order::detail::architectures) {
            stage(stock + "/architectures/" + arch.stem + ".dll", arch.name, RAD_PLUGIN_ARCH, Flags::Plain);
            if (arch.stem == target) {
                selected = plugins.size();
                trace.selected = trace.stages.back().handle;
            }
            commit(trace.stages.size() - 1);
            for (const auto& c : arch.claims) {
                if (!c.id) break;
                plugins.back().arch_claims.push_back({c.id, c.quant, c.imports});
            }
        }
        stage(stock + "/quantizers/libquant.dll", "libquant", RAD_PLUGIN_QUANT, Flags::Plain);
        commit(trace.stages.size() - 1);
        trace.container_id = trace.selected_name = trace.selected_id = target;
        trace.container_quant = trace.selected_quant = "";
    }
};

TEST(ppc_images_requires_startup_and_live_importers) {
    namespace images = brl::brt::ppc_images::detail;
    for (bool ernie : {true, false}) {
        Fixture x(ernie);
        const auto& inv = x.inventory;
        images::List files;
        REQUIRE(images::expected(x.family, inv.build_root, inv.homes, files));
        const auto n = inv.images.size();
        const auto root = images::id::path(inv.build_root);
        const auto exe = files.size() - 1;
        const auto other = files.size();
        std::vector<unsigned char> bases(other + 1);
        auto base = [&](size_t i) { return reinterpret_cast<HMODULE>(&bases[i]); };
        std::vector<void*> live(n);
        std::vector<images::Module> mods;
        auto add = [&](size_t i) { mods.push_back({base(i), files.at(i).name}); };
        auto match = [&](bool trusted = true) {
            return images::match_modules(files, root, base(exe), live, mods,
              [&](size_t i, HMODULE h) { return trusted && base(i) == h; });
        };
        size_t omp = 0;
        for (size_t i = n+1; i <= exe; ++i) {
            if (images::id::leaf(files[i].name) == L"libomp.dll") omp = i;
            else add(i);
        }
        REQUIRE(omp);
        auto startup = [&](bool trusted = true) {
            return images::id::rank_modules(files, mods,
                [&](size_t i, HMODULE h) { return trusted && base(i) == h; });
        };
        REQUIRE(match());
        REQUIRE(startup());
        CHECK(!startup(false));
        for (size_t i = 0; i < mods.size(); ++i) {
            const auto saved = mods[i];
            const auto leaf = images::id::leaf(saved.path);
            if (!images::id::rank_dll(leaf)) continue;
            mods[i].path = L"C:\\other\\" + std::wstring(leaf);
            CHECK(!match() && !startup());
            mods[i] = {base(other), L"C:\\Windows\\normal.dll"};
            CHECK(!match() && !startup());
            mods[i] = saved;
            mods.push_back({base(other), saved.path});
            CHECK(!match() && !startup());
            mods.pop_back();
        }
        CHECK(!match(false));
        for (auto& m : mods) {
            const auto saved = m;
            m = {base(other), L"C:\\Windows\\normal.dll"};
            CHECK(!match());
            m = saved;
        }
        add(n); // optional COMGR still needs its own identity
        CHECK(match());
        mods.back().path = L"C:\\other\\AMD_COMGR.DLL";
        CHECK(!match());
        mods.pop_back();
        for (auto name : {L"C:\\else\\amdhip64_8.dll", L"C:\\else\\brilliance_host.dll",
                          L"C:\\fixture\\bin\\extra.dll", L"C:\\else\\avutil-60.dll",
                          L"C:\\else\\LIBOMP.DLL", L"C:\\else\\glm.dll", L""}) {
            mods.push_back({base(other), name});
            CHECK(!match());
            mods.pop_back();
        }
        mods.push_back(mods.front());
        CHECK(!match());
        mods.pop_back();
        for (const auto i : {size_t(ernie ? 3 : 2), size_t(ernie ? 6 : 5), n-1}) {
            add(i);
            CHECK(!match()); // preloaded candidate
            live[i] = base(i);
            CHECK(!match()); // importer without OpenMP
            add(omp);
            CHECK(match());
            live[i] = base(other);
            CHECK(!match());
            mods.pop_back();
            mods.pop_back();
            live[i] = nullptr;
            CHECK(match());
        }
        for (size_t i = 0; i < n; ++i) {
            if (x.trace.stages[i].outcome != Outcome::Registered) continue;
            add(i);
            live[i] = base(i);
        }
        CHECK(!match());
        add(omp);
        REQUIRE(match());
        std::swap(mods.front(), mods.back());
        CHECK(match());
        mods.pop_back();
        CHECK(!match());
    }
}

TEST(ppc_threaded_images_exclude_rank_dlls) {
    namespace images = brl::brt::ppc_images::detail;
    namespace id = images::id;
    Fixture x(false);
    const auto& inv = x.inventory;
    images::List files;
    REQUIRE(images::expected(x.family, inv.build_root, inv.homes, files));
    std::erase_if(files, [](const auto& f) { return id::rank_dll(f.role); });
    const auto root = id::path(inv.build_root);
    files.back().name = root + L"\\bin\\brt_threaded.exe";
    REQUIRE(files.size() == 75);
    std::vector<void*> live(inv.images.size());
    std::vector<unsigned char> bases(files.size()+1);
    auto base = [&](size_t i) { return reinterpret_cast<HMODULE>(&bases[i]); };
    std::vector<images::Module> mods;
    for (size_t i = live.size(); i < files.size(); ++i) mods.push_back({base(i), files[i].name});
    auto match = [&] {
        return images::match_modules<id::Program::Threaded>(files, root, base(files.size()-1), live, mods,
            [&](size_t i, HMODULE h) { return h == base(i); });
    };
    REQUIRE(match());
    for (auto name : id::kRankDlls) {
        mods.push_back({base(files.size()), std::wstring(L"C:\\else\\") + name});
        CHECK(!match());
        mods.pop_back();
    }
}

TEST(ppc_images_exact_discovery_and_dependency_order) {
    namespace images = brl::brt::ppc_images::detail;
    for (bool ernie : {true, false}) {
        Fixture x(ernie);
        const auto& inv = x.inventory;
        images::List files;
        REQUIRE(images::expected(x.family, inv.build_root, inv.homes, files));
        REQUIRE(std::size(images::id::kRankDlls) == 3);
        REQUIRE(files.size() == inv.images.size() + std::size(images::adjacent) + 1);
        for (size_t i = 0; i < inv.images.size(); ++i) {
            const auto& image = inv.images[i];
            CHECK(files[i].name == images::id::path(image.path));
            CHECK(files[i].role == (image.kind == RAD_PLUGIN_KERNEL ? images::Role::Kernel :
                                    image.kind == RAD_PLUGIN_ARCH ? images::Role::Architecture :
                                    images::Role::Quantizer));
        }
        for (size_t i = inv.images.size(); i + 1 < files.size(); ++i) {
            const auto name = images::id::leaf(files[i].name);
            CHECK(files[i].role == (name == L"brl_engine.dll" ? images::Role::Engine :
                  name.starts_with(L"brl_") ? images::Role::Private : images::Role::Adjacent));
            if (i > inv.images.size()) CHECK(files[i-1].name < files[i].name);
        }
        CHECK(files.back().role == images::Role::Exe);
        CHECK(files.back().name == L"C:\\fixture\\bin\\radiance.exe");
        CHECK(!images::expected(x.family, inv.build_root, inv.homes, files));
    }
}

TEST(ppc_images_compare_all_files_before_projecting_plugins) {
    namespace images = brl::brt::ppc_images;
    for (bool ernie : {true, false}) {
        Fixture x(ernie);
        const auto& inv = x.inventory;
        images::Observation local{inv.binding, {}};
        for (const auto& image : inv.images) local.bytes.push_back(image.sha);
        for (size_t i = 0; i <= std::size(images::detail::adjacent); ++i)
            local.bytes.push_back({static_cast<std::uint8_t>(100+i)});
        auto peer = local;
        auto manifest = local.bytes;
        order::Inventory out;
        auto project = [&] {
            return images::detail::project(x.family, inv.build_root, inv.homes,
                                           local, peer, manifest, out);
        };
        REQUIRE(project());
        CHECK(out.images == inv.images && out.homes == inv.homes && out.binding == inv.binding);
        ++peer.binding[2];
        CHECK(!project() && out.images.empty() && out.binding == order::Digest{});
        peer = local;
        for (auto& sha : manifest) {
            ++sha[1];
            CHECK(!project() && out.images.empty());
            --sha[1];
        }
        std::swap(peer.bytes[1], peer.bytes[2]);
        CHECK(!project());
        peer = local;
        peer.bytes.pop_back();
        CHECK(!project());
        peer = local;
        manifest.back() = local.bytes.back() = peer.bytes.back() = {};
        CHECK(!project());
        manifest.pop_back();
        CHECK(!project());
    }
}

TEST(ppc_images_requires_fresh_binding_and_exact_home) {
    namespace images = brl::brt::ppc_images;
    Fixture x(true), y(false);
    images::detail::List list;
    const auto& inv = x.inventory;
    CHECK(!images::detail::expected(x.family, inv.build_root, y.inventory.homes, list));
    CHECK(!images::detail::expected(y.family, inv.build_root, inv.homes, list));
    CHECK(!images::detail::expected(Family::Unsupported, inv.build_root, inv.homes, list));
    CHECK(!images::detail::expected(x.family, inv.build_root, inv.homes + ";other", list));
    CHECK(!images::detail::expected(x.family, "C:\\..\\fixture", inv.homes, list));
    CHECK(list.empty());
    for (bool missing_generation : {false, true}) {
        images::Owner files;
        order::Digest zero{};
        CHECK(!files.open(x.family, inv.build_root, inv.homes,
                          missing_generation ? zero : inv.binding, missing_generation ? inv.binding : zero));
        CHECK(!files.open(x.family, inv.build_root, inv.homes, inv.binding, inv.binding));
        images::Observation obs{inv.binding, {inv.binding}};
        CHECK(!files.evidence(obs));
        CHECK(obs.bytes.empty() && obs.binding == zero);
        const auto end = files.finish();
        CHECK(!end.intact && end.released);
        CHECK(!files.finish().released);
    }
}

TEST(ppc_order_declared_names_and_all_claims) {
    for (bool ernie : {true, false}) {
        Fixture x(ernie);
        REQUIRE(x.matches());
        size_t claims = 0;
        for (const auto& p : x.plugins) claims += p.arch_claims.size();
        CHECK(claims == 83);
        auto& kisr = x.plugins[x.first_arch + 23];
        REQUIRE(kisr.name == "kisr" && kisr.arch_claims.size() == 1);
        CHECK(kisr.arch_claims.front().arch_id == "kandinskyimagesr");
        const auto i = x.inventory.images.size() - 58 + 23;
        kisr.name = x.inventory.images[i].name = x.trace.stages[i].image.name = "kandinskyimagesr";
        CHECK(!x.matches());
        kisr.name = x.inventory.images[i].name = x.trace.stages[i].image.name = "kisr";
        REQUIRE(x.matches());
        auto& hybrid = x.plugins[x.first_arch + 1].arch_claims;
        REQUIRE(hybrid.size() == 6 && !hybrid[1].serves_imports);
        hybrid[1].serves_imports = true;
        CHECK(!x.matches());
        hybrid[1].serves_imports = false;
        std::swap(hybrid[0], hybrid[1]);
        CHECK(!x.matches());
        std::swap(hybrid[0], hybrid[1]);
        hybrid.pop_back();
        CHECK(!x.matches());
    }
}

TEST(ppc_order_two_exact_layouts) {
    for (bool ernie : {true, false}) {
        Fixture x(ernie);
        REQUIRE(x.matches());
        CHECK(x.inventory.images.size() == (ernie ? 66u : 65u));
        CHECK(x.plugins.size() == (ernie ? 61u : 63u));
        CHECK(x.selected == (ernie ? 11u : 21u));
        CHECK(x.plugins[2].name == "libgeneric");
        CHECK(!order::matches(Family::Unsupported, x.inventory, x.trace, x.plugins, x));
        const auto other = ernie ? Family::Glm53FlashMtp : Family::Ernie55Iq3rsDspark;
        CHECK(!order::matches(other, x.inventory, x.trace, x.plugins, x));
    }
}

TEST(ppc_order_requires_independent_stage_and_inventory_evidence) {
    for (bool ernie : {true, false}) {
        auto reject = [&](auto change) {
            Fixture x(ernie);
            change(x);
            CHECK(!x.matches());
        };
        reject([](auto& x) { x.trusted = false; });
        reject([](auto& x) { x.receipts = false; });
        reject([](auto& x) { x.live = false; });
        reject([](auto& x) { x.picked = false; });
        reject([](auto& x) { x.throws = true; });
        reject([](auto& x) { x.inventory.binding = x.trace.binding = {}; });
        reject([](auto& x) { ++x.trace.binding[1]; });
        reject([](auto& x) {
            x.inventory.homes = "C:\\fixture\\radiance_home;C:\\fixture\\radiance_home_ernie55";
        });
        reject([](auto& x) {
            auto& s = x.trace.stages.front();
            s.image.path = x.inventory.images.front().path = x.plugins.front().path =
                "C:\\wrong/kernels/" + s.image.name + ".dll";
        });
        reject([](auto& x) { x.inventory.images.pop_back(); });
        reject([](auto& x) { x.trace.stages.pop_back(); });
        reject([](auto& x) { x.trace.stages.push_back(x.trace.stages.back()); });
        reject([](auto& x) { std::swap(x.trace.stages[0], x.trace.stages[1]); });
        reject([](auto& x) { ++x.trace.stages[x.discarded].image.sha[1]; });
        reject([](auto& x) {
            x.inventory.images[x.discarded].sha = x.trace.stages[x.discarded].image.sha = {};
        });
        reject([](auto& x) { x.trace.stages[x.discarded].outcome = Outcome::Unknown; });
        reject([](auto& x) { x.trace.stages[x.discarded].outcome = Outcome::Registered; });
        reject([](auto& x) { x.trace.stages[x.discarded].handle = nullptr; });
        reject([](auto& x) { x.trace.stages.front().flags = Flags::Unknown; });
        reject([](auto& x) {
            for (auto& s : x.trace.stages)
                if (s.image.name == "libgeneric" || s.image.name == "libr4d") s.flags = Flags::Plain;
        });
    }
}

TEST(ppc_order_registry_and_selection) {
    for (bool ernie : {true, false}) {
        auto reject = [&](auto change) {
            Fixture x(ernie);
            change(x);
            CHECK(!x.matches());
        };
        reject([](auto& x) { x.plugins.erase(x.plugins.begin() + 2); });
        reject([](auto& x) { x.plugins.pop_back(); });
        reject([](auto& x) { x.plugins.push_back(x.plugins[0]); });
        reject([](auto& x) { ++x.plugins[0].order; });
        reject([](auto& x) { x.plugins[0].name = "libref"; });
        reject([](auto& x) { x.plugins[0].handle = x.plugins[1].handle; });
        reject([](auto& x) { x.plugins[0].reference = true; });
        reject([](auto& x) { x.plugins.back().kind = RAD_PLUGIN_ARCH; });
        reject([](auto& x) {
            std::swap(x.plugins[1], x.plugins[2]);
            std::swap(x.plugins[1].order, x.plugins[2].order);
        });
        reject([](auto& x) {
            auto& a = x.plugins[x.first_arch];
            auto& b = x.plugins[x.first_arch + 1];
            std::swap(a, b);
            std::swap(a.order, b.order);
        });
        reject([](auto& x) { x.trace.selected = nullptr; });
        reject([](auto& x) { x.trace.selected = x.plugins[x.first_arch].handle; });
        reject([](auto& x) { x.trace.container_id.clear(); });
        reject([](auto& x) { x.trace.selected_name.clear(); });
        reject([](auto& x) { x.trace.selected_id.clear(); });
        reject([](auto& x) { x.trace.container_quant.reset(); });
        reject([](auto& x) { x.trace.selected_quant.reset(); });
        reject([](auto& x) { x.trace.container_quant = "fp8_e4m3"; });
        reject([](auto& x) { x.trace.selected_quant = "other"; });
        reject([](auto& x) { x.plugins[x.selected].arch_claims.clear(); });
        reject([](auto& x) { x.plugins[x.selected].arch_claims.front().quant = "other"; });
        reject([](auto& x) {
            x.plugins[x.first_arch].arch_claims = x.plugins[x.selected].arch_claims;
        });
    }
}

namespace journal = brl::brt::ppc_trace::detail;

TEST(ppc_trace_observes_only_open_references_through_release) {
    journal::Plugins owner;
    int a{}, b{};
    struct Watch {
        std::array<void*, 3> wanted{};
        int fail{};
        bool modules(std::span<void* const> live) const {
            if (fail == 2) throw 1;
            return !fail && live.size() == wanted.size() &&
                   std::equal(wanted.begin(), wanted.end(), live.begin());
        }
    } watch;
    for (int failure : {0, 1, 2}) {
        journal::References refs(owner);
        refs.bind(watch, 3);
        watch = {};
        REQUIRE(refs.observe());
        REQUIRE(refs.acquire(&a));
        watch.wanted[0] = &a;
        REQUIRE(refs.observe());
        REQUIRE(refs.acquire(&b));
        watch.wanted[1] = &b;
        REQUIRE(refs.observe());
        int closed = 0;
        auto drop = [&](void*) { ++closed; return 0; };
        watch.wanted[0] = nullptr;
        REQUIRE(refs.release(&a, journal::Phase::Filter, drop) == 0);
        REQUIRE(!refs.result.mapping_failed && refs.result.observations == 4);
        REQUIRE(refs.acquire(&a));
        watch.wanted[2] = &a;
        REQUIRE(refs.observe());
        refs.transfer(&b);
        watch.wanted[2] = nullptr;
        watch.fail = failure;
        refs.unwind(drop);
        watch.fail = 0;
        watch.wanted[1] = nullptr;
        REQUIRE(refs.release(&b, journal::Phase::Registered, drop) == 0);
        refs.result.finished = true;
        CHECK(refs.result.clean() && closed == 3);
        CHECK(refs.result.mapping_failed == (failure != 0));
        CHECK(refs.result.observations == (failure ? 6u : 7u));
    }
}

TEST(ppc_trace_owns_every_open_across_interrupted_registration) {
    using journal::Phase;
    journal::Plugins owner;
    for (int fail = 0; fail < 5; ++fail) {
        journal::References refs(owner);
        int handles[4]{}, calls[4]{};
        // A reused base represents two independent successful opens.
        auto drop = [&](void* h) { ++calls[static_cast<int*>(h) - handles]; return 0; };
        try {
            REQUIRE(refs.acquire(handles));
            if (fail == 0) throw 1; // after open
            REQUIRE(refs.acquire(handles + 1));
            if (fail == 1) throw 1; // while staging
            REQUIRE(refs.acquire(handles + 2));
            REQUIRE(refs.release(handles, Phase::Filter, drop) == 0);
            if (fail == 2) throw 1; // while collecting kept rows
            REQUIRE(refs.acquire(handles)); // newly loaded base formerly filtered
            refs.prepared(handles + 1, +[] {});
            if (fail == 3) throw 1; // plugin open but no registry entry
            refs.transfer(handles + 1);
            throw 1; // after insertion, before indexing
        } catch (int) {}
        refs.unwind(drop);
        if (fail == 4) REQUIRE(refs.release(handles + 1, Phase::Registered, drop) == 0);
        CHECK(!refs.result.clean());
        refs.result.finished = true;
        CHECK(refs.result.clean());
        CHECK(calls[0] == (fail >= 3 ? 2 : 1));
        CHECK(calls[1] == (fail >= 1) && calls[2] == (fail >= 2) && calls[3] == 0);
        CHECK(refs.release(handles, Phase::Rejected, drop) < 0);
        CHECK(!refs.result.clean() && calls[0] == (fail >= 3 ? 2 : 1));
    }
}

TEST(ppc_trace_close_failure_keeps_draining_without_retry) {
    using journal::Phase;
    journal::Plugins owner;
    for (const auto phase : {Phase::Filter, Phase::Rejected, Phase::Unwind, Phase::Registered}) {
        journal::References refs(owner);
        int a{}, b{};
        REQUIRE(refs.acquire(&a));
        REQUIRE(refs.acquire(&b));
        auto drop = [&](void* h) { ++*static_cast<int*>(h); return h == &a ? -7 : 0; };
        if (phase == Phase::Registered) refs.transfer(&a);
        if (phase != Phase::Unwind) CHECK(refs.release(&a, phase, drop) == -7);
        refs.unwind(drop);
        refs.unwind(drop);
        refs.result.finished = true;
        CHECK(!refs.result.clean() && refs.result.failed && a == 1 && b == 1);
        CHECK(refs.result.rows[0].phase == phase && refs.result.rows[0].status == -7);
        CHECK(refs.result.rows[1].phase == Phase::Unwind && refs.result.rows[1].status == 0);
    }
}

TEST(ppc_trace_pending_plugin_close_and_drop_exceptions_are_terminal) {
    journal::Plugins owner;
    journal::References refs(owner);
    int a{}, b{};
    REQUIRE(refs.acquire(&a));
    REQUIRE(refs.acquire(&b));
    refs.prepared(&a, +[] { throw 1; });
    refs.unwind([&](void* h) {
        ++*static_cast<int*>(h);
        if (h == &b) throw 2;
        return 0;
    });
    refs.result.finished = true;
    CHECK(!refs.result.clean() && a == 1 && b == 1);
    CHECK(refs.result.rows[0].status == 0 && refs.result.rows[1].status == -1);
}

enum class Gap {
    ExtraFirst, ExtraLast, MissingFile, SwapFiles, StaleFile, ReentrantCheck,
    NoRequest, WrongHome, WrongHierarchy, Imported, Tuned, Busy, MissingPick, WrongPick, Twice,
    None, NoEvents, Scan, WrongOwner, OpenMissing, StaleAtStage, StaleAtClose, StaleAtCommit,
    StaleAtMatch, MapThrows, LoadThrows, Nested, MissingStage, WrongFlags, CombinedFlags,
    MissingSelection, StaleBinding, MissingAuth,
    WrongStage, DuplicateLive, ReusedBase, EarlyClose, ReversedClose, MissingClose,
    FailedClose, WrongClose, DoubleClose, Declined, WrongOrder, MissingCommit, SwapCommit,
    MissingPass, FailedPass, ExtraPass, LoadError, ForgedStages, StaleRegistry
};

// Exercise the observer with borrowed tokens only. No registry construction,
// loader entry, Win32 calls, DLLs or device. Ignore intermediate refusals in
// the replay to check that even an apparently successful load cannot erase one.
struct Replay : Fixture {
    Gap gap;
    mutable std::vector<rad::Plugin> live_plugins;
    size_t opens{};
    mutable std::array<unsigned, journal::capacity> checks{};
    std::array<bool, journal::capacity> released{};
    mutable bool looked_up_closed{};

    Replay(bool ernie, Gap g) : Fixture(ernie), gap(g) {
        if (gap == Gap::ReusedBase) {
            const auto arch = inventory.images.size() - journal::arch_count - 1;
            trace.stages[arch].handle = plugins[first_arch].handle = trace.stages[discarded].handle;
        }
    }

    bool guarded(const order::Image&) const { return gap != Gap::StaleFile; }
    bool mapped(const order::Image& image, void* h) const {
        if (!image.sha[0] || image.sha[0] > trace.stages.size()) return false;
        const auto i = static_cast<std::size_t>(image.sha[0] - 1);
        if (released[i]) { looked_up_closed = true; return false; }
        const auto n = ++checks[i];
        if (gap == Gap::ReentrantCheck && i == 0 && n == 5) {
            journal::active->reject();
            live_plugins.clear();
            return true;
        }
        if (gap == Gap::MapThrows) throw 1;
        if ((gap == Gap::StaleAtStage && i == discarded && n == 2) ||
            (gap == Gap::StaleAtClose && i == discarded && n == 3) ||
            (gap == Gap::StaleAtCommit && i == 0 && n == 4) ||
            (gap == Gap::StaleAtMatch && i == 0 && n == 5)) return false;
        return image == inventory.images[i] && h == trace.stages[i].handle;
    }

    int replay(order::Trace& pick) {
        auto* events = journal::current(gap == Gap::WrongOwner ? plugins : live_plugins);
        if (!events) return RAD_E_STATE;
        auto& e = *events;
        const auto& rule = family == Family::Ernie55Iq3rsDspark ?
            brl::brt::ppc_profiles::detail::ernie : brl::brt::ppc_profiles::detail::glm;
        auto hierarchy = rad::rad_split_kernel_list(rule.kernels);
        if (gap == Gap::WrongHierarchy) std::reverse(hierarchy.begin(), hierarchy.end());
        if (gap != Gap::NoRequest)
            (void)e.request(live_plugins, gap == Gap::WrongHome ? "" : inventory.homes,
                            hierarchy, trace.container_id, "", gap == Gap::Imported,
                            gap == Gap::Tuned, gap == Gap::Busy);
        pick = trace;
        pick.binding = {};
        if (gap == Gap::MissingSelection) pick.selected_quant.reset();
        if (gap == Gap::StaleBinding) ++inventory.binding[1];
        if (gap != Gap::ForgedStages) pick.stages.clear();
        if (gap == Gap::NoEvents) { live_plugins = plugins; return RAD_OK; }
        if (gap == Gap::LoadThrows) throw 2;
        if (gap == Gap::Nested)
            (void)journal::collect(live_plugins, family, inventory, *this,
                                   [](order::Trace&) -> int { return RAD_OK; });
        std::size_t start = 0;
        const auto kernel_count = inventory.images.size() - journal::arch_count - 1;
        for (const auto limit : {kernel_count, inventory.images.size() - 1, inventory.images.size()}) {
            if (gap == Gap::MissingPass && start != 0) break;
            e.begin(live_plugins, gap == Gap::Scan);
            std::vector<std::string> files;
            for (auto i = start; i < limit; ++i) files.push_back(trace.stages[i].image.path);
            if (gap == Gap::ExtraFirst) files.insert(files.begin(), "unexpected.dll");
            if (gap == Gap::ExtraLast) files.push_back("unexpected.dll");
            if (gap == Gap::MissingFile) files.pop_back();
            if (gap == Gap::SwapFiles && files.size() > 1) std::swap(files[0], files[1]);
            if (!e.discovered(files)) return RAD_E_STATE;
            std::vector<std::size_t> filtered;
            for (auto i = start; i < limit; ++i) {
                const auto& s = trace.stages[i];
                const auto& image = s.image;
                if (!e.before_open(image.path)) return RAD_E_STATE;
                ++opens;
                auto* h = gap == Gap::DuplicateLive && i == discarded ? trace.stages[0].handle : s.handle;
                if (gap != Gap::OpenMissing || i != discarded) (void)e.opened(image.path, h);
                if (gap != Gap::MissingStage || i != discarded)
                    e.staged(h, gap == Gap::WrongStage && i == 0 ? "" : image.path, image.name, image.kind,
                             s.flags == Flags::Reference || (gap == Gap::CombinedFlags && s.flags == Flags::Generic),
                             s.flags == Flags::Generic, s.flags == Flags::Importer && gap != Gap::WrongFlags);
                if (s.outcome == Outcome::FilteredAndClosed) filtered.push_back(i);
                if (gap == Gap::EarlyClose && i == discarded) e.filtering(h, image.path, image.name);
            }
            if (gap == Gap::ReversedClose && filtered.size() > 1)
                std::swap(filtered.front(), filtered.back());
            for (auto i : filtered) {
                const auto& s = trace.stages[i];
                e.filtering(s.handle, s.image.path, s.image.name);
                if (gap == Gap::MissingClose && i == discarded) continue;
                e.closed(gap == Gap::WrongClose ? nullptr : s.handle, gap == Gap::FailedClose ? -1 : 0);
                released[i] = true;
                if (gap == Gap::DoubleClose) e.closed(s.handle, 0);
            }
            const auto stop = start == 0 ? first_arch : start == kernel_count ? plugins.size() - 1 : plugins.size();
            for (auto i = live_plugins.size(); i < stop; ++i) {
                const auto& p = plugins[i];
                (void)e.ready(p.handle, p.path, p.name);
                if (gap == Gap::Declined && i == 0) e.reject();
                live_plugins.push_back(gap == Gap::SwapCommit && i == 0 ? plugins[1] : p);
                if (gap == Gap::WrongOrder && i == 0) ++live_plugins.back().order;
                if (gap != Gap::MissingCommit || i != 0) e.committed(live_plugins);
            }
            (void)e.end(gap == Gap::FailedPass ? RAD_E_STATE : RAD_OK);
            start = limit;
        }
        if (gap == Gap::ExtraPass) e.begin(live_plugins, false);
        if (gap != Gap::MissingPick)
            (void)e.picked(live_plugins, gap == Gap::WrongPick ? "other" : trace.selected_name,
                           trace.selected_id, "");
        if (gap == Gap::Twice) (void)e.picked(live_plugins, trace.selected_name, trace.selected_id, "");
        if (gap == Gap::StaleRegistry) live_plugins.back().handle = trace.stages[discarded].handle;
        return gap == Gap::LoadError ? RAD_E_STATE : RAD_OK;
    }

    bool run(order::Trace* retained = nullptr) {
        if (gap == Gap::MissingAuth) trusted = false;
        return journal::collect(live_plugins, family, inventory, *this,
                                [&](order::Trace& pick) { return replay(pick); }, retained);
    }
};

TEST(ppc_trace_retains_only_a_fully_matched_selection) {
    for (bool ernie : {true, false}) {
        for (auto gap : {Gap::None, Gap::ReusedBase, Gap::MissingPass, Gap::WrongStage}) {
            Replay x(ernie, gap);
            order::Trace saved;
            const bool expected = gap == Gap::None || gap == Gap::ReusedBase;
            REQUIRE(x.run(&saved) == expected);
            if (!expected) {
                CHECK(saved.stages.empty() && !saved.selected);
                continue;
            }
            CHECK(saved.selected == x.live_plugins[x.selected].handle);
            CHECK(saved.selected_name == x.trace.selected_name);
            CHECK(saved.binding == x.inventory.binding);
            REQUIRE(saved.stages.size() == x.trace.stages.size());
            for (size_t i = 0; i < saved.stages.size(); ++i) {
                CHECK(saved.stages[i].handle == x.trace.stages[i].handle);
                CHECK(saved.stages[i].outcome == x.trace.stages[i].outcome);
                CHECK(saved.stages[i].image == x.inventory.images[i]);
            }
        }
    }
}

#if defined(BRL_BRT_PPC_TRACE)
// Real empty registries exercise share and detach in the traced host. No
// plugin is loaded and no fabricated address is given to Registry::close.
TEST(ppc_trace_one_registry_loan_and_only_its_authorized_detach) {
    for (int mode : {0, 1, 2, 3, 4}) {
        rad::Registry root;
        journal::References refs(root.plugins());
        REQUIRE(!journal::session && !journal::active);
        struct Reset { ~Reset() { journal::session = nullptr; } } reset;
        journal::session = &refs;
        refs.held = true;
        refs.lend = &root;
        auto share = root.share();
        REQUIRE(share && !refs.lend && root.shared());
        REQUIRE(&share->plugins() == refs.owner);
        if (mode == 1) CHECK(!root.share());
        if (mode == 2) CHECK(!share->share());
        if (mode == 3) root.close();
        if (mode == 4) share->close();
        CHECK(refs.result.failed == (mode != 0));
        CHECK(!refs.draining && root.shared() && &root.plugins() == refs.owner);
        refs.detach = share.get();
        share->close();
        CHECK(!refs.detach && !refs.draining && !root.shared());
        share.reset();
        refs.held = false;
        root.close();
        CHECK(refs.draining && refs.result.failed == (mode != 0));
        CHECK(root.plugins().empty());
    }
}
#endif

TEST(ppc_trace_two_layouts_and_released_base_reuse) {
    for (bool ernie : {true, false}) {
        for (auto gap : {Gap::None, Gap::ReusedBase}) {
            Replay x(ernie, gap);
            REQUIRE(x.run());
            CHECK(x.checks[x.discarded] == 3);
            CHECK(x.checks[0] == 5);
            CHECK(!x.looked_up_closed);
            CHECK(!x.run());  // cached registry
            CHECK(journal::active == nullptr);
        }
    }
}

TEST(ppc_trace_checks_whole_pass_before_open_and_latches_reentry) {
    for (bool ernie : {true, false}) {
        for (auto gap : {Gap::ExtraFirst, Gap::ExtraLast, Gap::MissingFile,
                         Gap::SwapFiles, Gap::StaleFile}) {
            Replay x(ernie, gap);
            CHECK(!x.run());
            CHECK(x.opens == 0 && journal::active == nullptr);
        }
        Replay x(ernie, Gap::ReentrantCheck);
        CHECK(!x.run());
        CHECK(x.live_plugins.empty() && x.checks[0] == 5 && journal::active == nullptr);
    }
}

TEST(ppc_trace_requires_fresh_startup_and_actual_pick) {
    for (bool ernie : {true, false}) {
        for (auto gap : {Gap::NoRequest, Gap::WrongHome, Gap::WrongHierarchy, Gap::Imported,
                         Gap::Tuned, Gap::Busy, Gap::MissingPick, Gap::WrongPick, Gap::Twice}) {
            Replay x(ernie, gap);
            CHECK(!x.run());
            CHECK(journal::active == nullptr);
        }
    }
}

TEST(ppc_trace_rejects_incomplete_or_inconsistent_events) {
    for (bool ernie : {true, false}) {
        for (auto gap : {Gap::NoEvents, Gap::Scan, Gap::WrongOwner, Gap::OpenMissing,
                         Gap::StaleAtStage, Gap::StaleAtClose, Gap::StaleAtCommit, Gap::StaleAtMatch,
                         Gap::MapThrows, Gap::LoadThrows, Gap::Nested, Gap::MissingStage,
                         Gap::MissingSelection, Gap::StaleBinding, Gap::MissingAuth,
                         Gap::WrongFlags, Gap::CombinedFlags, Gap::WrongStage, Gap::DuplicateLive,
                         Gap::EarlyClose, Gap::ReversedClose, Gap::MissingClose, Gap::FailedClose,
                         Gap::WrongClose, Gap::DoubleClose, Gap::Declined, Gap::WrongOrder,
                         Gap::MissingCommit, Gap::SwapCommit, Gap::MissingPass, Gap::FailedPass,
                         Gap::ExtraPass, Gap::LoadError, Gap::ForgedStages, Gap::StaleRegistry}) {
            Replay x(ernie, gap);
            CHECK(!x.run());
            CHECK(journal::active == nullptr);
        }
    }
}
}  // namespace

RAD_TEST_MAIN()
