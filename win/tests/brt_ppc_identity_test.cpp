/* Windows host fixture only. No plugin loads, device calls or model payloads. */
#include "rad_test.h"
#include "brt/ppc_identity_win32.h"
#include <fstream>

namespace {
namespace id = brl::brt::ppc_identity;
namespace d = id::detail;
namespace fs = std::filesystem;
using id::Digest;
using d::Role;
struct Row { void* handle; unsigned kind; int order; };

fs::path scratch() {
    return fs::absolute(radtest::make_tmp_dir("identity")).lexically_normal();
}

bool write_bytes(const fs::path& p, const std::string& bytes = "abc") {
    std::ofstream out(p, std::ios::binary);
    out << bytes;
    out.close();
    return out.good();
}

std::wstring block(std::initializer_list<std::wstring_view> lines) {
    std::wstring s;
    for (auto l : lines) {
        s.append(l);
        s.push_back(0);
    }
    s.push_back(0);
    return s;
}

constexpr auto home = L"RADIANCE_HOME=C:\\fixture";
constexpr auto sections = L"BRILLIANCE_MAILBOX_SECTIONS=1";

TEST(ppc_identity_environment) {
    d::Environment a, b;
    REQUIRE(d::parse_environment(block({home, sections, L"R4D_A=x=y", L"HIP_VISIBLE_DEVICES=2",
                                        L"BRILLIANCE_PPC_RANK=0", L"BRILLIANCE_PPC_RANK_CARD=0",
                                        L"BRILLIANCE_PPC_LOG=a"}), a));
    REQUIRE(d::parse_environment(block({L"BRILLIANCE_PPC_RANK=1", L"HIP_VISIBLE_DEVICES=4",
                                        L"BRILLIANCE_PPC_RANK_CARD=3",
                                        L"BRILLIANCE_STOP_LOG=b", L"R4D_A=x=y", sections, home}), b));
    CHECK(a.digest == b.digest);
    CHECK(a.legacy == b.legacy);
    CHECK(a.legacy.size() == 3);
    for (auto extra : {L"BRILLIANCE_PPC_RANK_EXTRA=1", L"BRILLIANCE_VMM=0", L"RADIANCE_X=",
                       L"hip_force_dev_kernarg=1", L"BRL_BRT_RANK_RUNTIME=brt-3",
                       L"R4D_B=y", L"BRILLIANCE_PPC_WORLD=2"}) {
        REQUIRE(d::parse_environment(block({home, sections, L"R4D_A=x=y", extra}), b));
        CHECK(a.digest != b.digest);
    }
    CHECK(!d::parse_environment(block({home, sections, L"radiance_home=C:\\fixture"}), b));
    CHECK(!d::parse_environment(block({home, L"BRILLIANCE_MAILBOX_SECTIONS=off"}), b));
    CHECK(!d::parse_environment(block({sections, L"RADIANCE_HOME=C:\\a;D:\\b"}), b));
    CHECK(!d::parse_environment(block({sections, L"RADIANCE_HOME=relative"}), b));
    CHECK(!d::parse_environment(block({sections, L"RADIANCE_HOME=C:\\name:stream"}), b));
    CHECK(!d::parse_environment(block({home, sections, L"", L"R4D_A=x"}), b));
    auto short_block = block({home, sections});
    short_block.pop_back();
    CHECK(!d::parse_environment(short_block, b));
    CHECK(!d::parse_environment(std::wstring(d::kBlock + 1, 0), b));
}

TEST(ppc_identity_effective_config) {
    d::Environment env;
    REQUIRE(d::parse_environment(block({home, sections}), env));
    rad::fleet::FleetConfig fleet;
    auto& m = fleet.models.emplace_back();
    m.name = "deepseek-v4.1-flash";
    m.args = {"--model", "ab", "c"};
    auto& c = m.cfg;
    c.tp = 2;
    c.n_spec = 0;
    c.model = "D:/fixture/deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";
    c.override_chat_template = "D:/fixture/deepseek41-1214-minja.jinja";
    c.radiance_home = "C:/fixture";
    c.kernel_hierarchy = {"libr4d", "libref"};
    Digest a{}, b{};
    REQUIRE(d::settings(fleet, env, a));
    c.ppc_rank = 1;
    REQUIRE(d::settings(fleet, env, b));
    CHECK(a == b);
    m.args = {"--model", "a", "bc"};
    REQUIRE(d::settings(fleet, env, b));
    CHECK(a != b);
    m.args = {"--model", "ab", "c"};
    c.tp = 4;
    REQUIRE(d::settings(fleet, env, b));
    CHECK(a != b);
    c.tp = 3;
    CHECK(!d::settings(fleet, env, b));
    c.tp = 2;
    c.prefill_stage_static = true;
    REQUIRE(d::settings(fleet, env, b));
    CHECK(a != b);
    c.prefill_stage_static = false;
    c.host_pool_mib = 40960;
    REQUIRE(d::settings(fleet, env, b));
    CHECK(a != b);
    std::swap(c.kernel_hierarchy[0], c.kernel_hierarchy[1]);
    CHECK(!d::settings(fleet, env, b));
    std::swap(c.kernel_hierarchy[0], c.kernel_hierarchy[1]);
    // Automatic registration does not authorize a different input hierarchy.
    c.kernel_hierarchy = {"libr4d", "libgeneric", "libref"};
    CHECK(!d::settings(fleet, env, b));
    c.kernel_hierarchy = {"libr4d", "libref"};
    m.args.emplace_back("a\0b", 3);
    CHECK(!d::settings(fleet, env, b));
    m.args.back() = std::string(32768, 'a');
    CHECK(!d::settings(fleet, env, b));
}

TEST(ppc_identity_ds1214_settings) {
    d::Environment env;
    REQUIRE(d::parse_environment(block({home, sections}), env));
    rad::fleet::FleetConfig fleet;
    auto& m = fleet.models.emplace_back();
    m.args = {"--model", "fixture"};
    auto& c = m.cfg;
    c.model = "D:/fixture/deepseek-v4.1-flash-1214-yoco-rco-u2fast.rad";
    c.override_chat_template = "D:/fixture/deepseek41-1214-minja.jinja";
    c.radiance_home = "C:/fixture";
    c.tp = 2;
    c.n_spec = 0;
    c.kernel_hierarchy = {"libr4d", "libref"};
    Digest base{}, profiled{}, fp8{}, draft{}, other{};
    REQUIRE(d::settings(fleet, env, base));
    c.expert_profile = "D:/fixture/ds41-1214-live-expert-profile-43l.json";
    REQUIRE(d::settings(fleet, env, profiled));
    CHECK(profiled != base);
    c.kv_cache_dtype = "fp8";
    REQUIRE(d::settings(fleet, env, fp8));
    CHECK(fp8 != profiled);
    c.n_spec = 5;
    c.draft_hybrid = false;  /* on by default from Radiance 2.12.0; the profiles turn it off */
    c.draft_coupling = c.draft_verify_traversal = true;
    CHECK(!d::settings(fleet, env, other));  // missing spechub
    c.kernel_hierarchy = {"libr4d", "spechub", "libref"};
    REQUIRE(d::settings(fleet, env, draft));
    CHECK(draft != fp8);
    c.ppc_rank = 1;
    REQUIRE(d::settings(fleet, env, other));
    CHECK(other == draft);
    const auto* layout = d::dspark_layout(c);
    REQUIRE(layout);
    REQUIRE(layout->kernels.size() == 4);
    CHECK(layout->kernels[0] == L"libr4d.dll");
    CHECK(layout->kernels[1] == L"libgeneric.dll");
    CHECK(layout->kernels[2] == L"spechub.dll");
    CHECK(layout->kernels[3] == L"libref.dll");
    c.kernel_hierarchy.insert(c.kernel_hierarchy.begin(), "pearce_r4d");
    REQUIRE(d::settings(fleet, env, other));
    CHECK(other != draft);
    const auto* pearce = d::dspark_layout(c);
    REQUIRE(pearce);
    REQUIRE(pearce->kernels.size() == 5);
    CHECK(pearce->kernels.front() == L"pearce_r4d.dll");
    CHECK(std::equal(layout->kernels.begin(), layout->kernels.end(), pearce->kernels.begin() + 1));
    c.kernel_hierarchy = {"libr4d", "pearce_r4d", "spechub", "libref"};
    CHECK(!d::settings(fleet, env, other));
    c.kernel_hierarchy = {"libr4d", "libref", "spechub"};
    CHECK(!d::settings(fleet, env, other));
    c.kernel_hierarchy = {"libr4d", "spechub", "libref"};
    c.expert_profile = "D:/fixture/wrong.json";
    CHECK(!d::settings(fleet, env, other));
}

TEST(ppc_identity_bakon3_embedded_chat) {
    d::Environment env;
    REQUIRE(d::parse_environment(block({home, sections}), env));
    rad::fleet::FleetConfig fleet;
    auto& m = fleet.models.emplace_back();
    m.args = {"--model", "fixture"};
    auto& c = m.cfg;
    c.model = "D:/fixture/deepseek-v4.1-flash-1214-uncensored.rad";
    c.radiance_home = "C:/fixture";
    c.tp = 4;
    c.n_spec = 5;
    c.draft_hybrid = false;  /* on by default from Radiance 2.12.0; the profiles turn it off */
    c.draft_coupling = c.draft_verify_traversal = true;
    c.kernel_hierarchy = {"libr4d", "spechub", "libref"};
    Digest settings{}, first{}, second{};
    REQUIRE(d::settings(fleet, env, settings));
    d::Companions files;
    files.draft = d::dspark_layout(c);
    REQUIRE(files.embedded_chat());
    CHECK(files.draft->bytes == 284954742784ull);
    d::File exe, profile, model, chat;
    CHECK(files.stable(chat));
    model.role = Role::BakonModel;
    REQUIRE(d::configuration(exe, profile, model, chat, settings, first, &files));
    ++model.stamp.id[0];
    REQUIRE(d::configuration(exe, profile, model, chat, settings, second, &files));
    CHECK(first != second);
    model.role = Role::Model;
    CHECK(!d::configuration(exe, profile, model, chat, settings, second, &files));
    c.override_chat_template = "D:/fixture/deepseek41-1214-minja.jinja";
    CHECK(!d::settings(fleet, env, settings));
}

std::string expert_fixture() {
    std::string widths, rows;
    for (int i = 0; i < 43; ++i) {
        if (i) { widths += ','; rows += ','; }
        widths += i < 40 ? "384" : "2";
        rows += "[1";
        for (int e = 1; e < (i < 40 ? 384 : 2); ++e) rows += ",0";
        rows += ']';
    }
    return R"({"format":"radiance-expert-stats/1","tp":4,"n_trunk_layers":40,"n_layers":43,)"
           R"("layer_experts":[)" + widths + R"(],"counts":{"decode":[)" + rows + "]}}";
}

TEST(ppc_identity_ds1214_locked_expert) {
    const auto root = scratch();
    const auto path = root / std::wstring(d::kExpert);
    const auto u8 = path.u8string();
    rad::Config c;
    c.expert_profile.assign(reinterpret_cast<const char*>(u8.data()), u8.size());
    const auto text = expert_fixture();
    REQUIRE(d::expert_shape(text));
    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
        {"\"tp\":4", "\"tp\":2"}, {"\":40", "\":39"}, {"\":43", "\":42"},
        {"384", "383"}, {"[1,0", "[0,0"}, {"[1,0", "[1,-1"}, {"[1,0", "[1"}}) {
        auto bad = text;
        bad.replace(bad.find(from), from.size(), to);
        CHECK(!d::expert_shape(bad));
    }
    REQUIRE(write_bytes(path, text));
    uint64_t left = d::kTotal;
    // Correct shape alone cannot replace the pinned recording. Exercise
    // retention and descriptor framing independently with synthetic bytes.
    d::Companions wrong, a, b;
    CHECK(!wrong.acquire_expert(c, left));
    REQUIRE(wrong.extra.size() == 1);
    CHECK(wrong.extra.front().sha != d::kExpertSha);
    REQUIRE(a.extra.emplace_back().acquire(Role::Profile, path.native(), left, &a.expert_bytes));
    REQUIRE(b.extra.emplace_back().acquire(Role::Profile, path.native(), left, &b.expert_bytes));
    CHECK(a.expert_bytes == text);
    CHECK(b.expert_bytes == text);
    CHECK(!write_bytes(path, "{}"));
    d::File dummy;
    Digest first{}, second{}, absent{};
    REQUIRE(d::configuration(dummy, dummy, dummy, dummy, {}, absent));
    REQUIRE(d::configuration(dummy, dummy, dummy, dummy, {}, first, &a));
    REQUIRE(d::configuration(dummy, dummy, dummy, dummy, {}, second, &b));
    CHECK(first == second);
    CHECK(first != absent);
    b.extra.front().sha[0] ^= 1;
    REQUIRE(d::configuration(dummy, dummy, dummy, dummy, {}, second, &b));
    CHECK(first != second);
    b.extra.front().sha = a.extra.front().sha;
    b.extra.front().stamp.id[0] ^= 1;
    REQUIRE(d::configuration(dummy, dummy, dummy, dummy, {}, second, &b));
    CHECK(first != second);
}

TEST(ppc_identity_bound_tp4_layouts) {
    d::Environment env;
    REQUIRE(d::parse_environment(block({home, sections}), env));
    rad::fleet::FleetConfig fleet;
    auto& m = fleet.models.emplace_back();
    m.args = {"--tp", "4"};
    auto& c = m.cfg;
    c.radiance_home = "C:/fixture";
    c.model = "D:/fixture/ling-3.0-flash-sante-exl3-v3-m300.rad";
    c.tp = 4;
    c.tp_wire_exact = 1;
    c.process_per_card = true;
    c.kernel_hierarchy = {"libr4d", "libavx", "ktqi"};
    REQUIRE(d::layout(c));
    CHECK(d::layout(c)->bytes == 51219756032ull);
    Digest before{}, after{};
    REQUIRE(d::settings(fleet, env, before));
    std::swap(c.kernel_hierarchy[1], c.kernel_hierarchy[2]);
    REQUIRE(d::settings(fleet, env, after));
    CHECK(before != after);
    c.tp = 2;
    CHECK(!d::layout(c));
    c.tp = 4;
    c.ppc_pin_limit_gib = 100;
    CHECK(!d::layout(c));
    c.ppc_pin_limit_gib = 0;
    c.tp_wire_exact = 0;
    CHECK(!d::layout(c));
    c.tp_wire_exact = 1;
    c.model = "D:/fixture/glm53-flash-iqr-v4-mtp.rad";
    CHECK(!d::layout(c));
    c.expert_profile = "D:/fixture/experts.json";
    REQUIRE(d::layout(c));
    c.model = "D:/fixture/ernie55-iq3rs-iq8r-h8-dspark-experimental.rad";
    CHECK(!d::layout(c));
    c.override_chat_template = "D:/fixture/ernie.jinja";
    REQUIRE(d::layout(c));
    c.model = "D:/fixture/unrelated.rad";
    CHECK(!d::layout(c));
}

TEST(ppc_identity_file_lock_and_sha) {
    const auto root = scratch();
    const auto path = root / L"fixture-\u0394.yaml";
    const auto other = root / L"other.yaml";
    REQUIRE(write_bytes(path) && write_bytes(other));
    uint64_t left = 3;
    {
        d::File f;
        REQUIRE(f.acquire(Role::Profile, path.native(), left));
        const Digest known = {
            0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
            0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
        };
        CHECK(f.sha == known);
        CHECK(left == 0);
        CHECK(f.matches(d::open(path.native()).get()));
        CHECK(!f.matches(d::open(other.native()).get()));
        CHECK(!f.matches(INVALID_HANDLE_VALUE));
        CHECK(!f.mapped(GetModuleHandleW(nullptr)));
        CHECK(!write_bytes(path, "xyz"));
        CHECK(!MoveFileExW(other.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING));
        CHECK(f.stable());
        d::File too_big;
        CHECK(!too_big.acquire(Role::Template, other.native(), left));
    }
    REQUIRE(MoveFileExW(other.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING));
    CHECK(write_bytes(path, "xyz"));
    CHECK(d::path("C:/file:stream").empty());
    CHECK(d::path("//server/share/file").empty());
    CHECK(d::path(std::string("C:/a\0b", 6)).empty());
}

TEST(ppc_identity_model_metadata_only) {
    d::File f;
    f.role = Role::Model;
    auto& s = f.stamp;
    s.volume[0] = L'V';
    s.fixed_disk = true;
    s.serial = 7;
    s.id[0] = 1;
    s.created = s.changed = s.written = 11;
    s.attributes = FILE_ATTRIBUTE_NORMAL;
    s.links = 1;
    s.bytes = 270517260288ll;
    REQUIRE(d::acceptable(f.role, s));
    CHECK(!d::acceptable(Role::Template, s));
    const auto stamp_digest = [&] {
        d::Sha hash;
        f.write(hash);
        Digest out{};
        CHECK(hash.finish(out));
        return out;
    };
    const auto initial = stamp_digest();
    ++s.bytes;
    CHECK(!d::acceptable(f.role, s));
    s.bytes -= 2;
    CHECK(!d::acceptable(f.role, s));
    ++s.bytes;
    ++s.written;
    CHECK(initial != stamp_digest());
    --s.written;
    ++s.id[0];
    CHECK(initial != stamp_digest());
    --s.id[0];
    ++s.serial;
    CHECK(initial != stamp_digest());
    CHECK(!d::acceptable(Role::BakonModel, s));
    s.bytes = 284954742784ll;
    CHECK(!d::acceptable(Role::Model, s));
    f.role = Role::BakonModel;
    REQUIRE(d::acceptable(f.role, s));
    --s.bytes;
    CHECK(!d::acceptable(f.role, s));
    s.bytes += 2;
    CHECK(!d::acceptable(f.role, s));
    --s.bytes;
    s.deleting = true;
    CHECK(!d::acceptable(f.role, s));
}

TEST(ppc_identity_activation_inventory) {
    const auto root = scratch();
    const auto bin = root / "bin", kernel = root / "kernels", arch = root / "architectures";
    for (const auto& p : {bin, kernel, arch}) REQUIRE(fs::create_directory(p));
    for (const auto& p : {bin / "amdhip64_7.dll", kernel / "libref.dll", kernel / "libr4d.dll",
                          kernel / "a.dll", arch / "deepseek41.dll"}) REQUIRE(write_bytes(p));
    d::Inventory files, more;
    CHECK(!d::inventory(root.native(), bin.native(), files));  // missing libgeneric
    REQUIRE(write_bytes(kernel / "libgeneric.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), files));  // missing rank engine
    REQUIRE(d::inventory(root.native(), bin.native(), more, false, d::Program::Threaded));
    // A private DLL on its own is also foreign to the threaded observer.
    REQUIRE(write_bytes(bin / "brl_service.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), more, false, d::Program::Threaded));
    for (auto name : d::kRankDlls)
        if (!d::equal(name, d::kEngine) && !d::equal(name, L"brl_service.dll")) REQUIRE(write_bytes(bin / name));
    REQUIRE(write_bytes(kernel / "brl_engine.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), files));  // wrong directory
    REQUIRE(write_bytes(bin / "brl_engine.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), files));  // ambiguous basename
    REQUIRE(fs::remove(kernel / "brl_engine.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), more, false, d::Program::Threaded));
    REQUIRE(d::inventory(root.native(), bin.native(), files));
    REQUIRE(files.size() == 6 + std::size(d::kRankDlls));
    for (size_t i = 0; i < std::size(d::kRankDlls); ++i) {
        const auto& dll = files[6+i];
        CHECK(d::leaf(dll.name) == d::kRankDlls[i]);
        CHECK(dll.role == (d::equal(d::kRankDlls[i], d::kEngine) ? Role::Engine : Role::Private));
        CHECK(!d::plugin(dll.role));
        const auto wrong = kernel / d::kRankDlls[i];
        fs::rename(dll.name, wrong);
        CHECK(!d::inventory(root.native(), bin.native(), more));
        fs::rename(wrong, dll.name);
    }
    CHECK(!d::inventory(root.native(), bin.native(), more, true));
    REQUIRE(write_bytes(kernel / "spechub.dll"));
    REQUIRE(d::inventory(root.native(), bin.native(), more, true));
    REQUIRE(fs::remove(kernel / "spechub.dll"));
    CHECK(d::leaf(files[0].name) == L"libr4d.dll");
    CHECK(d::leaf(files[1].name) == L"libgeneric.dll");
    CHECK(d::leaf(files[2].name) == L"libref.dll");
    CHECK(files[3].role == Role::Hip);
    CHECK(files[4].role == Role::Kernel);
    CHECK(files[5].role == Role::Architecture);
    REQUIRE(fs::create_directory(root / "quantizers"));
    REQUIRE(write_bytes(root / "quantizers" / "extra.DLL"));
    REQUIRE(d::inventory(root.native(), bin.native(), more));
    REQUIRE(more.size() == files.size() + 1);
    CHECK(files != more);
    uint64_t left = d::kTotal;
    std::vector<d::File> locked;
    for (const auto& item : more)
        REQUIRE(locked.emplace_back().acquire(item.role, item.name, left));
    Digest a{}, b{};
    // Simulate registry rows only. Never map the fixture DLLs as executable code.
    std::vector<Row> rows = {{&locked[0], RAD_PLUGIN_KERNEL, 0}, {&locked[1], RAD_PLUGIN_KERNEL, 1},
                             {&locked[2], RAD_PLUGIN_KERNEL, 2}, {&locked[5], RAD_PLUGIN_ARCH, 3},
                             {&locked[6], RAD_PLUGIN_QUANT, 4}};
    const auto mapped = [](const d::File& f, HMODULE h) {
        return static_cast<const void*>(&f) == static_cast<const void*>(h);
    };
    const auto selected = static_cast<HMODULE>(rows[3].handle);
    REQUIRE(d::registration(locked, rows, selected, mapped));
    // The old two-kernel expectation and an extra staged-only kernel both
    // fail even when the resulting rows have contiguous orders.
    auto missing = rows;
    missing.erase(missing.begin() + 1);
    for (auto& row : missing) if (row.order > 1) --row.order;
    CHECK(!d::registration(locked, missing, selected, mapped));
    auto extra = rows;
    extra.insert(extra.begin() + 3, Row{&locked[4], RAD_PLUGIN_KERNEL, 3});
    ++extra[4].order;
    ++extra[5].order;
    CHECK(!d::registration(locked, extra, selected, mapped));
    std::swap(rows[1].handle, rows[2].handle);
    CHECK(!d::registration(locked, rows, selected, mapped));
    std::swap(rows[1].handle, rows[2].handle);
    rows[1].handle = &locked[4];
    CHECK(!d::registration(locked, rows, selected, mapped));
    rows[1].handle = &locked[1];
    rows[1].kind = RAD_PLUGIN_ARCH;
    CHECK(!d::registration(locked, rows, selected, mapped));
    rows[1].kind = RAD_PLUGIN_KERNEL;
    CHECK(!d::registration(locked, rows, static_cast<HMODULE>(rows[0].handle), mapped));
    std::swap(rows[0].handle, rows[2].handle);
    CHECK(!d::registration(locked, rows, selected, mapped));
    std::swap(rows[0].handle, rows[2].handle);
    rows.back().order = 1;
    CHECK(!d::registration(locked, rows, selected, mapped));
    rows.pop_back();
    CHECK(!d::registration(locked, rows, selected, mapped));
    REQUIRE(d::manifest(locked, root.native(), a));
    for (auto& dll : locked) {
        if (!d::rank_dll(dll.role)) continue;
        auto alias = dll.stamp;
        ++alias.links;
        CHECK(!d::acceptable(dll.role, alias));
        dll.sha[0] ^= 1;
        REQUIRE(d::manifest(locked, root.native(), b));
        CHECK(a != b);
        dll.sha[0] ^= 1;
    }
    std::swap(locked[0], locked[1]);
    REQUIRE(d::manifest(locked, root.native(), b));
    CHECK(a != b);
    std::swap(locked[0], locked[1]);
    locked.back().role = Role::Kernel;
    REQUIRE(d::manifest(locked, root.native(), b));
    CHECK(a != b);
    locked.clear();
    REQUIRE(write_bytes(bin / "libref.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), more));
    REQUIRE(fs::remove(bin / "libref.dll"));
    REQUIRE(fs::remove(arch / "deepseek41.dll"));
    CHECK(!d::inventory(root.native(), bin.native(), more));
}

TEST(ppc_identity_mapped_image_and_state) {
    d::File exe;
    uint64_t left = d::kTotal;
    REQUIRE(exe.acquire(Role::Exe, d::module_path(nullptr), left));
    CHECK(exe.mapped(GetModuleHandleW(nullptr)));
    CHECK(!exe.mapped(nullptr));
    CHECK(!exe.mapped(GetModuleHandleW(L"kernel32.dll")));

    id::Frozen owner;
    id::Identities ids{};
    ids.runtime.fill(1);
    CHECK(owner.identities(ids) == id::Error::State);
    CHECK(ids == id::Identities{});
    CHECK(owner.verify_runtime(nullptr) == id::Error::State);
    CHECK(owner.verify_stage(nullptr) == id::Error::State);
    const std::vector<Row> empty;
    CHECK(owner.verify_rank_modules(nullptr, empty, nullptr) == id::Error::State);
    const auto yaml = scratch() / "profile.yaml";
    REQUIRE(write_bytes(yaml));
    const auto utf8 = yaml.u8string();
    const std::string name(reinterpret_cast<const char*>(utf8.data()), utf8.size());
    REQUIRE(owner.lock_profile(name) == id::Error::Ok);
    CHECK(owner.lock_profile(name) == id::Error::State);
    CHECK(owner.matches_reader(id::Input::Profile, d::open(yaml.native()).get()));
    CHECK(!owner.matches_reader(id::Input::Model, d::open(yaml.native()).get()));
    rad::fleet::FleetConfig fleet;
    CHECK(owner.supervisor(fleet, {}) == id::Error::Environment);
    CHECK(owner.identities(ids) == id::Error::State);
    CHECK(owner.rank(fleet) == id::Error::State);
}
}  // namespace

RAD_TEST_MAIN()
