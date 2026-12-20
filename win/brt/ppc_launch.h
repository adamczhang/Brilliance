/* Private PPC launch agreement. The supervisor publishes one immutable Descriptor
 * for the whole job. No HIP, Win32, selector resolution or environment access here.
 * RankFacts are independent process observations, never decoded from the packet. */
#pragma once

#include "ppc/ctl.h"
#include "ppc/wire.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>

namespace brl::brt::ppc_launch {
namespace ppc = rad::ppc;
using std::uint32_t;
using std::uint64_t;

// All wire fields have byte alignment. No packing pragmas, native integers,
// C strings from untrusted memory, addresses, handles or compiler padding.
template<class T>
struct Little {
    std::array<std::uint8_t, sizeof(T)> bytes{};

    constexpr Little() = default;
    constexpr Little(T v) {
        for (auto& b : bytes) {
            b = static_cast<std::uint8_t>(v);
            v >>= 8;
        }
    }
    constexpr T get() const {
        T v = 0;
        for (auto i = bytes.size(); i; --i) v = (v << 8) | bytes[i - 1];
        return v;
    }
    bool operator==(const Little&) const = default;
};
using U32 = Little<uint32_t>;
using U64 = Little<uint64_t>;

template<std::size_t N>
struct Text {
    std::array<char, N> bytes{};

    // A failed assignment clears the field. No truncation or embedded NULs.
    [[nodiscard]] bool set(std::string_view s) {
        Text t{};
        const bool ok = !s.empty() && s.size() < N && s.find('\0') == s.npos;
        if (ok) std::memcpy(t.bytes.data(), s.data(), s.size());
        *this = t;
        return ok;
    }
    std::string_view view() const {
        std::string_view s(bytes.data(), N);
        const auto n = s.find('\0');
        return n == s.npos || s.find_first_not_of('\0', n) != s.npos ? std::string_view{} : s.substr(0, n);
    }
    bool operator==(const Text&) const = default;
};

using Digest = std::array<std::uint8_t, 32>;
struct Identities {
    Digest executable{}, runtime{}, plugins{}, config{};  // raw SHA-256, ordered manifest for plugins
    bool operator==(const Identities&) const = default;
};

struct Protocol {
    U32 control, step_and_sampler, mailbox, radiance, sdk;
    bool operator==(const Protocol&) const = default;
};
inline constexpr Protocol kProtocol{ppc::kCtlVersion, ppc::kWireVersion, 1, 52, 2};
inline constexpr uint32_t kMailboxMagic = 0x424d4252u;  // r4d_mbsec::kMagic
inline constexpr uint32_t kMagic = 0x4c505242u;  // BRPL
inline constexpr uint32_t kVersion = 1;
inline constexpr uint32_t kBrilliance = 3;  // wire ids, zero means missing

struct Process {
    U32 pid;
    U64 created;  // process creation FILETIME, in 100 ns ticks
    bool operator==(const Process&) const = default;
};
struct Rank {
    Process process;
    U32 physical;  // unrestricted HIP ordinal, NOT the child's device 0
    Text<16> bdf;
    U64 shared, cap;  // effective single-card shared budget and lowered process cap
    bool operator==(const Rank&) const = default;
};
struct Guards {
    U64 floor, process_override, yaml_limit, env_limit;  // bytes, zero only for an absent override
    bool operator==(const Guards&) const = default;
};
struct Budget {
    Guards guards;
    U64 available, shared_min, projected_cap, job_limit;  // supervisor's frozen startup figures
};
struct Names {
    Text<112> control, stop, abort, cmd_prefix, rpc_prefix, ar_prefix, settle_prefix;
    bool operator==(const Names&) const = default;
};

struct Descriptor {
    U32 magic, version, bytes, implementation, world, group;
    Protocol protocol;
    Text<72> job;  // same extent as CtlHeader::job
    Process supervisor;
    U64 generation, ring_bytes, layout_sig, total_bytes;
    Identities ids;
    Budget budget;
    std::array<Rank, ppc::kMaxRanks> ranks;  // index is the global rank, unused rows all zero
    Names names;
};
static_assert(sizeof(Descriptor) == 1520 && alignof(Descriptor) == 1);
static_assert(std::is_trivially_copyable_v<Descriptor> && std::has_unique_object_representations_v<Descriptor>);
static_assert(offsetof(Descriptor, job) == 44 && offsetof(Descriptor, ids) == 160);
static_assert(offsetof(Descriptor, budget) == 288 && offsetof(Descriptor, ranks) == 352);
static_assert(offsetof(Descriptor, names) == 736 && sizeof(Descriptor) <= ppc::kAgreeBytes);
static_assert(sizeof(ppc::CtlHeader::job) == sizeof(Descriptor::job));

enum class Error {
    Ok, Size, Format, Implementation, Protocol, Job, Process, Device, Identity,
    Budget, Names, Control, Incomplete, Stopped, Peer, Agreement
};

namespace detail {
inline bool job_ok(std::string_view job) {
    if (job.empty() || job.size() > 64) return false;
    for (char c : job)
        if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') &&
            !(c >= '0' && c <= '9') && c != '_' && c != '-' && c != '.') return false;
    return true;
}

inline bool bdf_ok(std::string_view b) {
    // Match dev_pci_address's canonical lower-case dddd:bb:dd.f and BRT's domain-zero bus ids.
    const auto hex = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    return b.size() == 12 && b.starts_with("0000:") && hex(b[5]) && hex(b[6]) && b[7] == ':' &&
           (b[8] == '0' || b[8] == '1') && hex(b[9]) && b[10] == '.' && b[11] >= '0' && b[11] <= '7';
}

// One PPC engine, first claim in a fresh process (slot base 0). The two
// instance counters are independent and are assigned later by libr4d.
inline bool names(const Descriptor& d, Names& n) {
    const auto j = d.job.view();
    if (!job_ok(j) || d.world.get() < 2 || d.world.get() > ppc::kMaxRanks || d.group.get() != 0) return false;
    char buf[112]{};
    const auto build = [&](Text<112>& field, std::string_view suffix) {
        constexpr std::string_view base = "Local\\Brilliance-";
        std::memcpy(buf, base.data(), base.size());
        std::memcpy(buf + base.size(), j.data(), j.size());
        const auto pos = base.size() + j.size();
        if (suffix.size() >= sizeof buf - pos) return false;
        std::memcpy(buf + pos, suffix.data(), suffix.size());
        return field.set({buf, pos + suffix.size()});
    };
    char ar[] = "-g0-w0-ar-", settle[] = "-g0-w0-settle-";
    ar[5] = settle[5] = static_cast<char>('0' + d.world.get());
    return build(n.control, "-ctl") && build(n.stop, "-stop") && build(n.abort, "-abort") &&
           build(n.cmd_prefix, "-cmd-") && build(n.rpc_prefix, "-rpc-") &&
           build(n.ar_prefix, ar) && build(n.settle_prefix, settle);
}

inline uint64_t lower(uint64_t limit, uint64_t request) {
    return request && request < limit ? request : limit;
}
inline bool cap_ok(uint64_t shared, uint64_t request, uint64_t cap) {
    return shared <= INT64_MAX && shared > ppc::kPinMargin &&
           cap == lower(shared - ppc::kPinMargin, request);
}

inline bool budget_ok(const Budget& b, uint32_t world) {
    const auto& g = b.guards;
    const auto floor = g.floor.get(), available = b.available.get(), cap = b.projected_cap.get();
    const auto request = g.process_override.get();
    if (floor < ppc::kDefaultFloor || floor > (uint64_t{1} << 50) ||
        available > INT64_MAX || available <= floor ||
        request > INT64_MAX || request % ppc::kGiB ||
        g.yaml_limit.get() > INT64_MAX || g.env_limit.get() > INT64_MAX ||
        !cap_ok(b.shared_min.get(), request, cap) || cap > uint64_t{INT64_MAX} / world) return false;
    const uint64_t misc = ppc::kLeaderMisc + (world - 1) * ppc::kFollowerMisc;
    if (available - floor <= misc) return false;
    // supervise -> resolve_pin_limit. Tighten both bounds, then apply both operator limits.
    const auto room = available - floor - misc;
    const auto hard = cap * world < room ? cap * world : room;
    return b.job_limit.get() == lower(lower(hard, g.yaml_limit.get()), g.env_limit.get());
}
}  // namespace detail

// Expand a validated prefix without consuming a counter. cmd/rpc use the
// follower rank. ar/settle use their respective nonnegative instance ordinal.
[[nodiscard]] inline Text<128> numbered(const Text<112>& prefix, std::int64_t ordinal) {
    Text<128> out{};
    const auto s = prefix.view();
    if (s.empty() || ordinal < 0) return {};
    auto* p = out.bytes.data();
    std::memcpy(p, s.data(), s.size());
    if (std::to_chars(p + s.size(), p + out.bytes.size() - 1, ordinal).ec != std::errc{}) return {};
    return out;
}

[[nodiscard]] inline Error validate(const Descriptor& d) {
    if (d.bytes.get() != sizeof d) return Error::Size;
    if (d.magic.get() != kMagic || d.version.get() != kVersion) return Error::Format;
    // The candidate is reserved. This build cannot run it even if every rank asks.
    if (d.implementation.get() != kBrilliance) return Error::Implementation;
    if (d.protocol != kProtocol || d.group.get()) return Error::Protocol;
    const auto world = d.world.get();
    if (world < 2 || world > ppc::kMaxRanks || !detail::job_ok(d.job.view()) || !d.generation.get())
        return Error::Job;
    if (!d.supervisor.pid.get() || !d.supervisor.created.get()) return Error::Process;
    if (d.ids.executable == Digest{} || d.ids.runtime == Digest{} ||
        d.ids.plugins == Digest{} || d.ids.config == Digest{}) return Error::Identity;
    const auto ring = d.ring_bytes.get();
    if (ring < ppc::kMiB || ring > 256 * ppc::kMiB || ring % ppc::kMiB ||
        !d.layout_sig.get() || !d.total_bytes.get() || d.total_bytes.get() > INT64_MAX) return Error::Control;
    if (!detail::budget_ok(d.budget, world)) return Error::Budget;
    for (uint32_t r = 0; r < d.ranks.size(); ++r) {
        const auto& a = d.ranks[r];
        if (r >= world) {
            if (a != Rank{}) return Error::Format;
            continue;
        }
        if (!a.process.pid.get() || a.process.pid == d.supervisor.pid || !a.process.created.get())
            return Error::Process;
        if (a.physical.get() > 255 || !detail::bdf_ok(a.bdf.view())) return Error::Device;
        if (a.shared.get() < d.budget.shared_min.get() ||
            !detail::cap_ok(a.shared.get(), d.budget.guards.process_override.get(), a.cap.get()))
            return Error::Budget;
        for (uint32_t q = 0; q < r; ++q) {
            const auto& other = d.ranks[q];
            if (a.process.pid == other.process.pid) return Error::Process;
            if (a.physical == other.physical || a.bdf.view().substr(5, 2) == other.bdf.view().substr(5, 2))
                return Error::Device;  // bus-based selection must also be unambiguous
        }
    }
    Names n{};
    return detail::names(d, n) && n == d.names ? Error::Ok : Error::Names;
}

// Supervisor only. Stamp transport metadata, never repair a received descriptor.
[[nodiscard]] inline Error seal(Descriptor& d, const ppc::CtlLayout& layout) {
    d.magic = 0;
    if (layout.ring_bytes <= 0 || layout.total <= 0 || !layout.sig) return Error::Control;
    d.magic = kMagic;
    d.version = kVersion;
    d.bytes = sizeof d;
    d.protocol = kProtocol;
    d.ring_bytes = static_cast<uint64_t>(layout.ring_bytes);
    d.layout_sig = layout.sig;
    d.total_bytes = static_cast<uint64_t>(layout.total);
    const auto error = detail::names(d, d.names) ? validate(d) : Error::Names;
    if (error != Error::Ok) d.magic = 0;
    return error;
}

[[nodiscard]] inline Error decode(std::span<const std::byte> bytes, Descriptor& out) {
    Descriptor copy{};
    if (bytes.size() == sizeof copy) std::memcpy(&copy, bytes.data(), sizeof copy);
    const auto error = bytes.size() == sizeof copy ? validate(copy) : Error::Size;
    out = error == Error::Ok ? copy : Descriptor{};
    return error;
}

// Caller takes the process settings once at entry. Complete device and module
// observations before the agreement. A missing reading must never become a default.
struct RankFacts {
    int rank = -1, world = -1, visible = -1, device = -1, group = -1;
    uint32_t implementation = 0;
    Protocol protocol{};
    Text<72> job{};
    Process supervisor{};
    uint64_t generation = 0;
    Rank self{};
    Identities ids{};
    Guards guards{};
    bool supervisor_alive = false, settings_frozen = false, discrete = false;
    bool mailbox_sections = false, exact_wire = false, eligible = false;
};

[[nodiscard]] inline Error check_rank(const Descriptor& d, const RankFacts& f) {
    if (const auto e = validate(d); e != Error::Ok) return e;
    if (!f.supervisor_alive || !f.settings_frozen || !f.eligible) return Error::Incomplete;
    if (f.implementation != d.implementation.get()) return Error::Implementation;
    if (!f.mailbox_sections || !f.exact_wire || f.protocol != d.protocol ||
        f.group != static_cast<int>(d.group.get())) return Error::Protocol;
    if (f.job != d.job || f.generation != d.generation.get() || f.world != static_cast<int>(d.world.get()) ||
        f.rank < 0 || f.rank >= f.world) return Error::Job;
    const auto& expected = d.ranks[static_cast<std::size_t>(f.rank)];
    if (f.supervisor != d.supervisor || f.self.process != expected.process) return Error::Process;
    if (f.ids != d.ids) return Error::Identity;
    if (!f.discrete || f.visible != 1 || f.device != 0 || f.self.physical != expected.physical ||
        f.self.bdf != expected.bdf) return Error::Device;
    if (f.guards != d.budget.guards || f.self.cap != expected.cap || f.self.shared != expected.shared)
        return Error::Budget;
    return Error::Ok;
}

static_assert(sizeof(Descriptor) <= sizeof(ppc::CtlHeader::launch));

// The descriptor binds the whole rank set. Publish only after the supervisor
// has recorded every child identity and finalized the shared budget.
inline Error matches_job(const Descriptor& d, const ppc::Ctl& ctl) {
    if (!ctl.on() || !ctl.header() || !ctl.ledger()) return Error::Control;
    const auto& h = *ctl.header();
    if (h.abort.load() || h.stop.load()) return Error::Stopped;
    if (h.magic != ppc::kCtlMagic || h.version != ppc::kCtlVersion ||
        d.job.view() != ctl.job() || std::memcmp(h.job, d.job.bytes.data(), sizeof h.job) ||
        h.supervisor_pid != d.supervisor.pid.get() || h.generation != d.generation.get() ||
        h.world != ctl.world() || d.world.get() != static_cast<uint32_t>(ctl.world()) ||
        h.ring_bytes != ctl.layout().ring_bytes || h.layout_sig != ctl.layout().sig ||
        h.total_bytes != ctl.layout().total || d.layout_sig.get() != h.layout_sig ||
        d.ring_bytes.get() != static_cast<uint64_t>(h.ring_bytes) ||
        d.total_bytes.get() != static_cast<uint64_t>(h.total_bytes)) return Error::Control;
    if (ctl.ledger()->limit.load() != static_cast<std::int64_t>(d.budget.job_limit.get()) ||
        ctl.ledger()->floor.load() != static_cast<std::int64_t>(d.budget.guards.floor.get()))
        return Error::Budget;
    for (int i = 0; i < ppc::kMaxRanks; ++i)
        if (h.rank[i].pid.load() != d.ranks[i].process.pid.get()) return Error::Process;
    return Error::Ok;
}

[[nodiscard]] inline Error publish(ppc::Ctl& ctl, const Descriptor& d) {
    if (ctl.rank() != -1) return Error::Control;
    if (const auto e = validate(d); e != Error::Ok) return e;
    if (const auto e = matches_job(d, ctl); e != Error::Ok) return e;
    auto& h = *ctl.header();
    uint32_t empty = 0;
    if (!h.launch_bytes.compare_exchange_strong(empty, UINT32_MAX)) return Error::Control;
    std::memcpy(h.launch, &d, sizeof d);
    h.launch_bytes.store(sizeof d, std::memory_order_release);
    return Error::Ok;
}

[[nodiscard]] inline Error snapshot(const ppc::Ctl& ctl, Descriptor& out) {
    out = {};
    if (!ctl.on() || ctl.rank() < 0) return Error::Control;
    const auto& h = *ctl.header();
    const auto bytes = h.launch_bytes.load(std::memory_order_acquire);
    if (!bytes || bytes == UINT32_MAX) return Error::Incomplete;
    if (bytes != sizeof(Descriptor)) return Error::Size;
    Descriptor d{};
    if (const auto e = decode(std::as_bytes(std::span(h.launch, bytes)), d); e != Error::Ok) return e;
    if (const auto e = matches_job(d, ctl); e != Error::Ok) return e;
    out = d;
    return Error::Ok;
}

// Use Ctl::open's independently computed layout, plus the actual mapped header
// and ledger. Check all published PIDs before trusting this job's membership.
template<class Control>
[[nodiscard]] Error check_control(const Descriptor& d, const RankFacts& f, const Control& ctl) {
    if (const auto e = check_rank(d, f); e != Error::Ok) return e;
    if (!ctl.on() || ctl.world() != f.world || ctl.rank() != f.rank || ctl.job() != f.job.view() ||
        !ctl.header() || !ctl.ledger()) return Error::Control;
    const auto& h = *ctl.header();
    const auto& l = ctl.layout();
    if (h.abort.load() || h.stop.load()) return Error::Stopped;
    if (h.magic != ppc::kCtlMagic || h.version != d.protocol.control.get() || h.world != f.world ||
        std::memcmp(h.job, d.job.bytes.data(), sizeof h.job) || h.generation != f.generation ||
        h.supervisor_pid != f.supervisor.pid.get() || h.layout_sig != l.sig || h.layout_sig != d.layout_sig.get() ||
        h.ring_bytes != l.ring_bytes || h.ring_bytes != static_cast<std::int64_t>(d.ring_bytes.get()) ||
        h.total_bytes != l.total || h.total_bytes != static_cast<std::int64_t>(d.total_bytes.get()))
        return Error::Control;
    for (int r = 0; r < ppc::kMaxRanks; ++r) {
        const auto& row = h.rank[r];
        if (row.pid.load() != d.ranks[static_cast<std::size_t>(r)].process.pid.get()) return Error::Process;
        const auto state = row.state.load();
        if (r < f.world && state != ppc::kRankStarting && state != ppc::kRankAgreeing &&
            !(state == ppc::kRankNone && r != f.rank)) return Error::Incomplete;
    }
    if (ctl.ledger()->limit.load() != static_cast<std::int64_t>(d.budget.job_limit.get()) ||
        ctl.ledger()->floor.load() != static_cast<std::int64_t>(f.guards.floor.get())) return Error::Budget;
    return Error::Ok;
}

// For each real AR instance AFTER mbsec_join, before use. Compare the
// actual name and joined header to the independently calculated local Layout.
// Keep r4d_mbsec.h (and windows.h) out of the portable engine header.
// Settle meetings use another counter and do not have this claim layout.
template<class Header, class Layout>
[[nodiscard]] Error check_mailbox(const Descriptor& d, std::int64_t ordinal, std::string_view actual,
                                  const Header& h, const Layout& l) {
    if (const auto e = validate(d); e != Error::Ok) return e;
    if (ordinal < 0 || numbered(d.names.ar_prefix, ordinal).view() != actual) return Error::Names;
    if (h.magic.load() != kMailboxMagic || h.version.load() != d.protocol.mailbox.get() ||
        l.world != static_cast<int>(d.world.get()) || !l.sig || l.total <= 0 ||
        h.sig.load() != l.sig || h.total.load() != l.total) return Error::Protocol;
    if (h.abort.load()) return Error::Stopped;
    if (h.arrive.load() != d.world.get()) return Error::Incomplete;
    for (uint32_t r = 0; r < d.world.get(); ++r) {
        if (h.nomem[r].load()) return Error::Stopped;
        if (h.pid[r].load() != d.ranks[r].process.pid.get()) return Error::Process;
        if (h.dev[r].load() != 0) return Error::Device;
    }
    return Error::Ok;
}

// Continue the EXISTING configuration hash. The exact comparison below also
// covers every byte, so a 64-bit collision cannot hide different descriptors.
inline uint64_t bound_hash(const Descriptor& d, uint64_t config_hash) {
    return ppc::fnv1a(&d, sizeof d, config_hash);
}

struct Result {
    Error error = Error::Incomplete;
    int who = -1;
    int status = 0;  // preserve a failing Ctl call's original status
};

// One call per rank. As with Ctl::agree_equal, the caller posts the first
// startup error and aborts on any failure. Never cache a previous success.
template<class Control>
[[nodiscard]] Result agree(const Descriptor& d, const RankFacts& f, Control& ctl, uint64_t config_hash) {
    if (const auto e = check_control(d, f, ctl); e != Error::Ok) return {e, f.rank};
    // Ctl::agree_round increments arrived before setting state. Publish ours first
    // so no peer can finish this barrier while our row still says Starting.
    ctl.set_state(ppc::kRankAgreeing);
    std::array<Descriptor, ppc::kMaxRanks> all{};
    if (const int s = ctl.agree_all("ident.launch", &d, sizeof d, all.data()); s != 0)
        return {Error::Agreement, -1, s};
    for (int r = 0; r < f.world; ++r) {
        if (std::memcmp(&all[static_cast<std::size_t>(r)], &d, sizeof d)) return {Error::Peer, r};
        if (ctl.header()->rank[r].state.load() != ppc::kRankAgreeing) return {Error::Incomplete, r};
    }
    const auto hash = bound_hash(d, config_hash);
    ctl.header()->rank[f.rank].cfg_hash.store(hash);
    int who = -1;
    if (const int s = ctl.agree_equal("ident.config", hash, &who); s != 0)
        return {Error::Agreement, who, s};
    if (const auto e = check_control(d, f, ctl); e != Error::Ok) return {e, f.rank};
    for (int r = 0; r < f.world; ++r) {
        const auto& row = ctl.header()->rank[r];
        if (row.state.load() != ppc::kRankAgreeing || row.cfg_hash.load() != hash)
            return {Error::Incomplete, r};
    }
    return {Error::Ok};
}

}  // namespace brl::brt::ppc_launch
