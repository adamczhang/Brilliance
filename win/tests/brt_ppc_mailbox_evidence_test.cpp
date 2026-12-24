/* Private Windows host fixture. No section, device or process is opened. */
#if defined(_WIN32)
#include "rad_test.h"
#include "brt/ppc_mailbox_win32.h"
#include "../../libr4d/r4d_mbsec.h"

namespace {
namespace launch = brl::brt::ppc_launch;
using launch::Error;

TEST(brt_ppc_mailbox_evidence) {
    constexpr auto gib = rad::ppc::kGiB;
    launch::Descriptor d{};
    d.world = 2;
    d.implementation = launch::kBrilliance;
    REQUIRE(d.job.set("mail98"));
    d.generation = 98;
    d.supervisor = {900, 10000};
    d.ids.executable.fill(1);
    d.ids.runtime.fill(2);
    d.ids.plugins.fill(3);
    d.ids.config.fill(4);
    d.budget.guards.floor = 6 * gib;
    d.budget.available = 112 * gib;
    d.budget.shared_min = 100 * gib;
    d.budget.projected_cap = 98 * gib;
    d.budget.job_limit = d.budget.available.get() - d.budget.guards.floor.get() - rad::ppc::job_misc(2);
    for (unsigned r = 0; r < 2; ++r) {
        auto& row = d.ranks[r];
        row.process = {910 + r, 10100 + r};
        row.physical = 1 - r;
        REQUIRE(row.bdf.set(r ? "0000:09:00.0" : "0000:03:00.0"));
        row.shared = 100 * gib;
        row.cap = 98 * gib;
    }
    rad::ppc::CtlLayout ctl{};
    ctl.ring_bytes = rad::ppc::kDefaultRingBytes;
    ctl.total = 32 * rad::ppc::kMiB + ctl.ring_bytes;
    ctl.sig = 1234;
    REQUIRE(launch::seal(d, ctl) == Error::Ok);

    r4d_mbsec::Layout local{};
    REQUIRE(r4d_mbsec::make_layout(&local, 2, 2, 131072, 73728, 64, 0, r4d_mbsec::kSlotsNonCoherent));
    r4d_mbsec::Hdr h{};
    REQUIRE(r4d_mbsec::claim(&h, local).empty());
    h.pid[0].store(910);
    h.pid[1].store(911);
    h.arrive.store(2);
    const auto name = r4d_mbsec::name("mail98", 0, 2, 7);
    BrlBrtMailboxV1 e{};
    const auto capture = [&] { return r4d_mbsec::joined_evidence(e, 1, 7, name, local, h); };
    const auto check = [&] {
        return launch::check_mailbox(d, e.ordinal, std::string_view(e.name, e.name_bytes), e.joined, e.local);
    };
    REQUIRE(capture());
    CHECK(e.version == BRL_BRT_MAILBOX_V1);
    CHECK(e.bytes == sizeof e);
    CHECK(e.rank == 1);
    CHECK(e.ordinal == 7);
    REQUIRE(e.name_bytes == name.size());
    CHECK(e.name[e.name_bytes] == '\0');
    CHECK(check() == Error::Ok);
    REQUIRE(r4d_mbsec::joined_evidence(e, 1, 8, name, local, h));
    CHECK(check() == Error::Names);
    h.sig.store(local.sig ^ 1);
    REQUIRE(capture());
    CHECK(check() == Error::Protocol);
    h.sig.store(local.sig);
    h.total.store(local.total - 1);
    REQUIRE(capture());
    CHECK(check() == Error::Protocol);
    h.total.store(local.total);
    h.pid[1].store(910);
    REQUIRE(capture());
    CHECK(check() == Error::Process);
    h.pid[1].store(911);
    h.dev[1].store(-1);
    REQUIRE(capture());
    CHECK(check() == Error::Device);
    h.dev[1].store(0);
    h.arrive.store(3);
    REQUIRE(capture());
    CHECK(check() == Error::Incomplete);
    h.arrive.store(2);
    h.nomem[0].store(1);
    REQUIRE(capture());
    CHECK(check() == Error::Stopped);
    h.nomem[0].store(0);
    h.abort.store(2);
    REQUIRE(capture());
    CHECK(check() == Error::Stopped);
    CHECK(!r4d_mbsec::joined_evidence(e, 1, 7, std::string(128, 'x'), local, h));
    CHECK(!r4d_mbsec::joined_evidence(e, 1, 7, std::string("a\0b", 3), local, h));
}

TEST(brt_ppc_mailbox_four_ranks) {
    constexpr auto gib = rad::ppc::kGiB;
    launch::Descriptor d{};
    d.world = 4;
    d.implementation = launch::kBrilliance;
    REQUIRE(d.job.set("mail98"));
    d.generation = 98;
    d.supervisor = {900, 10000};
    d.ids.executable.fill(1);
    d.ids.runtime.fill(2);
    d.ids.plugins.fill(3);
    d.ids.config.fill(4);
    d.budget.guards.floor = 6 * gib;
    d.budget.available = 112 * gib;
    d.budget.shared_min = 100 * gib;
    d.budget.projected_cap = 98 * gib;
    d.budget.job_limit = d.budget.available.get() - d.budget.guards.floor.get() - rad::ppc::job_misc(4);
    const char* bdfs[] = {"0000:03:00.0","0000:09:00.0","0000:06:00.0","0000:20:00.0"};
    for (unsigned r = 0; r < 4; ++r) {
        auto& row = d.ranks[r];
        row.process = {910 + r, 10100 + r};
        row.physical = 3 - r;
        REQUIRE(row.bdf.set(bdfs[r]));
        row.shared = 100 * gib;
        row.cap = 98 * gib;
    }
    rad::ppc::CtlLayout ctl{};
    ctl.ring_bytes = rad::ppc::kDefaultRingBytes;
    ctl.total = 32 * rad::ppc::kMiB + ctl.ring_bytes;
    ctl.sig = 1234;
    REQUIRE(launch::seal(d, ctl) == Error::Ok);


    r4d_mbsec::Layout local{};
    REQUIRE(r4d_mbsec::make_layout(&local,4,8,16384,31936,64,1,r4d_mbsec::kSlotsNonCoherent));
    CHECK(local.total == 720896);
    CHECK(local.sig == 0xed90d916831943c8ULL);
    for (int k = 0; k < 6; ++k) {
        r4d_mbsec::Hdr h{};
        REQUIRE(r4d_mbsec::claim(&h,local).empty());
        for (int i = 0; i < 4; ++i) h.pid[i].store(910 + i);
        h.arrive.store(4);
        for (int i = 0; i < 4; ++i) {
            BrlBrtMailboxV1 e{};
            REQUIRE(r4d_mbsec::joined_evidence(e,i,k,r4d_mbsec::name("mail98",0,4,k),local,h));
            const auto check = [&] { return brl::brt::ppc_rank::valid_join(d,i,4,910+i,&e); };
            REQUIRE(check());
            CHECK(!brl::brt::ppc_rank::valid_join(d,i,4,999,&e));
            CHECK(!brl::brt::ppc_rank::valid_join(d,i,4,910+i,nullptr));
            auto good = e;
            e.rank = (i+1)%4; CHECK(!check()); e = good;
            e.joined.pid[(i+1)%4].value = 910+i; CHECK(!check()); e = good;
            e.joined.dev[(i+2)%4].value = 1; CHECK(!check()); e = good;
            e.version++; CHECK(!check()); e = good;
            e.bytes--; CHECK(!check()); e = good;
            e.local.reserved = 1; CHECK(!check()); e = good;
            e.name_bytes = sizeof e.name; CHECK(!check()); e = good;
            e.name[0] = 0; CHECK(!check()); e = good;
            e.ordinal++; CHECK(!check()); e = good;
            e.joined.abort.value = 2; CHECK(!check()); e = good;
            e.joined.arrive.value = 3; CHECK(!check()); e = good;
            e.joined.sig.value ^= 1; CHECK(!check());
        }
    }
}
}  // namespace
#endif
