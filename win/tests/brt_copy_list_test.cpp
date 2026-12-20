// Same walk and error slot as the Windows backend, without loading HIP.
#include "rad_test.h"
#include "brt/copy_list.h"
#include "../device/stream_card_scope.h"

namespace {
using brl::brt::CheckpointCopy;

struct FakeList {
    char src[32]{}, dst[32]{};
    RadCopySeg segs[5]{{nullptr, nullptr, 0}, {src, dst, 4}, {nullptr, nullptr, 0},
                       {src + 4, dst + 4, 12}, {src + 16, dst + 16, 16}};
    int calls = 0, notes = 0;
    int64_t total = -1;
    const void* unbacked = nullptr;

    int run(int fail_at) {
        return brl::brt::copy_list(segs, 5,
            [&](const void* p, int64_t) { return p != unbacked; },
            [&](const RadCopySeg&) { return ++calls == fail_at ? 719 : 0; },
            [](int rc, int position, int n, int64_t bytes, int submitted) {
                brl::brt::copy_list_error(position, n, bytes, submitted, rc,
                                          "hipErrorLaunchFailure", "unspecified launch failure");
                return RAD_E_DEVICE;
            },
            [&](const RadCopySeg&) { ++notes; }, total);
    }
};

struct FakeCards {
    inline static int owner_error, current_error, select_error, restore_error, launch_error;
    inline static int calls, restores, launches;
    static int owner(void*, int* card) { ++calls; *card = 1; return owner_error; }
    static int current(int* card) { ++calls; *card = 0; return current_error; }
    static int select(int card) {
        ++calls;
        if (!card) ++restores;
        return card ? select_error : restore_error;
    }
    static int last() { return launch_error; }
    static int run(int owner_rc, int current_rc, int select_rc, int launch_rc, int restore_rc) {
        owner_error = owner_rc;
        current_error = current_rc;
        select_error = select_rc;
        launch_error = launch_rc;
        restore_error = restore_rc;
        calls = restores = launches = 0;
        rad::StreamCardScope<FakeCards> scope(&calls);
        if (scope.status()) return scope.status();
        ++launches;
        return scope.finish();
    }
};

TEST(stream_card_refuses_launch_on_query_or_selection_failure) {
    CHECK_EQ(FakeCards::run(719, 0, 0, 0, 0), -719);
    CHECK_EQ(FakeCards::calls, 1);
    CHECK_EQ(FakeCards::launches, 0);
    CHECK_EQ(FakeCards::run(0, 700, 0, 0, 0), -700);
    CHECK_EQ(FakeCards::calls, 2);
    CHECK_EQ(FakeCards::launches, 0);
    CHECK_EQ(FakeCards::run(0, 0, 101, 0, 0), -101);
    CHECK_EQ(FakeCards::calls, 3);
    CHECK_EQ(FakeCards::launches, 0);
}

TEST(stream_card_preserves_launch_error_across_restore_and_reports_restore_failure) {
    CHECK_EQ(FakeCards::run(0, 0, 0, 0, 0), 0);
    CHECK_EQ(FakeCards::launches, 1);
    CHECK_EQ(FakeCards::restores, 1);
    CHECK_EQ(FakeCards::run(0, 0, 0, 719, 101), -719);
    CHECK_EQ(FakeCards::restores, 1);
    CHECK_EQ(FakeCards::run(0, 0, 0, 0, 101), -101);
    CHECK_EQ(FakeCards::restores, 1);
}

TEST(checkpoint_list_refuses_address_wrap_and_overrun_before_first_copy) {
    FakeList list;
    list.segs[4].src = reinterpret_cast<void*>(UINTPTR_MAX - 7);
    CheckpointCopy copy;
    REQUIRE_EQ(list.run(0), RAD_E_INVAL);
    CHECK_EQ(list.calls, 0);
    CHECK(copy.detail().find("address overflow") != std::string::npos);
    list.segs[4].src = list.src + 16;
    int calls = 0;
    int64_t total = 0;
    const int status = brl::brt::copy_list(list.segs, 5,
        [&](const void* p, int64_t bytes) {
            return brl::brt::copy_span(p, p == list.dst + 16 ? 15 : 32, 0, bytes);
        },
        [&](const RadCopySeg&) { ++calls; return 0; },
        [](int, int, int, int64_t, int) { return RAD_E_DEVICE; },
        [](const RadCopySeg&) {}, total);
    CHECK_EQ(status, RAD_E_INVAL);
    CHECK_EQ(calls, 0);
}

TEST(ranged_upload_orders_rewrites_and_stops_on_a_failed_group) {
    // A later range overwrites the prefix, then another overwrites that range.
    const RadCopyRange ranges[] = {{0, 16, 8}, {8, 24, 8}, {0, 0, 0},
                                   {16, 8, 8}, {24, 12, 8}};
    int groups = 0;
    auto submit = [&](int64_t prefix, const RadCopyRange* r, int n) {
        CHECK_EQ(prefix, groups == 0 ? 16 : 0);
        CHECK_EQ(n, groups == 0 ? 3 : 1);
        CHECK(r == ranges + (groups == 0 ? 0 : groups + 2));
        ++groups;
        return 0;
    };
    CHECK_EQ(brl::brt::ordered_ranges(16, ranges, 5, submit), 0);
    CHECK_EQ(groups, 3);
    groups = 0;
    CHECK_EQ(brl::brt::ordered_ranges(16, ranges, 5,
        [&](int64_t, const RadCopyRange*, int) { return ++groups == 2 ? -719 : 0; }), -719);
    CHECK_EQ(groups, 2);
    groups = 0;
    CHECK_EQ(brl::brt::ordered_ranges(16, nullptr, 0,
        [&](int64_t p, const RadCopyRange* r, int n) {
            ++groups;
            return p == 16 && !r && n == 0 ? 0 : -1;
        }), 0);
    CHECK_EQ(groups, 1);
}

// Review finding 1 (2026-12-19): the host address of a registered view never reaches a copy kernel.
TEST(a_copy_kernel_is_never_given_the_host_address_of_a_view) {
    using brl::brt::CopyEnd;
    using brl::brt::CopyMem;
    using brl::brt::kernel_address;
    /* The 2026-11-17 measurement: a view at 0x209e1e60000, the cards' address 0x20ac00000. */
    const uintptr_t view = 0x209e1e60000ull, card = 0x20ac00000ull;
    const int64_t len = 1 << 20;
    auto in_view = [&](uintptr_t off, uintptr_t device) {
        return CopyEnd{CopyMem::View, view + off, len - (int64_t)off, view, device};
    };
    /* Translated: the device address plus the offset into the view. */
    CHECK_EQ(kernel_address(in_view(0, card), 4096), card);
    CHECK_EQ(kernel_address(in_view(0x1230, card), 64), card + 0x1230);
    CHECK_EQ(kernel_address(in_view(0x1230, card), len - 0x1230), card + 0x1230);
    CHECK_EQ(kernel_address(in_view(0, card), 0), card);
    /* No device address, no kernel: the caller uses the runtime's copy or refuses. */
    CHECK_EQ(kernel_address(in_view(0, 0), 4096), (uintptr_t)0);
    CHECK_EQ(kernel_address(in_view(0x1230, 0), 64), (uintptr_t)0);
    /* A copy that leaves the view, or whose extent is unknown, has none either. */
    CHECK_EQ(kernel_address(in_view(0x1230, card), len - 0x1230 + 1), (uintptr_t)0);
    CHECK_EQ(kernel_address(in_view(0, card), -1), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::View, view, -1, view, card}, 64), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::View, view - 4096, len, view, card}, 64), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::View, view, len, 0, card}, 64), (uintptr_t)0);
    /* A device address that is not a page-for-page image of the view is not used. */
    CHECK_EQ(kernel_address(in_view(0, card + 16), 64), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::View, UINTPTR_MAX - 4095, 16, 4096, UINTPTR_MAX - 8191}, 16),
             (uintptr_t)0);
    /* The invariant, over offsets and sizes: whatever comes back is never inside the host view
     * when the cards reach it somewhere else. */
    for (uintptr_t off = 0; off < (uintptr_t)len; off += 4099)
        for (int64_t bytes : {(int64_t)0, (int64_t)1, (int64_t)4096, len, len + 1}) {
            const uintptr_t k = kernel_address(in_view(off, card), bytes);
            CHECK(k == 0 || (k == card + off && bytes <= len - (int64_t)off));
            CHECK(k < view || k >= view + (uintptr_t)len);
        }
    /* A view the cards reach at its host address (Linux, or a driver that maps it so) is itself. */
    CHECK_EQ(kernel_address(in_view(0x40, view), 64), view + 0x40);

    /* One address for the host and the cards: device memory and hipHostMalloc pins, as before. */
    for (CopyMem m : {CopyMem::Device, CopyMem::Pinned, CopyMem::HipDevice})
        CHECK_EQ(kernel_address(CopyEnd{m, 0x7000, -1, 0, 0}, 1 << 20), (uintptr_t)0x7000);
    /* Pageable and unknown memory never had a kernel address. */
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::Pageable, 0x7000, 64, 0, 0}, 64), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::Unknown, 0x7000, -1, 0, 0x7000}, 64), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{}, 0), (uintptr_t)0);
    /* Host memory someone else registered: only where HIP gives the same address for the cards. */
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::HipHost, 0x7000, -1, 0, 0x7000}, 64), (uintptr_t)0x7000);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::HipHost, 0x7000, -1, 0, 0x9000}, 64), (uintptr_t)0);
    CHECK_EQ(kernel_address(CopyEnd{CopyMem::HipHost, 0x7000, -1, 0, 0}, 64), (uintptr_t)0);
    static_assert(kernel_address(CopyEnd{CopyMem::View, 0x209e1e60000ull, 4096, 0x209e1e60000ull, 0}, 64) == 0);
}

TEST(copy_extent_checks_cover_interior_offsets_and_pitched_rows) {
    char buf[128]{};
    using brl::brt::copy_span;
    CHECK(copy_span(buf + 16, 112, 48, 64));
    CHECK(!copy_span(buf + 16, 112, 48, 65));
    CHECK(!copy_span(buf, -1, INT64_MAX, 1));
    CHECK(copy_span(nullptr, -1, 0, 0));
    CHECK(!copy_span(nullptr, -1, 0, 4));
    int64_t bytes = 0;
    CHECK(brl::brt::pitched_span(64, 32, 2, bytes));
    CHECK_EQ(bytes, 96);
    CHECK(brl::brt::pitched_span(INT64_MAX, 8, 1, bytes));
    CHECK_EQ(bytes, 8);
    CHECK(!brl::brt::pitched_span(INT64_MAX, 8, 2, bytes));
    CHECK(!brl::brt::pitched_span(16, 32, 2, bytes));
    CHECK(!brl::brt::pitched_span(0, 0, 1, bytes));
}

TEST(checkpoint_list_first_and_middle_failure_survive_cleanup) {
    for (int fail_at : {1, 2}) {
        FakeList fake;
        rad::device_set_error("old unrelated error");
        CheckpointCopy copy;
        CHECK(copy.detail().empty());
        REQUIRE_EQ(fake.run(fail_at), RAD_E_DEVICE);
        CHECK_EQ(fake.calls, fail_at);
        CHECK_EQ(fake.notes, fail_at - 1);
        CHECK_EQ(fake.total, fail_at == 1 ? 0 : 4);
        const std::string expected = std::string("hipMemcpyAsync: ") +
            (fail_at == 1 ? "segment=2/5 bytes=4 submitted=0" : "segment=4/5 bytes=12 submitted=1") +
            " HIP=719 hipErrorLaunchFailure: unspecified launch failure";
        // Exercise both a consuming reader and an overwrite before the first read.
        if (fail_at == 1) CHECK_EQ(std::string(rad_dev_last_error()), expected);
        rad::device_set_error("cleanup failed");
        CheckpointCopy::capture("later failure");
        CHECK_EQ(std::string(rad_dev_last_error()), std::string("cleanup failed"));
        CHECK_EQ(copy.detail(), expected);
    }
}

TEST(checkpoint_list_712_entries_reach_the_last_submission) {
    char src{}, dst{};
    std::vector<RadCopySeg> list(712, RadCopySeg{&src, &dst, 1});
    int calls = 0, notes = 0;
    int64_t total = 0;
    CheckpointCopy copy;
    const int status = brl::brt::copy_list(list.data(), (int)list.size(),
        [](const void*, int64_t) { return true; },
        [&](const RadCopySeg&) { return ++calls == 712 ? 2 : 0; },
        [](int rc, int position, int n, int64_t bytes, int submitted) {
            brl::brt::copy_list_error(position, n, bytes, submitted, rc,
                                      "hipErrorOutOfMemory", "out of memory");
            return RAD_E_NOMEM;
        },
        [&](const RadCopySeg&) { ++notes; }, total);
    CHECK_EQ(status, RAD_E_NOMEM);
    CHECK_EQ(calls, 712);
    CHECK_EQ(notes, 711);
    CHECK_EQ(total, 711);
    CHECK(copy.detail().find("segment=712/712 bytes=1 submitted=711 HIP=2 ") != std::string::npos);
    CHECK_EQ(std::string(rad_dev_last_error()), copy.detail());
}

TEST(checkpoint_list_validates_all_segments_before_submission) {
    for (int mode : {0, 1, 2, 3}) {
        FakeList fake;
        if (mode == 0) fake.segs[4].src = nullptr;
        if (mode == 1) fake.segs[4].bytes = -1;
        if (mode == 2) fake.unbacked = fake.segs[4].dst;
        if (mode == 3) fake.segs[4].bytes = INT64_MAX;
        CheckpointCopy copy;
        REQUIRE_EQ(fake.run(0), RAD_E_INVAL);
        CHECK_EQ(fake.calls, 0);
        CHECK_EQ(fake.notes, 0);
        CHECK_EQ(fake.total, 0);
        CHECK(copy.detail().find("segment=5/5") != std::string::npos);
        CHECK(copy.detail().find("submitted=0") != std::string::npos);
        CHECK(copy.detail().find("hipMemcpyAsync") == std::string::npos);
        CHECK_EQ(std::string(rad_dev_last_error()), copy.detail());
    }
}

TEST(checkpoint_list_success_has_no_stale_error) {
    CheckpointCopy outer;
    CheckpointCopy::capture("outer");
    {
        CheckpointCopy current;
        FakeList fake;
        REQUIRE_EQ(fake.run(0), RAD_OK);
        CHECK_EQ(fake.calls, 3);
        CHECK_EQ(fake.notes, 3);
        CHECK_EQ(fake.total, 32);
        CHECK(current.detail().empty());
    }
    CHECK_EQ(outer.detail(), std::string("outer"));
}
}  // namespace

RAD_TEST_MAIN()
