// Same walk and error slot as the Windows backend, without loading HIP.
#include "rad_test.h"
#include "brt/copy_list.h"
#include "../device/stream_card_scope.h"
#include "../device/submit_event.h"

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

/* Finding #4 (2026-12-24): submit_event.h keeps one marker event per stream card, records on the
 * stream's own card's event, destroys events at process stop while HIP is still loaded, and makes
 * no HIP call after stop. */
struct FakeSubmitState {
    bool halted = false;
    int stream_card[4] = {0, 1, 0, 1};
    int create_rc = 0, record_rc = 0;
    int stream_calls = 0, creates = 0, records = 0, destroys = 0;
    int created_card[8]{};
    int recorded_card[8]{};
    void* recorded_ev[8]{};
    void* destroyed[8]{};
};
template<int Tag>
struct FakeSubmitApi {
    inline static FakeSubmitState st;
    static void reset() { st = FakeSubmitState{}; }
    static void* stream(int i) { return (void*)(uintptr_t)(0x1000 + i * 16); }
    static int stream_index(void* s) { return (int)(((uintptr_t)s - 0x1000) / 16); }
    static bool halted() { return st.halted; }
    static int stream_device(void* s, int* card) {
        ++st.stream_calls;
        const int i = stream_index(s);
        if (i < 0 || i >= 4) return -1;
        *card = st.stream_card[i];
        return 0;
    }
    static int create_on(int card, void** out) {
        ++st.creates;
        if (st.create_rc != 0) return st.create_rc;
        if (st.creates <= 8) st.created_card[st.creates - 1] = card;
        *out = (void*)(uintptr_t)(0x2000 + st.creates * 16);
        return 0;
    }
    static int record(void* ev, void* s) {
        ++st.records;
        if (st.record_rc != 0) return st.record_rc;
        if (st.records <= 8) {
            st.recorded_ev[st.records - 1] = ev;
            const int i = stream_index(s);
            st.recorded_card[st.records - 1] = (i >= 0 && i < 4) ? st.stream_card[i] : -1;
        }
        return 0;
    }
    static void destroy(void* ev) {
        ++st.destroys;
        if (st.destroys <= 8) st.destroyed[st.destroys - 1] = ev;
    }
};

TEST(submit_event_uses_each_streams_own_card_event) {
    using Api = FakeSubmitApi<1>;
    Api::reset();
    rad::ThreadSubmitEvents<Api> events;
    CHECK(events.submit(Api::stream(0)));
    CHECK(events.submit(Api::stream(1)));
    CHECK(events.submit(Api::stream(2)));
    CHECK(events.submit(Api::stream(0)));
    CHECK_EQ(Api::st.stream_calls, 4);
    CHECK_EQ(Api::st.creates, 2);
    CHECK_EQ(Api::st.records, 4);
    CHECK_EQ(Api::st.created_card[0], 0);
    CHECK_EQ(Api::st.created_card[1], 1);
    /* Records 0, 2 and 3 are on card 0 and share its event; record 1 uses card 1's. */
    CHECK_EQ(Api::st.recorded_card[0], 0);
    CHECK_EQ(Api::st.recorded_card[1], 1);
    CHECK_EQ(Api::st.recorded_card[2], 0);
    CHECK_EQ(Api::st.recorded_card[3], 0);
    CHECK(Api::st.recorded_ev[0] != Api::st.recorded_ev[1]);
    CHECK_EQ(Api::st.recorded_ev[0], Api::st.recorded_ev[2]);
    CHECK_EQ(Api::st.recorded_ev[0], Api::st.recorded_ev[3]);
}

TEST(submit_event_shutdown_destroys_events_and_blocks_late_hip_calls) {
    using Api = FakeSubmitApi<2>;
    Api::reset();
    {
        rad::ThreadSubmitEvents<Api> events;
        CHECK(events.submit(Api::stream(0)));
        CHECK(events.submit(Api::stream(1)));
        CHECK_EQ(Api::st.creates, 2);
        /* Inside its own hook process_stop_requested() already reads true. */
        Api::st.halted = true;
        rad::SubmitRegistry<Api>::instance().shutdown();
        CHECK_EQ(Api::st.destroys, 2);
        const int stream_calls = Api::st.stream_calls, creates = Api::st.creates,
                  records = Api::st.records, destroys = Api::st.destroys;
        CHECK(!events.submit(Api::stream(0)));
        CHECK_EQ(Api::st.stream_calls, stream_calls);
        CHECK_EQ(Api::st.creates, creates);
        CHECK_EQ(Api::st.records, records);
        CHECK_EQ(Api::st.destroys, destroys);
        /* A second shutdown is idempotent. */
        rad::SubmitRegistry<Api>::instance().shutdown();
        CHECK_EQ(Api::st.destroys, destroys);
    }
    /* Thread exit after stop destroys nothing and calls no HIP. */
    CHECK_EQ(Api::st.destroys, 2);
    CHECK_EQ(Api::st.records, 2);
}

TEST(submit_event_thread_exit_destroys_only_while_hip_is_safe) {
    {
        using Api = FakeSubmitApi<3>;
        Api::reset();
        {
            rad::ThreadSubmitEvents<Api> events;
            CHECK(events.submit(Api::stream(0)));
        }
        CHECK_EQ(Api::st.creates, 1);
        CHECK_EQ(Api::st.destroys, 1);
    }
    {
        using Api = FakeSubmitApi<4>;
        Api::reset();
        {
            rad::ThreadSubmitEvents<Api> events;
            CHECK(events.submit(Api::stream(0)));
            Api::st.halted = true;
        }
        /* After stop begins, thread exit leaves HIP alone. */
        CHECK_EQ(Api::st.creates, 1);
        CHECK_EQ(Api::st.destroys, 0);
    }
}

TEST(submit_event_attach_refused_after_stop_and_failed_create_retried) {
    {
        using Api = FakeSubmitApi<5>;
        Api::reset();
        Api::st.halted = true;
        rad::ThreadSubmitEvents<Api> events;
        CHECK(!events.submit(Api::stream(0)));
        CHECK_EQ(Api::st.stream_calls, 0);
        CHECK_EQ(Api::st.creates, 0);
        CHECK_EQ(Api::st.records, 0);
        CHECK_EQ(Api::st.destroys, 0);
    }
    {
        using Api = FakeSubmitApi<6>;
        Api::reset();
        rad::ThreadSubmitEvents<Api> events;
        Api::st.create_rc = 5;
        CHECK(!events.submit(Api::stream(0)));
        CHECK_EQ(Api::st.creates, 1);
        CHECK_EQ(Api::st.records, 0);
        Api::st.create_rc = 0;
        CHECK(events.submit(Api::stream(0)));
        CHECK_EQ(Api::st.creates, 2);
        CHECK_EQ(Api::st.records, 1);
        CHECK_EQ(Api::st.destroys, 0);
    }
}
}  // namespace

RAD_TEST_MAIN()
