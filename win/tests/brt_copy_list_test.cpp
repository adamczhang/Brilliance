// Same walk and error slot as the Windows backend, without loading HIP.
#include "rad_test.h"
#include "brt/copy_list.h"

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
