// Windows copy-list submission. The host tests use the same walk with a fake submitter.
#pragma once

#include "device/device.h"
#include <cstdio>
#include <string>

namespace brl::brt {

// The device error slot is cleared by reading and can change during cleanup.
// Capture only errors raised inside this rank's synchronous list call path.
// The pointer never goes on the stream or across a plugin boundary.
class CheckpointCopy {
    inline static thread_local CheckpointCopy* current_ = nullptr;
    CheckpointCopy* previous_ = current_;
    std::string first_;

public:
    CheckpointCopy() { current_ = this; }
    ~CheckpointCopy() { current_ = previous_; }
    CheckpointCopy(const CheckpointCopy&) = delete;
    CheckpointCopy& operator=(const CheckpointCopy&) = delete;

    static void capture(const char* detail) {
        if (current_ && current_->first_.empty()) current_->first_ = detail;
    }
    const std::string& detail() const { return first_; }
};

// Validate the entire list before submitting. Position is one-based in the original
// list. Only successful nonempty submissions count, regardless of completion.
template<class Backed, class Submit, class Failed, class Note>
int copy_list(const RadCopySeg* segs, int n, Backed backed, Submit submit, Failed failed,
              Note note, int64_t& total) {
    total = 0;
    auto invalid = [&](int i, const char* reason) {
        char detail[192];
        std::snprintf(detail, sizeof detail,
                      "rad_memcpy_list_async: segment=%d/%d bytes=%lld submitted=0: %s",
                      i + 1, n, (long long)segs[i].bytes, reason);
        CheckpointCopy::capture(detail);
        rad::device_set_error("%s", detail);
        return RAD_E_INVAL;
    };
    int64_t remaining = INT64_MAX;
    for (int i = 0; i < n; ++i) {
        const auto& g = segs[i];
        if (g.bytes > remaining) return invalid(i, "total size overflow");
        if (g.bytes < 0) return invalid(i, "negative size");
        remaining -= g.bytes;
        if (g.bytes && (!g.src || !g.dst)) return invalid(i, "null address");
    }
    for (int i = 0; i < n; ++i) {
        const auto& g = segs[i];
        if (!g.bytes) continue;
        if (!backed(g.dst, g.bytes)) return invalid(i, "destination not backed");
        if (!backed(g.src, g.bytes)) return invalid(i, "source not backed");
    }
    int submitted = 0;
    for (int i = 0; i < n; ++i) {
        const auto& g = segs[i];
        if (!g.bytes) continue;
        const auto rc = submit(g);
        if (rc != 0) return failed(rc, i + 1, n, g.bytes, submitted);
        ++submitted;
        note(g);
        total += g.bytes;
    }
    return RAD_OK;
}

inline void copy_list_error(int position, int n, int64_t bytes, int submitted,
                            int code, const char* name, const char* description) {
    char detail[1024];
    std::snprintf(detail, sizeof detail,
                  "hipMemcpyAsync: segment=%d/%d bytes=%lld submitted=%d HIP=%d %s: %s",
                  position, n, (long long)bytes, submitted, code,
                  name ? name : "unknown", description ? description : "unknown");
    CheckpointCopy::capture(detail);
    rad::device_set_error("%s", detail);
}

}  // namespace brl::brt
