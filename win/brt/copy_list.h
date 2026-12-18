// Windows copy-list submission. The host tests use the same walk with a fake submitter.
#pragma once

#include "device/device.h"
#include <cstdio>
#include <string>

namespace brl::brt {

// Bytes left from an interior pointer, or -1 for memory owned outside the
// allocation registry. External and elastic addresses have separate checks.
inline bool copy_span(const void* p, int64_t available, int64_t off, int64_t bytes) {
    if (off < 0 || bytes < 0 || bytes > INT64_MAX - off) return false;
    if (!bytes) return true;
    return p && (available < 0 || off + bytes <= available) &&
           static_cast<uintptr_t>(off + bytes) <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(p);
}

inline bool pitched_span(int64_t pitch, int64_t width, int64_t height, int64_t& extent) {
    if (width <= 0 || pitch < width || height <= 0 || height - 1 > (INT64_MAX - width) / pitch)
        return false;
    extent = (height - 1) * pitch + width;
    return true;
}

// Workgroups in a single launch are unordered. Partition a validated list
// into increasing, nonoverlapping destinations. Ordinary batch uploads stay
// in one launch. A rewrite runs later on the same stream as its predecessor.
template<class Launch>
int ordered_ranges(int64_t prefix, const RadCopyRange* ranges, int n, Launch launch) {
    int start = 0;
    int64_t end = prefix;
    for (int i = 0; i < n; ++i) {
        const auto& r = ranges[i];
        if (!r.bytes) continue;
        if (r.dst < end) {
            if (const int rc = launch(prefix, ranges + start, i - start); rc < 0) return rc;
            prefix = 0;
            start = i;
        }
        end = r.dst + r.bytes;
    }
    return launch(prefix, start ? ranges + start : ranges, n - start);
}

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
    static bool active() { return current_ != nullptr; }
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
        if (!copy_span(g.src, -1, 0, g.bytes) || !copy_span(g.dst, -1, 0, g.bytes))
            return invalid(i, "address overflow");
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
