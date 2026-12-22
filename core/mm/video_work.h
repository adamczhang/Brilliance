/* video_work.h -- Brilliance: how much of a video a request may make the server read and decode.
 *
 * The frames a model keeps are spread over the whole stream, so reaching the last one decodes
 * everything before it: a small file of many hours costs hours of frames for the few hundred kept.
 * The container's header says how long that is, and may be absent or wrong. So the work is refused
 * up front when the header (or the packet count that stands in for it) already says it is too much,
 * and counted as it is done, which holds whatever the header said.
 *
 * Nothing here knows libavformat: decode_video drives these from its demux and decode loop, and a
 * test drives them from a counted fake decoder. */
#pragma once
#include "mm/media.h"
#include "mm/media_budget.h"
#include "rad_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {
namespace mm {

struct VideoLimits {
    /* Frames decoded: two hours at 30 a second. */
    int64_t frames = 216000;
    /* Pixels decoded, all frames together: about 90 minutes of 1080p, or 23 of 4K, at 24 a second. */
    int64_t pixels = (int64_t)1 << 38;
    /* Packets read, every stream's: a soundtrack has several a video frame. */
    int64_t packets = 16 * (int64_t)216000;
    /* RGB kept for the sampled frames. */
    int64_t rgb_bytes = (int64_t)2 << 30;
};

/* The work done on one video, across its counting pass and its decode. Each step returns RAD_OK,
 * RAD_E_INVAL past a limit or RAD_E_CANCELLED once the client has left. */
class VideoWork {
public:
    explicit VideoWork(const VideoLimits& l = VideoLimits{}) : l_(l) {}
    const VideoLimits& limits() const { return l_; }

    /* Before a decode that must reach frame `last` of a w x h stream. */
    int plan(int64_t last, int64_t w, int64_t h, std::string* why) const {
        const int64_t n = media_sum(last, 1);
        if (n <= l_.frames && media_bytes(n, w, h) <= l_.pixels) return RAD_OK;
        *why = "reaching the last sampled frame decodes " + std::to_string(n) + " frames of " +
               std::to_string(w) + "x" + std::to_string(h) + ", " + over();
        return RAD_E_INVAL;
    }
    /* Each frame a counting pass finds. */
    int counted(int64_t n, std::string* why) const {
        if (n <= l_.frames) return RAD_OK;
        *why = "the video holds more frames than the server reads, " + over();
        return RAD_E_INVAL;
    }
    /* Each packet read, whatever its stream. */
    int packet(std::string* why) {
        if (++packets_ > l_.packets) {
            *why = "the media holds more packets than the server reads (" +
                   std::to_string(l_.packets) + ")";
            return RAD_E_INVAL;
        }
        return alive(why);
    }
    /* Each frame decoded, kept or not, at its own size. */
    int frame(int64_t w, int64_t h, std::string* why) {
        ++frames_;
        pixels_ = media_sum(pixels_, media_bytes(w, h));
        if (frames_ > l_.frames || pixels_ > l_.pixels) {
            *why = "decoding the video took " + std::to_string(frames_) + " frames without reaching "
                   "its last sampled one, " + over();
            return RAD_E_INVAL;
        }
        return alive(why);
    }
    int64_t frames() const { return frames_; }
    int64_t packets() const { return packets_; }

private:
    std::string over() const {
        return "over the server's limit of " + std::to_string(l_.frames) + " frames and " +
               std::to_string(l_.pixels / 1000000) +
               " megapixels a video; send a shorter, smaller or lower-rate clip";
    }
    /* The client's socket is looked at once in a while, not at every step. */
    int alive(std::string* why) {
        if (steps_++ % 16 != 0 || !MediaCancelScope::cancelled()) return RAD_OK;
        *why = kMediaCancelled;
        return RAD_E_CANCELLED;
    }

    VideoLimits l_;
    int64_t     frames_ = 0, pixels_ = 0, packets_ = 0;
    uint64_t    steps_ = 0;
};

/* Fills a Video's `frames` from decoded frames handed over in presentation order. Only the frames
 * `index` names are converted and kept. */
class FrameSampler {
public:
    /* `v->index` is set, ascending; `v->frames` is sized here. */
    FrameSampler(Video* v, int64_t rgb_limit) : v_(v), rgb_limit_(rgb_limit) {
        v_->frames.assign(v_->index.size(), Frame{});
    }

    /* Frame `i` of the stream, w x h. `convert(Frame*, why)` makes its RGB and is called only when
     * the frame is kept. 1 once every index is filled and the decode can stop, 0 to go on. */
    template <class Convert>
    int take(int64_t i, int64_t w, int64_t h, Convert&& convert, std::string* why) {
        const int64_t bytes = media_bytes(w, h, 3);
        const size_t first = next_;
        while (next_ < v_->index.size() && v_->index[next_] == i) {
            if (const int r = room(bytes, why); r < 0) return r;
            /* A frame may be sampled twice; each slot naming it takes a copy. */
            if (next_ == first) {
                const int c = convert(&v_->frames[next_], why);
                if (c < 0) return c;
            } else {
                v_->frames[next_] = v_->frames[next_ - 1];
            }
            kept_ += bytes;
            last_ = (int64_t)next_;
            ++next_;
        }
        return next_ >= v_->index.size() ? 1 : 0;
    }

    /* After the stream's end. A stream shorter than its header leaves the last sampled indices
     * unreached: they take the last kept frame, as a reader that clamps an index past the end
     * would. */
    int finish(std::string* why) {
        if (last_ < 0) { *why = "the video decoded to no frame"; return RAD_E_INVAL; }
        const Frame& tail = v_->frames[(size_t)last_];
        for (; next_ < v_->index.size(); ++next_) {
            if (const int r = room((int64_t)tail.rgb.size(), why); r < 0) return r;
            v_->frames[next_] = tail;
            kept_ += (int64_t)tail.rgb.size();
        }
        return RAD_OK;
    }

private:
    int room(int64_t bytes, std::string* why) const {
        if (bytes <= rgb_limit_ - kept_) return RAD_OK;
        *why = "decoded video frames exceed the server's " + std::to_string(rgb_limit_ >> 20) +
               " MiB memory limit";
        return RAD_E_INVAL;
    }

    Video*  v_;
    int64_t rgb_limit_;
    int64_t kept_ = 0;
    size_t  next_ = 0;
    int64_t last_ = -1;
};

}  /* namespace mm */
}  /* namespace rad */
