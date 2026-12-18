// No HIP headers here so the failure paths can run with a host-only fake.
#pragma once

namespace rad {
template<class Api>
class StreamCardScope {
    int prev_ = -1;
    int status_ = 0;

    int restore() {
        if (prev_ < 0) return 0;
        const int saved = prev_;
        prev_ = -1;
        return Api::select(saved);
    }
public:
    explicit StreamCardScope(void* stream) {
        if (!stream) return;
        int card = -1, current = -1;
        status_ = Api::owner(stream, &card);
        if (!status_) status_ = Api::current(&current);
        if (!status_ && card != current) {
            status_ = Api::select(card);
            if (!status_) prev_ = current;
        }
        if (status_) (void)Api::last();
    }
    ~StreamCardScope() {
        if (restore()) (void)Api::last();
    }
    StreamCardScope(const StreamCardScope&) = delete;
    StreamCardScope& operator=(const StreamCardScope&) = delete;

    int status() const { return -status_; }

    // Save the launch result before hipSetDevice can change the error slot.
    // Callers expect zero on success and a negative code on failure.
    int finish() {
        const int launch = status_ ? status_ : Api::last();
        const int back = restore();
        if (back) (void)Api::last();
        return -(launch ? launch : back);
    }
};
}  // namespace rad
