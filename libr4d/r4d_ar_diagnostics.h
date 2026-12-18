// Optional Windows checked-exchange telemetry. The original control line and
// public counters stay in place. The extension is private to the writing rank.
#pragma once
#if defined(__HIP__)
#define R4D_DIAG_HD __host__ __device__
#else
#define R4D_DIAG_HD
#endif

namespace r4d_diag {
constexpr unsigned enable_word = 15;
constexpr unsigned enabled = 0x44494147u;
enum Field : unsigned {
    exchanges, flag_present, flag_absent, ack_both_present, ack_flag_absent,
    ack_value_absent, ack_both_absent, fields
};
R4D_DIAG_HD constexpr unsigned operations(unsigned world) {
    return world == 2 ? 7u : world == 4 ? 9u : 0u;
}
R4D_DIAG_HD constexpr unsigned first(unsigned world) { return world == 2 ? 1u : 16u; }
R4D_DIAG_HD constexpr unsigned words(unsigned world, unsigned blocks) {
    return operations(world) * blocks * fields * 2u;
}
R4D_DIAG_HD constexpr unsigned offset(unsigned world, unsigned blocks, unsigned op, unsigned b) {
    return ((op - first(world)) * blocks + b) * fields * 2u;
}
// Compare the outgoing words at their destination before rewriting either.
// While waiting for a flag we haven't necessarily sent an ACK.
R4D_DIAG_HD constexpr Field reason(bool waiting_ack, bool flag_ok, bool ack_ok) {
    if (!waiting_ack) return flag_ok ? flag_present : flag_absent;
    if (flag_ok) return ack_ok ? ack_both_present : ack_value_absent;
    return ack_ok ? ack_flag_absent : ack_both_absent;
}

struct Totals {
    unsigned long long n[fields]{};
    void add(const volatile unsigned* block) {
        for (unsigned i = 0; i < fields; ++i)
            n[i] += block[2*i] | ((unsigned long long)block[2*i+1] << 32);
    }
    unsigned long long flag_wait() const { return n[flag_present] + n[flag_absent]; }
    unsigned long long ack_wait() const {
        return n[ack_both_present] + n[ack_flag_absent] + n[ack_value_absent] + n[ack_both_absent];
    }
    double per_million() const {
        return n[exchanges] ? (flag_wait() + ack_wait()) * 1e6 / n[exchanges] : 0.0;
    }
};

inline void clear(volatile unsigned* data, unsigned world, unsigned blocks) {
    for (unsigned i = 0; i < words(world, blocks); ++i) data[i] = 0;
}
} // namespace r4d_diag
#undef R4D_DIAG_HD
