#pragma once

#include <atomic>
#include <cstdint>
#include <shared_mutex>
#include <vector>

namespace rad {
struct Plugin;

namespace transport {
using TextFn = int (*)(char*, int);
using CountFn = int (*)(long long*, int);
using CaptureFn = void (*)(const long long*, const char* const*, int);
using GateFn = int (*)();
using TrafficFn = int (*)(int, long long*, int, long long*, int, long long*);
using DefaultFn = int (*)(long long, int, long long, long long);

struct Hooks {
    uint64_t generation = 0;
    TrafficFn traffic = nullptr;
    std::vector<DefaultFn> defaults;
    GateFn open_gates = nullptr;
    /* Kernel plugins with collectives of their own that wait for other processes export
     * rad_ppc_open_gates; the job's abort calls each beside libr4d's. */
    std::vector<GateFn> plugin_gates;
    GateFn abort_ref = nullptr;
    CountFn counters = nullptr;
    CountFn ranges = nullptr;
    CaptureFn capture = nullptr;
    TextFn dump = nullptr;
};

void bind(const std::vector<Plugin>& plugins);
void retire(const std::vector<Plugin>& plugins);

class View {
    std::shared_lock<std::shared_mutex> guard_;
public:
    View();
    const Hooks* operator->() const;
};

inline std::atomic<TextFn> fault_poll{nullptr};
static_assert(std::atomic<TextFn>::is_always_lock_free);
inline int poll(char* buf, int cap) {
    const auto fn = fault_poll.load(std::memory_order_acquire);
    return fn ? fn(buf, cap) : 0;
}
}
}
