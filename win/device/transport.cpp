#include "transport.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"

#include <cstring>
#include <mutex>
#include <windows.h>

namespace rad::transport {
namespace {
struct State {
    std::shared_mutex mutex;
    const std::vector<Plugin>* owner = nullptr;
    uint64_t next_generation = 1;
    Hooks hooks;
};

State& state() {
    static auto* const instance = new State;
    return *instance;
}

template<class Fn>
Fn optional(const Plugin& plugin, const char* name) {
    return reinterpret_cast<Fn>(GetProcAddress(static_cast<HMODULE>(plugin.handle), name));
}
}

View::View() : guard_(state().mutex) {}
const Hooks* View::operator->() const { return &state().hooks; }

void bind(const std::vector<Plugin>& plugins) {
    Hooks hooks;
    TextFn poll_fn = nullptr;
    for (const auto& plugin : plugins) {
        if (!plugin.handle) continue;
        if (!hooks.traffic) hooks.traffic = optional<TrafficFn>(plugin, "r4d_ar_traffic_rank");
        if (plugin.kind != RAD_PLUGIN_KERNEL) continue;
        if (auto fn = optional<DefaultFn>(plugin, "r4d_win_mailbox_default")) hooks.defaults.push_back(fn);
        if (auto fn = optional<GateFn>(plugin, "rad_ppc_open_gates")) hooks.plugin_gates.push_back(fn);
        const auto* file = plugin.path.c_str() + (plugin.path.find_last_of("/\\") + 1);
        if (_stricmp(file, "libr4d.dll") == 0) {
            poll_fn = optional<TextFn>(plugin, "r4d_ar_fault_poll");
            hooks.counters = optional<CountFn>(plugin, "r4d_ar_mailbox_counters");
            hooks.ranges = optional<CountFn>(plugin, "r4d_win_mailbox_ranges");
            hooks.capture = optional<CaptureFn>(plugin, "r4d_win_capture_ranges");
            hooks.dump = optional<TextFn>(plugin, "r4d_win_mailbox_dump");
            hooks.open_gates = optional<GateFn>(plugin, "r4d_ar_open_gates");
        } else if (_stricmp(file, "libref.dll") == 0) {
            hooks.abort_ref = optional<GateFn>(plugin, "ref_collective_abort");
        }
    }
    auto& active = state();
    std::unique_lock guard(active.mutex);
    hooks.generation = active.next_generation++;
    active.owner = &plugins;
    active.hooks = std::move(hooks);
    fault_poll.store(poll_fn, std::memory_order_release);
}

void retire(const std::vector<Plugin>& plugins) {
    if (plugins.empty()) return;
    auto& active = state();
    std::unique_lock guard(active.mutex);
    if (active.owner != &plugins) return;
    fault_poll.store(nullptr, std::memory_order_release);
    Ctx::set_traffic_source(nullptr);
    active.owner = nullptr;
    active.hooks = {};
}
}
