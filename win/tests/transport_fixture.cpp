#include "rad_abi_layout.h"

extern "C" {
uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info{RAD_PLUGIN_KERNEL, FIXTURE_NAME, "1", "transport fixture", "host"};
    return &info;
}
int rad_kernel_schema_count() { return 0; }
const RadOpSchema* rad_kernel_schema_at(int) { return nullptr; }
int rad_kernel_count() { return 0; }
#if FIXTURE_ID != 0
const RadKernelInfo* rad_kernel_at(int) { return nullptr; }
#endif
#if FIXTURE_ID == 4
int ref_collective_abort() { return FIXTURE_ID; }
#else
int r4d_ar_fault_poll(char*, int) { return FIXTURE_ID; }
#if FIXTURE_ID != 2
int r4d_ar_traffic_rank(int, long long*, int, long long*, int, long long*) { return FIXTURE_ID; }
int r4d_win_mailbox_default(long long, int, long long, long long) { return FIXTURE_ID; }
int r4d_ar_open_gates() { return FIXTURE_ID; }
int rad_ppc_open_gates() { return 10 + FIXTURE_ID; }
int r4d_ar_mailbox_counters(long long*, int) { return FIXTURE_ID; }
int r4d_win_mailbox_ranges(long long*, int) { return FIXTURE_ID; }
void r4d_win_capture_ranges(const long long*, const char* const*, int) {}
int r4d_win_mailbox_dump(char*, int) { return FIXTURE_ID; }
#endif
#endif
}
