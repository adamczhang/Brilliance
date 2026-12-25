#pragma once

#include <cstdint>

namespace rad {

/* Loader transients and system slack counted beside the pools and the store.
 * Upstream's 8 GiB figure targets 1T multi-card DeepSeek-V4.1 (4 GiB relayout + 1 GiB sweep).
 * On single-card 32 GB Windows hosts serving Qwen4-35B-A3B, measured loader peak is ~0.60 GiB
 * and steady-state misc overhead is ~0.33 GiB; 2 GiB keeps >3x headroom while preserving the
 * 6 GiB kDefaultHostFloor and unlocking zero-disk-spill non-coherent host pools. */
#ifndef RAD_HOST_MISC_ALLOWANCE_GIB
#define RAD_HOST_MISC_ALLOWANCE_GIB 2
#endif
constexpr int64_t kHostMiscAllowance = (int64_t)RAD_HOST_MISC_ALLOWANCE_GIB << 30;

namespace hb {

constexpr int64_t kDefaultHostFloor = (int64_t)6 << 30;

struct Policy {
    int64_t pin_margin = int64_t{2} << 30;
    int64_t staging_reserve = int64_t{1} << 30;
    int64_t floor = kDefaultHostFloor;
    int64_t phys_reserve = int64_t{1} << 30;
    int64_t fleet_floor = int64_t{8} << 30;
};

}
}
