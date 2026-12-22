// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_gfx12_occupancy.h -- Workaround for ROCm CLR gfx1201 177..184-VGPR occupancy query bug.
 *
 * On RDNA 4 (gfx12xx, wave32), the hardware VGPR allocation granule is 24 VGPRs (169..192 VGPRs
 * all allocate 192 VGPRs -> 1536 / 192 = 8 waves/SIMD). ROCm CLR (libamdhip64.so.7) has a
 * non-monotonic bug for kernels using 177..184 VGPRs (ref exllamav3#802), reporting 7 waves/SIMD
 * instead of 8 waves/SIMD in hipOccupancyMaxActiveBlocksPerMultiprocessor.
 *
 * When a kernel on gfx12xx uses 177..184 VGPRs, zero scratch, and <= 32 KiB total LDS, and
 * hipOccupancyMaxActiveBlocksPerMultiprocessor returned the exact 7-waves/SIMD value, this helper
 * restores the true 8-waves/SIMD block count bounded by LDS and the 16-WG hardware cap.
 */
#ifndef R4D_NEMOCHONK_GFX12_OCCUPANCY_H
#define R4D_NEMOCHONK_GFX12_OCCUPANCY_H

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstring>

static inline int r4d_gfx12_repair_occ_math(int occ_blocks, int num_regs, size_t lds_bytes,
                                            size_t local_bytes, int block_threads,
                                            int max_thr_per_mp, int max_lds_per_mp) {
    if (occ_blocks <= 0 || block_threads <= 0 || local_bytes != 0) return occ_blocks;
    if (num_regs < 177 || num_regs > 184) return occ_blocks;
    const size_t lds_aligned = (lds_bytes + 255u) & ~size_t(255u);
    if (lds_aligned > 32768u || max_lds_per_mp <= 0) return occ_blocks;
    const int max_waves_mp  = max_thr_per_mp / 32;
    const int simds_per_mp  = max_waves_mp / 16;
    const int waves_per_blk = (block_threads + 31) / 32;
    if (simds_per_mp <= 0 || waves_per_blk <= 0) return occ_blocks;
    const int buggy_blks = (7 * simds_per_mp) / waves_per_blk;
    const int true_blks  = (8 * simds_per_mp) / waves_per_blk;
    const int lds_blks   = lds_aligned > 0 ? (int)((size_t)max_lds_per_mp / lds_aligned) : 16;
    const int safe_true  = std::min(true_blks, std::min(lds_blks, 16));
    if (occ_blocks == buggy_blks && safe_true > occ_blocks) return safe_true;
    return occ_blocks;
}

template <class KernelFn>
static inline hipError_t r4d_gfx12_occupancy_max_blocks(int* num_blocks, KernelFn fn,
                                                        int block_size, size_t dyn_smem) {
    if (!num_blocks) return hipErrorInvalidValue;
    const hipError_t rc =
        hipOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, fn, block_size, dyn_smem);
    if (rc != hipSuccess || *num_blocks <= 0) return rc;

    int dev = 0, max_thr = 0, max_lds = 0;
    hipDeviceProp_t prop{};
    hipFuncAttributes attr{};
    if (hipGetDevice(&dev) == hipSuccess &&
        hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 &&
        hipDeviceGetAttribute(&max_thr, hipDeviceAttributeMaxThreadsPerMultiProcessor, dev) == hipSuccess &&
        hipDeviceGetAttribute(&max_lds, hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, dev) == hipSuccess &&
        hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn)) == hipSuccess) {
        *num_blocks = r4d_gfx12_repair_occ_math(
            *num_blocks, attr.numRegs, attr.sharedSizeBytes + dyn_smem,
            attr.localSizeBytes, block_size, max_thr, max_lds);
    } else {
        (void)hipGetLastError();
    }
    return hipSuccess;
}

#endif /* R4D_NEMOCHONK_GFX12_OCCUPANCY_H */
