// Brilliance: the PPC abort protocol shared by KTQ's collective kernels and host tests.
#pragma once

namespace ktq_ar {
constexpr unsigned gate = 0x7fffffffu;

// open_gates fills the entire flag allocation. A sequence or checksum may legally equal
// gate, so confirm it with a word that normal traffic never writes. TP2 reserves 64 bytes
// after the three flag arrays. Only word zero there is used for link wake. With N ranks
// each rank's own entry in its incoming flag array is unused (only peers publish).
#if defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
bool aborted(const unsigned* marker) {
#if defined(_WIN32) && defined(__HIP_DEVICE_COMPILE__)
    return __hip_atomic_load(marker, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == gate;
#elif defined(_WIN32)
    return *marker == gate;
#else
    (void)marker;
    return false;
#endif
}

#if defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
bool waiting(unsigned flag, unsigned seq, const unsigned* marker) {
    return (int)(flag - seq) < 0 && !(flag == gate && aborted(marker));
}

// A timeout alone cannot authorize a reduction on unverified data. Match libr4d on
// Windows (rocm-systems#12572). Keep polling for a peer or explicit job abort.
#if defined(__HIPCC__)
__device__ __forceinline__ void deadline() {
#if !defined(_WIN32)
    __builtin_trap();
#endif
}
#endif
}  // namespace ktq_ar
