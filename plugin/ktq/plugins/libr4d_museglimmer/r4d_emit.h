// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_emit.h -- typed HIP kernel launch wrapper for libr4d_museglimmer. */
#ifndef R4D_MUSEGLIMMER_EMIT_H
#define R4D_MUSEGLIMMER_EMIT_H

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <tuple>
#include <type_traits>

#include "r4d_args.h"
#include "rad_abi.h"

template <class... P, class... A>
inline int r4d_emit(RadStream stream, void (*kernel)(P...), dim3 grid, dim3 block,
                    uint32_t shared_bytes, const A&... args) {
    static_assert(sizeof...(P) == sizeof...(A),
                  "kernel argument list must match kernel parameter list");
    static_assert((std::is_trivially_copyable_v<P> && ...),
                  "kernel parameter types must be trivially copyable");
    const void* func = (const void*)kernel;
    using Tuple = std::tuple<P...>;
    alignas(Tuple) unsigned char raw[sizeof(Tuple) > 0 ? sizeof(Tuple) : 1] = {};
    Tuple& vals = *(new (raw) Tuple(static_cast<P>(args)...));
    void* params[sizeof...(P) + 1];
    std::apply(
        [&](P&... v) {
            int i = 0;
            ((params[i++] = (void*)&v), ...);
        },
        vals);
    params[sizeof...(P)] = nullptr;

    if (r4d_trace_on()) {
        static constexpr size_t kSize[] = { sizeof(P)..., 0 };
        char line[1024];
        int o = std::snprintf(line, sizeof line,
                              "[r4d_museglimmer] emit %p grid=%ux%ux%u block=%ux%ux%u lds=%u np=%u",
                              func, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                              shared_bytes, (unsigned)sizeof...(P));
        for (size_t k = 0; k < sizeof...(P) && o > 0 && o < (int)sizeof line - 32; ++k) {
            unsigned long long v = 0;
            std::memcpy(&v, params[k], kSize[k] > 8 ? 8 : kSize[k]);
            o += std::snprintf(line + o, sizeof line - (size_t)o, " %u:%llx",
                               (unsigned)kSize[k], v);
        }
        std::fprintf(stderr, "%s\n", line);
        std::fflush(stderr);
    }

    const int rc = hipLaunchKernel(func, grid, block, params, shared_bytes,
                                   (hipStream_t)stream) == hipSuccess
                       ? RAD_OK
                       : RAD_E_DEVICE;
    if (r4d_trace_on()) {
        std::fprintf(stderr, "[r4d_museglimmer] ret %p %d\n", func, rc);
        std::fflush(stderr);
    }
    return rc;
}

#ifndef R4D_EMIT
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) \
    r4d_emit((stream), (kernel), (grid), (block), (uint32_t)(lds), __VA_ARGS__)
#endif

#endif /* R4D_MUSEGLIMMER_EMIT_H */
