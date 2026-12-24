#pragma once
// Brilliance: the OpenMP defaults of a process that serves on GPUs.
//
// The CPU kernel libraries (libref, libavx) bring an OpenMP runtime into every serving process.
// Left alone, its idle workers spin (libomp keeps a worker busy for 200 ms after a parallel
// region before it sleeps), and every rank that calls a host kernel wakes a team as wide as the
// machine. A model whose inference runs on the cards calls those kernels for short host gathers
// between GPU steps, so the CPUs stay busy for nothing while the cards draw their peak.
//
// The defaults, for every model: workers wait passively, and with several ranks each rank's team
// is its part of the CPUs in the process affinity mask. The caller's own controls win, each
// independently: OMP_NUM_THREADS keeps the team, and any of OMP_WAIT_POLICY, KMP_BLOCKTIME and
// KMP_LIBRARY keeps the wait. One rank keeps the runtime's team (libavx sizes its own to the
// physical cores when OMP_NUM_THREADS is unset).
//
// Two callers: the process-per-card supervisor writes them into each rank process's environment
// (core/ppc/supervise.cpp), and a server that runs every rank in one process sets them in its own
// before a kernel library can start the runtime (core/main.cpp). A CPU-only server computes on
// those teams and gets neither.
#include <algorithm>
#include <string>

namespace brl {

struct GpuCpuDefaults {
    bool passive = false;   // set OMP_WAIT_POLICY=PASSIVE
    int  team = 0;          // above 0: set OMP_NUM_THREADS to it
};

// has_wait: the caller set OMP_WAIT_POLICY, KMP_BLOCKTIME or KMP_LIBRARY. has_team: the caller set
// OMP_NUM_THREADS. cpus: the CPUs this process may run on. ranks: the GPU ranks that share them.
inline GpuCpuDefaults gpu_cpu_defaults(bool has_wait, bool has_team, int cpus, int ranks) {
    GpuCpuDefaults d;
    d.passive = !has_wait;
    if (!has_team && ranks > 1) d.team = std::max(1, cpus / ranks);
    return d;
}

// What a log line says of the result: the team, then the wait.
inline std::string gpu_cpu_team_said(const GpuCpuDefaults& d, bool has_team) {
    return d.team > 0 ? std::to_string(d.team) : has_team ? "inherited" : "the runtime's";
}
inline const char* gpu_cpu_wait_said(const GpuCpuDefaults& d) {
    return d.passive ? "PASSIVE" : "inherited";
}

}  // namespace brl

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bit>
#include <cstdlib>

namespace brl {

// The defaults for this process, which runs `ranks` GPU ranks itself. Call it before any kernel
// library is loaded: the OpenMP runtime reads its environment once, when it starts.
inline GpuCpuDefaults apply_gpu_cpu_defaults(int ranks, bool* had_team = nullptr) {
    auto set = [](const char* v) { return v && *v; };
    const bool has_team = set(std::getenv("OMP_NUM_THREADS"));
    DWORD_PTR allowed = 0, system = 0;
    const int cpus = GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed
        ? std::popcount(allowed) : 1;
    GpuCpuDefaults d = gpu_cpu_defaults(
        set(std::getenv("OMP_WAIT_POLICY")) || set(std::getenv("KMP_BLOCKTIME")) ||
            set(std::getenv("KMP_LIBRARY")),
        has_team, cpus, ranks);
    if (d.passive && _putenv_s("OMP_WAIT_POLICY", "PASSIVE") != 0) d.passive = false;
    if (d.team > 0 && _putenv_s("OMP_NUM_THREADS", std::to_string(d.team).c_str()) != 0) d.team = 0;
    if (had_team) *had_team = has_team;
    return d;
}

}  // namespace brl
#endif
