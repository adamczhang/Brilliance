/* gpu_cpu_defaults_test.cpp -- Brilliance: the OpenMP defaults of a process that serves on GPUs.
 *
 * win/compat/include/brl_gpu_cpu_defaults.h decides, for every model, what the process-per-card
 * supervisor writes into a rank process's environment and what a one-process server sets in its
 * own: a passive wait, and with several ranks a team of the CPUs over the ranks. The rule is a pure
 * function, checked here on any host:
 *
 *   - nothing set: the wait is passive; one rank keeps the runtime's team, several share the CPUs;
 *   - the caller's team keeps the team and still gets the passive wait;
 *   - any wait control of the caller's keeps the wait and still gets the team;
 *   - more ranks than CPUs leaves one thread a rank, never none.
 *
 * On Windows it also sets them in this process and reads them back, then checks a second call
 * leaves the caller's values alone. */
#include "rad_test.h"
#include "../win/compat/include/brl_gpu_cpu_defaults.h"

#include <cstdlib>
#include <string>

TEST(gpu_ranks_share_the_cpus_and_wait_passively) {
    brl::GpuCpuDefaults d = brl::gpu_cpu_defaults(false, false, 32, 1);
    CHECK(d.passive);
    CHECK_EQ(d.team, 0);
    CHECK(brl::gpu_cpu_team_said(d, false) == "the runtime's");
    CHECK(std::string(brl::gpu_cpu_wait_said(d)) == "PASSIVE");

    d = brl::gpu_cpu_defaults(false, false, 32, 4);
    CHECK(d.passive);
    CHECK_EQ(d.team, 8);
    CHECK(brl::gpu_cpu_team_said(d, false) == "8");
    CHECK_EQ(brl::gpu_cpu_defaults(false, false, 32, 2).team, 16);
    CHECK_EQ(brl::gpu_cpu_defaults(false, false, 32, 3).team, 10);
    CHECK_EQ(brl::gpu_cpu_defaults(false, false, 2, 4).team, 1);   /* never none */
    CHECK_EQ(brl::gpu_cpu_defaults(false, false, 0, 4).team, 1);
}

TEST(the_callers_controls_win_each_alone) {
    brl::GpuCpuDefaults d = brl::gpu_cpu_defaults(false, true, 32, 4);
    CHECK(d.passive);
    CHECK_EQ(d.team, 0);
    CHECK(brl::gpu_cpu_team_said(d, true) == "inherited");

    d = brl::gpu_cpu_defaults(true, false, 32, 4);
    CHECK(!d.passive);
    CHECK_EQ(d.team, 8);
    CHECK(std::string(brl::gpu_cpu_wait_said(d)) == "inherited");

    d = brl::gpu_cpu_defaults(true, true, 32, 4);
    CHECK(!d.passive);
    CHECK_EQ(d.team, 0);
}

#if defined(_WIN32)
TEST(a_one_process_server_sets_them_once) {
    for (const char* name : { "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "KMP_BLOCKTIME", "KMP_LIBRARY" })
        CHECK_EQ(_putenv_s(name, ""), 0);
    DWORD_PTR allowed = 0, system = 0;
    REQUIRE(GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed);
    const int cpus = std::popcount(allowed);

    bool had_team = true;
    brl::GpuCpuDefaults d = brl::apply_gpu_cpu_defaults(4, &had_team);
    CHECK(!had_team);
    CHECK(d.passive);
    CHECK_EQ(d.team, std::max(1, cpus / 4));
    const char* wait = std::getenv("OMP_WAIT_POLICY");
    const char* team = std::getenv("OMP_NUM_THREADS");
    REQUIRE(wait && team);
    CHECK(std::string(wait) == "PASSIVE");
    CHECK(std::string(team) == std::to_string(std::max(1, cpus / 4)));
    char seen[32] = {};   /* the Win32 block too: the OpenMP runtime reads that one */
    CHECK(GetEnvironmentVariableA("OMP_WAIT_POLICY", seen, sizeof seen) == 7);
    CHECK(std::string(seen) == "PASSIVE");

    /* The values are now the caller's: a second call changes nothing. */
    CHECK_EQ(_putenv_s("OMP_WAIT_POLICY", "ACTIVE"), 0);
    CHECK_EQ(_putenv_s("OMP_NUM_THREADS", "3"), 0);
    d = brl::apply_gpu_cpu_defaults(4, &had_team);
    CHECK(had_team);
    CHECK(!d.passive);
    CHECK_EQ(d.team, 0);
    CHECK(std::string(std::getenv("OMP_WAIT_POLICY")) == "ACTIVE");
    CHECK(std::string(std::getenv("OMP_NUM_THREADS")) == "3");

    /* One rank: the wait only. */
    for (const char* name : { "OMP_NUM_THREADS", "OMP_WAIT_POLICY" }) CHECK_EQ(_putenv_s(name, ""), 0);
    d = brl::apply_gpu_cpu_defaults(1, &had_team);
    CHECK(d.passive);
    CHECK_EQ(d.team, 0);
    CHECK(std::getenv("OMP_NUM_THREADS") == nullptr);
}
#endif

RAD_TEST_MAIN()
