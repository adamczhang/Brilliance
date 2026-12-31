/* Inert ABI fixtures. No dispatcher, service handles, engine or worker threads. */
#include "../../core/modules/service_access.h"

#include <windows.h>

#include <cstdio>
#include <cstring>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    brl_service_action actions[BRL_SERVICE_MAX_ACTIONS]{};
    const char* bad = nullptr;
    CHECK(brl_service_actions_v1("restart/4294967295,none/0", actions, &bad) == 2);
    CHECK(!bad && actions[0].restart == 1 && actions[0].delay_ms == UINT32_MAX);
    CHECK(!actions[1].restart && !actions[1].delay_ms);
    CHECK(brl_service_actions_v1("none/0,restart/4294967296,none/0", actions, &bad) == 0);
    CHECK(bad && !std::strcmp(bad, "restart/4294967296,none/0"));
    CHECK(brl_service_actions_v1("none/0,", actions, &bad) == 0 && bad && !*bad);
    CHECK(brl_service_actions_v1("restart/+1", actions, &bad) == 0);
    CHECK(brl_service_actions_v1("none/00000000000", actions, &bad) == 0);
    CHECK(brl_service_actions_v1("none/1,none/2,none/3,none/4,none/5,none/6,none/7,none/8", actions, &bad) == 8);
    CHECK(actions[7].delay_ms == 8);
    CHECK(brl_service_actions_v1("none/1,none/2,none/3,none/4,none/5,none/6,none/7,none/8,none/9",
                                 actions, &bad) == -1);
    CHECK(brl_service_actions_v1("none/1,none/2,none/3,none/4,none/5,none/6,none/7,none/8,x",
                                 actions, &bad) == 0 && bad && !std::strcmp(bad, "x"));
    const char* call = nullptr;
    CHECK(brl_service_configure_v1(nullptr, BRL_SERVICE_FAILURE_ACTIONS, 0, nullptr, 0, &call)
          == ERROR_INVALID_PARAMETER);

    const SC_ACTION no_restart[] = {{SC_ACTION_NONE, 0}, {SC_ACTION_NONE, 1000}};
    const SC_ACTION with_restart[] = {{SC_ACTION_NONE, 0}, {SC_ACTION_RESTART, 1000}};
    CHECK(brl::service::configure_access(BRL_SERVICE_FAILURE_ACTIONS, no_restart, 2)
          == SERVICE_CHANGE_CONFIG);
    CHECK(brl::service::configure_access(BRL_SERVICE_FAILURE_ACTIONS, with_restart, 2)
          == (SERVICE_CHANGE_CONFIG | SERVICE_START));
    CHECK(brl::service::configure_access(BRL_SERVICE_FAILURE_ACTIONS, with_restart, 1)
          == SERVICE_CHANGE_CONFIG);
    CHECK(brl::service::configure_access(BRL_SERVICE_FAILURE_ACTIONS, with_restart + 1, 1)
          == (SERVICE_CHANGE_CONFIG | SERVICE_START));
    CHECK(brl::service::configure_access(BRL_SERVICE_NON_CRASH_FLAG, nullptr, 0)
          == SERVICE_CHANGE_CONFIG);
    CHECK(brl::service::configure_access(BRL_SERVICE_PRESHUTDOWN, nullptr, 0)
          == SERVICE_CHANGE_CONFIG);

    const char* stop = nullptr;
    CHECK(brl_service_control_v1(SERVICE_CONTROL_STOP, &stop) == NO_ERROR && stop && !std::strcmp(stop, "STOP"));
    CHECK(brl_service_control_v1(SERVICE_CONTROL_SHUTDOWN, &stop) == NO_ERROR && stop && !std::strcmp(stop, "SHUTDOWN"));
    CHECK(brl_service_control_v1(SERVICE_CONTROL_PRESHUTDOWN, &stop) == NO_ERROR && stop && !std::strcmp(stop, "PRESHUTDOWN"));
    CHECK(brl_service_control_v1(SERVICE_CONTROL_INTERROGATE, &stop) == NO_ERROR && !stop);
    CHECK(brl_service_control_v1(SERVICE_CONTROL_PAUSE, &stop) == ERROR_CALL_NOT_IMPLEMENTED && !stop);

    uint32_t next = 1, accepted = 0, checkpoint = 0, error = 0;
    for (int missing = 0; missing < 4; ++missing) {
        uint32_t* fields[] = {&next, &accepted, &checkpoint, &error};
        fields[missing] = nullptr;
        brl_service_status_v1(SERVICE_START_PENDING, 0, 0, fields[0], fields[1], fields[2], fields[3]);
        CHECK(next == 1 && !accepted && !checkpoint && !error);
    }
    auto report = [&](uint32_t state, int asked, uint32_t specific) {
        brl_service_status_v1(state, asked, specific, &next, &accepted, &checkpoint, &error);
    };
    report(SERVICE_START_PENDING, 0, 0);
    CHECK(!accepted && checkpoint == 1 && !error);
    report(SERVICE_RUNNING, 0, 0);
    CHECK(accepted == (SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_PRESHUTDOWN | SERVICE_ACCEPT_SHUTDOWN));
    CHECK(!checkpoint && next == 2);
    report(SERVICE_STOP_PENDING, 1, 0);
    CHECK(!accepted && checkpoint == 2 && next == 3);
    report(SERVICE_STOPPED, 1, 2);
    CHECK(!accepted && !checkpoint && !error);
    report(SERVICE_STOPPED, 0, 2);
    CHECK(error == ERROR_SERVICE_SPECIFIC_ERROR);
    report(SERVICE_STOPPED, 0, 0);
    CHECK(!error);
    return 0;
}
