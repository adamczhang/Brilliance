/* Windows SCM configuration and status policy. No process globals or engine dependencies. */
#include "service_access.h"

#include <windows.h>

#include <charconv>
#include <string_view>

extern "C" int brl_service_actions_v1(const char* list, brl_service_action* actions,
                                       const char** bad) noexcept {
    if (!bad) return 0;
    *bad = list;
    if (!list || !actions) return 0;
    std::string_view rest(list);
    int count = 0;
    for (;;) {
        const size_t comma = rest.find(',');
        const auto item = rest.substr(0, comma);
        const size_t slash = item.find('/');
        const auto kind = item.substr(0, slash);
        if (slash == item.npos || (kind != "restart" && kind != "none")) return 0;
        const auto delay = item.substr(slash + 1);
        if (delay.empty() || delay.size() > 10) return 0;
        uint32_t ms = 0;
        const auto end = delay.data() + delay.size();
        const auto parsed = std::from_chars(delay.data(), end, ms);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return 0;

        // Even after eight actions a malformed item takes precedence over the length error.
        if (count < BRL_SERVICE_MAX_ACTIONS) actions[count] = {kind == "restart" ? 1u : 0u, ms};
        if (count <= BRL_SERVICE_MAX_ACTIONS) ++count;
        if (comma == rest.npos) break;
        rest.remove_prefix(comma + 1);
        *bad = rest.data();
    }
    *bad = nullptr;
    return count > BRL_SERVICE_MAX_ACTIONS ? -1 : count;
}

extern "C" uint32_t brl_service_configure_v1(const wchar_t* name, uint32_t setting, uint32_t value,
                                              const brl_service_action* actions, uint32_t count,
                                              const char** failed_call) noexcept {
    if (!failed_call) return ERROR_INVALID_PARAMETER;
    *failed_call = "ChangeServiceConfig2";
    if (!name || !*name) return ERROR_INVALID_PARAMETER;
    SC_ACTION acts[BRL_SERVICE_MAX_ACTIONS]{};
    SERVICE_FAILURE_ACTIONSW fa{};
    SERVICE_FAILURE_ACTIONS_FLAG flag{};
    SERVICE_PRESHUTDOWN_INFO timeout{};
    DWORD level;
    void* info;
    switch (setting) {
        case BRL_SERVICE_FAILURE_ACTIONS:
            if (!actions || !count || count > BRL_SERVICE_MAX_ACTIONS || value == UINT32_MAX)
                return ERROR_INVALID_PARAMETER;
            for (uint32_t i = 0; i < count; ++i) {
                if (actions[i].restart > 1) return ERROR_INVALID_PARAMETER;
                acts[i] = {actions[i].restart ? SC_ACTION_RESTART : SC_ACTION_NONE, actions[i].delay_ms};
            }
            fa.dwResetPeriod = value;
            fa.cActions = count;
            fa.lpsaActions = acts;
            level = SERVICE_CONFIG_FAILURE_ACTIONS;
            info = &fa;
            break;
        case BRL_SERVICE_NON_CRASH_FLAG:
            if (count || value > 1) return ERROR_INVALID_PARAMETER;
            flag.fFailureActionsOnNonCrashFailures = value ? TRUE : FALSE;
            level = SERVICE_CONFIG_FAILURE_ACTIONS_FLAG;
            info = &flag;
            break;
        case BRL_SERVICE_PRESHUTDOWN:
            if (count || !value || value == UINT32_MAX) return ERROR_INVALID_PARAMETER;
            timeout.dwPreshutdownTimeout = value;
            level = SERVICE_CONFIG_PRESHUTDOWN_INFO;
            info = &timeout;
            break;
        default: return ERROR_INVALID_PARAMETER;
    }

    // Only restart recovery actions need SERVICE_START. Capture the error before closing either handle.
    *failed_call = "OpenSCManager";
    SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!scm) return GetLastError();
    *failed_call = "OpenService";
    SC_HANDLE svc = OpenServiceW(scm, name, brl::service::configure_access(setting, acts, count));
    DWORD error = NO_ERROR;
    if (!svc) {
        error = GetLastError();
    } else {
        *failed_call = "ChangeServiceConfig2";
        if (!ChangeServiceConfig2W(svc, level, info)) error = GetLastError();
        CloseServiceHandle(svc);
    }
    CloseServiceHandle(scm);
    if (!error) *failed_call = nullptr;
    return error;
}

extern "C" uint32_t brl_service_control_v1(uint32_t code, const char** stop_name) noexcept {
    if (!stop_name) return ERROR_INVALID_PARAMETER;
    *stop_name = nullptr;
    switch (code) {
        case SERVICE_CONTROL_STOP: *stop_name = "STOP"; break;
        case SERVICE_CONTROL_SHUTDOWN: *stop_name = "SHUTDOWN"; break;
        case SERVICE_CONTROL_PRESHUTDOWN: *stop_name = "PRESHUTDOWN"; break;
        case SERVICE_CONTROL_INTERROGATE: break;
        default: return ERROR_CALL_NOT_IMPLEMENTED;
    }
    return NO_ERROR;
}

extern "C" void brl_service_status_v1(uint32_t state, int stop_asked, uint32_t specific,
                                       uint32_t* next_checkpoint, uint32_t* accepted,
                                       uint32_t* checkpoint, uint32_t* exit_code) noexcept {
    if (!next_checkpoint || !accepted || !checkpoint || !exit_code) return;
    *accepted = state == SERVICE_RUNNING
        ? SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_PRESHUTDOWN | SERVICE_ACCEPT_SHUTDOWN : 0;
    *checkpoint = state == SERVICE_START_PENDING || state == SERVICE_STOP_PENDING ? (*next_checkpoint)++ : 0;
    // A requested stop never triggers recovery actions, even if the engine returned an error.
    *exit_code = state == SERVICE_STOPPED && specific && !stop_asked ? ERROR_SERVICE_SPECIFIC_ERROR : NO_ERROR;
}
