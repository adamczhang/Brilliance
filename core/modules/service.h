/* Private Windows service ABI. All inputs and output storage belong to the caller.
 * The host serializes status changes and owns the service, log and worker lifetimes. */
#pragma once

#include <stddef.h>
#include <stdint.h>

enum {
    BRL_SERVICE_FAILURE_ACTIONS = 1,
    BRL_SERVICE_NON_CRASH_FLAG = 2,
    BRL_SERVICE_PRESHUTDOWN = 3,
    BRL_SERVICE_MAX_ACTIONS = 8
};

struct brl_service_action {
    uint32_t restart;
    uint32_t delay_ms;
};

extern "C" {
/* Returns the action count, -1 for too many, or 0 with *bad at the first malformed
 * item in list (through the next comma or end). Only consume actions on success. */
int brl_service_actions_v1(const char* list, brl_service_action actions[BRL_SERVICE_MAX_ACTIONS],
                           const char** bad) noexcept;

/* value is the reset period in seconds, flag or preshutdown timeout in ms respectively.
 * Returns a Win32 error and identifies the failed API with a borrowed static string. */
uint32_t brl_service_configure_v1(const wchar_t* name, uint32_t setting, uint32_t value,
                                  const brl_service_action* actions, uint32_t count,
                                  const char** failed_call) noexcept;

/* Return the SCM handler result. Only drain requests set *stop_name to a static string. */
uint32_t brl_service_control_v1(uint32_t code, const char** stop_name) noexcept;

/* Compute the SCM report fields and advance the pending-state counter.
 * All four outputs are required. Leave them unchanged on an incomplete call. */
void brl_service_status_v1(uint32_t state, int stop_asked, uint32_t specific,
                           uint32_t* next_checkpoint, uint32_t* accepted,
                           uint32_t* checkpoint, uint32_t* exit_code) noexcept;
}
