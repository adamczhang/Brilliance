/* Private access policy for service configuration. No exported ABI. */
#pragma once

#include "service.h"

#include <windows.h>

namespace brl::service {

// Called after validation, using the same action list passed to ChangeServiceConfig2W.
inline DWORD configure_access(uint32_t setting, const SC_ACTION* actions, uint32_t count) noexcept {
    if (setting == BRL_SERVICE_FAILURE_ACTIONS) {
        for (uint32_t i = 0; i < count; ++i) {
            if (actions[i].Type == SC_ACTION_RESTART) return SERVICE_CHANGE_CONFIG | SERVICE_START;
        }
    }
    return SERVICE_CHANGE_CONFIG;
}

}  // namespace brl::service
