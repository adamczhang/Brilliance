#pragma once

#include "rad_abi_layout.h"

namespace rad {

/* Call after verifying the ABI version. A plugin must also match its layout. */
inline bool plugin_abi_layout_matches(uint64_t fingerprint) {
    static const uint64_t current = rad_abi_layout();
    return fingerprint == current;
}

}  /* namespace rad */
