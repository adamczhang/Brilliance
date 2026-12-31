#pragma once

#include "plugin_loader.h"

// HIP may append feature flags (e.g. :xnack-) to the architecture name.
// Keep the original gfx1100 gate outside Windows and for standalone tests.
#ifndef R3D_TEST_TARGETS
#define R3D_TEST_TARGETS "gfx1100"
#endif

/* Discrete RDNA3 chips only: no APUs (gfx1103, gfx115x) and no RDNA4. A Windows gfx11-generic
 * build target matches these three through the shared rad_targets_have matcher. */
inline bool r3d_test_target(std::string arch, const char* targets = R3D_TEST_TARGETS) {
    const auto chip = arch.substr(0, arch.find(':'));
    return (chip == "gfx1100" || chip == "gfx1101" || chip == "gfx1102") &&
           rad_targets_have(targets, arch.c_str());
}
