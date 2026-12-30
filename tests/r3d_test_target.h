#pragma once

#include "plugin_loader.h"

// HIP may append feature flags (e.g. :xnack-) to the architecture name.
// Keep the original gfx1100 gate outside Windows and for standalone tests.
#ifndef R3D_TEST_TARGETS
#define R3D_TEST_TARGETS "gfx1100"
#endif

inline bool r3d_test_target(std::string arch, const char* targets = R3D_TEST_TARGETS) {
    arch = arch.substr(0, arch.find(':'));
    return (arch == "gfx1100" || arch == "gfx1101") && rad_targets_have(targets, arch.c_str());
}
