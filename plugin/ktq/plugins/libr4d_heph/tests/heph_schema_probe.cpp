// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_schema_probe.cpp -- launchers for a build without HIP, so that rad-schemas can read the op table. */
#include "heph_dev.h"
int heph_launch_up(const uint16_t*, const int32_t*, const int32_t*, uint8_t*, float*, const HephMeta&, bool, void*) { return RAD_E_UNSUPPORTED; }
int heph_launch_down(const uint8_t*, const float*, const int32_t*, const int32_t*, uint16_t*, const HephMeta&, bool, void*) { return RAD_E_UNSUPPORTED; }
int heph_launch_prefill(bool, const uint8_t*, const float*, const int32_t*, const int32_t*, void*, float*, const HephMeta&, void*) { return RAD_E_UNSUPPORTED; }
