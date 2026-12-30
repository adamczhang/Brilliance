// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_launch.h -- dynamic LDS macro for libr4d_hy4flash device kernels.
 *
 * R4D_DYN_LDS declares a kernel's dynamic LDS, sized by the launch (`extern __shared__` on GPU). */
#ifndef R4D_LAUNCH_H
#define R4D_LAUNCH_H
#ifndef R4D_DYN_LDS
#define R4D_DYN_LDS(type, name) extern __shared__ type name[]
#endif
#endif
