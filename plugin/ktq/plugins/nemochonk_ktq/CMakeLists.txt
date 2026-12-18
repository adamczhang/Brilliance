# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 keptn42 and the radiance contributors
# plugins/nemochonk_ktq/CMakeLists.txt -- NemoChonk (Mistral Large 5) KTQ architecture plugin (ABI 51).

rad_add_plugin(nemochonk_ktq architectures
  SOURCES nemochonk_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)
