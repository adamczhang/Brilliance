/* pipe_link_impl.cpp -- Brilliance: the plugin's own copy of the operating system's half of
 * arch/common/rad_pipe_link.h (the plugin is a DLL and reaches the engine only through the ABI). A
 * source of its own: it includes <windows.h>, which qwen4exp_fp8.cpp's headers must not see. */
#define RAD_PIPE_LINK_IMPL
#include <arch/rad_pipe_link.h>
