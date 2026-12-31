// Each private module exports a distinct versioned C symbol. No DllMain work.
#include <cstdint>

#ifndef BRL_MODULE_ABI
#error Define the module-specific ABI entry on this target
#endif

extern "C" std::uint32_t BRL_MODULE_ABI(std::uint32_t size) noexcept {
    return size == sizeof(std::uint32_t) ? 1u : 0u;
}
